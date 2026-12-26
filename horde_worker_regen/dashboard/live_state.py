"""Browser-facing projection of the worker's live state, and the worker controls shared by every page."""

from __future__ import annotations

import enum
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from horde_worker_regen.dashboard.pages import PAGES, Page
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    ProcessSnapshot,
    WorkerStateSnapshot,
    WorkLedgerProgressUnit,
    WorkLedgerStage,
)
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.tui import health
from horde_worker_regen.tui.formatters import WORKLOAD_LABELS
from horde_worker_regen.tui.widgets.simple import event_sentence
from horde_worker_regen.tui.worker_launcher import SupervisorStatus


class NativeDashboardAction(enum.StrEnum):
    """The intentionally small set of worker controls exposed by the native overview."""

    START = "start"
    STOP = "stop"
    PAUSE = "pause"
    RESUME = "resume"
    MAINTENANCE_ON = "maintenance_on"
    MAINTENANCE_OFF = "maintenance_off"


STAGE_LABELS: dict[WorkLedgerStage, str] = {
    WorkLedgerStage.QUEUED: "waiting its turn",
    WorkLedgerStage.PREPARING: "getting ready",
    WorkLedgerStage.INFERENCE: "generating",
    WorkLedgerStage.POST_PROCESSING: "finishing",
    WorkLedgerStage.SAFETY: "being checked",
    WorkLedgerStage.SUBMIT: "being delivered",
    WorkLedgerStage.COMPLETED: "done",
    WorkLedgerStage.FAULTED: "failed",
}
"""The words shown on Home for each request stage. Activity shows the stage names used by operators."""


class NativeJobState(BaseModel):
    """Selected progress facts for one active work-ledger entry."""

    job_id: str
    stage: str
    stage_label: str = ""
    """The stage in plain words, from ``STAGE_LABELS``."""
    workload: str = WorkloadKind.IMAGE_GENERATION.value
    """The ``WorkloadKind`` value this row's work belongs to."""
    model: str | None = None
    process_id: int | None = None
    device_index: int | None = None
    progress_percent: float | None = None
    progress_current: int | None = None
    progress_total: int | None = None
    progress_unit: str = WorkLedgerProgressUnit.STEPS.value
    """What the progress figures count, so a row with no percentage still says what it has counted."""
    iterations_per_second: float | None = None
    age_seconds: float | None = None


class NativeEventState(BaseModel):
    """One worker transition from the event ring, in the same shape as an active-work row.

    The sentence is the one the terminal dashboard's feed uses, resolved here rather than in the browser,
    so a transition reads the same on both surfaces and the page holds no second set of wordings.
    """

    sequence: int
    """The worker's own ordering of this event within its session."""
    kind: str
    sentence: str
    workload: str | None = None
    model: str | None = None
    age_seconds: float | None = None
    """How long ago it happened, or None when the snapshot's clock could not place it."""


class NativeProcessState(BaseModel):
    """Selected liveness, work, and resource facts for one worker process."""

    process_id: int
    process_type: str
    device_index: int | None = None
    state: str
    alive: bool
    busy: bool
    model: str | None = None
    current_job_id: str | None = None
    progress_percent: float | None = None
    iterations_per_second: float | None = None
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    heartbeat_age_seconds: float | None = None
    is_external: bool = False
    """Whether this is a supervised external program rather than a child of the worker."""
    footprint_mb: int | None = None
    """An external process's measured VRAM footprint, which is not an allocator reading; None otherwise."""
    health_age_seconds: float | None = None
    """Time since an external process last responded to a health probe. None before the first response."""
    active_requests: int = 0
    """Requests an external process is currently producing output for; 0 for every other row."""
    queued_requests: int = 0
    """Requests the worker is holding for an external process to take; 0 for every other row."""
    tokens_per_second: float | None = None
    """An external text backend's most recent generation rate; None when it reports none."""


class NativeDashboardState(BaseModel):
    """Stable browser-facing projection of the supervisor and its latest worker snapshot."""

    server_time: float = Field(default_factory=time.time)
    connected: bool = False
    lifecycle_resolved: bool = False
    lifecycle: str = SupervisorStatus.STOPPED.value
    worker_running: bool = False
    shutting_down: bool = False

    snapshot_timestamp: float | None = None
    session_start_time: float | None = None
    worker_name: str | None = None
    worker_version: str | None = None
    horde_username: str | None = None

    jobs_popped: int = 0
    jobs_submitted: int = 0
    jobs_faulted: int = 0
    process_recoveries: int = 0
    job_slowdowns: int = 0
    no_jobs_seconds: float = 0.0
    kudos_per_hour: float | None = None
    kudos_this_session: float | None = None
    gpu_duty_percent: float | None = None

    jobs_in_hand: int = 0
    jobs_queued: int = 0
    jobs_active: int = 0
    jobs_post_processing: int = 0
    jobs_safety: int = 0
    jobs_submitting: int = 0

    alchemy_submitted: int = 0
    alchemy_faulted: int = 0
    alchemy_pending: int = 0
    alchemy_active: int = 0
    alchemy_submitting: int = 0

    text_submitted: int = 0
    text_faulted: int = 0
    text_in_flight: int = 0
    text_backend_ready: bool = False
    text_model: str | None = None
    text_tokens_per_second: float | None = None

    effective_maintenance: bool = False
    local_paused: bool = False
    horde_maintenance: bool = False
    horde_workers: list[NativeHordeWorkerState] = Field(default_factory=list)
    """Each enabled role's horde worker with its own flags; ``horde_maintenance`` is any of them held."""
    self_throttle_paused: bool = False
    processes_alive: int = 0
    processes_total: int = 0
    processes_busy: int = 0
    active_jobs: list[NativeJobState] = Field(default_factory=list)
    recent_events: list[NativeEventState] = Field(default_factory=list)
    process_states: list[NativeProcessState] = Field(default_factory=list)
    active_models: list[str] = Field(default_factory=list)
    api_messages: list[str] = Field(default_factory=list)


class NativeHordeWorkerState(BaseModel):
    """One of this worker's logical workers on the horde, as the native page controls it."""

    workload: str
    """The ``WorkloadKind`` value the role serves; what an action names to address this worker."""
    worker_name: str
    maintenance: bool = False
    paused: bool = False


class NativeActionResult(BaseModel):
    """Result returned after the adapter accepts or rejects one native dashboard action."""

    accepted: bool
    message: str


class NativeSupervisor(Protocol):
    """Supervisor surface used by the adapter, kept small for focused tests."""

    latest_snapshot: WorkerStateSnapshot | None

    @property
    def status(self) -> SupervisorStatus:
        """Current worker lifecycle."""

    @property
    def connected(self) -> bool:
        """Whether the supervisor has a live worker-host socket."""

    @property
    def lifecycle_resolved(self) -> bool:
        """Whether the current connection received an authoritative status frame."""

    def is_alive(self) -> bool:
        """Whether the host reports a live worker."""

    def start(self) -> None:
        """Request worker start."""

    def request_graceful_stop(self, *, timeout: float = 0.0) -> None:
        """Request a non-blocking graceful stop."""

    def request_pause(self) -> bool:
        """Request local pop pause."""

    def request_resume(self) -> bool:
        """Request local pop resume."""

    def request_set_server_maintenance(
        self,
        enabled: bool,
        workloads: Sequence[WorkloadKind] | None = None,
    ) -> bool:
        """Request the explicit Horde-side maintenance state."""


def _progress_percent(
    current: int | None,
    total: int | None,
    reported_percent: int | None = None,
) -> float | None:
    """Return a bounded progress percentage without inventing progress for an indeterminate task."""
    if reported_percent is not None and 0 <= reported_percent <= 100:
        return float(reported_percent)
    if current is None or not total:
        return None
    return max(0.0, min(100.0, current / total * 100.0))


def _active_job_states(snapshot: WorkerStateSnapshot) -> list[NativeJobState]:
    """Project active work-ledger rows, supplementing progress from their owning process when useful."""
    active_stages = set(WorkLedgerStage) - {WorkLedgerStage.COMPLETED, WorkLedgerStage.FAULTED}
    process_by_job = {process.current_job_id: process for process in snapshot.processes if process.current_job_id}
    jobs: list[NativeJobState] = []
    for entry in snapshot.work_ledger:
        if entry.stage not in active_stages:
            continue
        process = process_by_job.get(entry.job_id)
        current, total = entry.progress_current, entry.progress_total
        reported_percent = None
        if process is not None:
            current = current if current is not None else process.last_current_step
            total = total if total is not None else process.last_total_steps
            reported_percent = process.last_heartbeat_percent_complete
        jobs.append(
            NativeJobState(
                job_id=entry.job_id,
                stage=entry.stage.value,
                stage_label=STAGE_LABELS[entry.stage],
                workload=entry.workload.value,
                model=entry.model,
                process_id=entry.process_id,
                device_index=entry.device_index,
                progress_percent=_progress_percent(current, total, reported_percent),
                progress_current=current,
                progress_total=total,
                progress_unit=entry.progress_unit.value,
                iterations_per_second=entry.iterations_per_second,
                age_seconds=entry.age_seconds,
            ),
        )
    return jobs


def _recent_event_states(snapshot: WorkerStateSnapshot) -> list[NativeEventState]:
    """Project the worker's event ring, newest first, dropping the kinds that have no sentence.

    Newest first because the page is read top-down and a reader arriving at it wants what just happened;
    the terminal feed accumulates downward instead, and both read the same ring.
    """
    events: list[NativeEventState] = []
    for event in reversed(snapshot.recent_events):
        sentence = event_sentence(event)
        if sentence is None:
            continue
        events.append(
            NativeEventState(
                sequence=event.sequence,
                kind=event.kind.value,
                sentence=sentence,
                workload=event.workload.value if event.workload is not None else None,
                model=event.model,
                age_seconds=max(0.0, snapshot.timestamp - event.timestamp) if event.timestamp else None,
            ),
        )
    return events


def _process_order(process: ProcessSnapshot) -> tuple[int, int, int]:
    """Order the process rows: each card's slots together, then the supervised external programs."""
    return (1 if process.is_external else 0, process.device_index or 0, process.process_id)


def _process_states(snapshot: WorkerStateSnapshot) -> list[NativeProcessState]:
    """Project the process table into compact semantic rows suitable for both native view densities."""
    states: list[NativeProcessState] = []
    for process in sorted(snapshot.processes, key=_process_order):
        heartbeat_age = None
        if process.last_heartbeat_timestamp:
            heartbeat_age = max(0.0, snapshot.timestamp - process.last_heartbeat_timestamp)
        backend = process.text_backend
        health_age = None
        if backend is not None and backend.last_health_ok_at is not None:
            health_age = max(0.0, snapshot.timestamp - backend.last_health_ok_at)
        states.append(
            NativeProcessState(
                process_id=process.os_pid
                if process.is_external and process.os_pid is not None
                else process.process_id,
                process_type=process.process_type,
                device_index=process.device_index,
                state=process.display_state or process.last_process_state,
                is_external=process.is_external,
                footprint_mb=backend.footprint_mb if backend is not None else None,
                health_age_seconds=health_age,
                active_requests=backend.active_requests if backend is not None else 0,
                queued_requests=backend.queued_requests if backend is not None else 0,
                tokens_per_second=backend.tokens_per_second if backend is not None else None,
                alive=process.is_alive,
                busy=process.is_busy,
                model=process.loaded_horde_model_name,
                current_job_id=process.current_job_id,
                progress_percent=_progress_percent(
                    process.last_current_step,
                    process.last_total_steps,
                    process.last_heartbeat_percent_complete,
                ),
                iterations_per_second=process.last_iterations_per_second,
                vram_used_mb=process.vram_usage_mb,
                vram_total_mb=process.total_vram_mb,
                heartbeat_age_seconds=heartbeat_age,
            ),
        )
    return states


def build_native_dashboard_state(supervisor: NativeSupervisor) -> NativeDashboardState:
    """Project the latest supervisor state into the native page's narrow public contract."""
    snapshot = supervisor.latest_snapshot
    common = {
        "connected": supervisor.connected,
        "lifecycle_resolved": supervisor.lifecycle_resolved,
        "lifecycle": supervisor.status.value,
        "worker_running": supervisor.is_alive(),
    }
    if snapshot is None:
        return NativeDashboardState(**common)
    process_states = _process_states(snapshot)
    return NativeDashboardState(
        **common,
        shutting_down=snapshot.shutting_down,
        snapshot_timestamp=snapshot.timestamp,
        session_start_time=snapshot.session_start_time or None,
        worker_name=snapshot.config.worker_display_name,
        worker_version=snapshot.config.worker_version,
        horde_username=snapshot.config.horde_username,
        jobs_popped=snapshot.num_jobs_popped,
        jobs_submitted=snapshot.num_jobs_submitted,
        jobs_faulted=snapshot.num_jobs_faulted,
        process_recoveries=snapshot.num_process_recoveries,
        job_slowdowns=snapshot.num_job_slowdowns,
        no_jobs_seconds=snapshot.time_spent_no_jobs_available,
        kudos_per_hour=snapshot.kudos_per_hour,
        kudos_this_session=snapshot.kudos_this_session,
        gpu_duty_percent=snapshot.gpu_utilization_mean_percent,
        jobs_in_hand=snapshot.jobs_in_hand,
        jobs_queued=snapshot.jobs_pending_inference,
        jobs_active=snapshot.jobs_in_progress,
        jobs_post_processing=snapshot.jobs_pending_post_processing + snapshot.jobs_being_post_processed,
        jobs_safety=snapshot.jobs_pending_safety_check + snapshot.jobs_being_safety_checked,
        jobs_submitting=snapshot.jobs_pending_submit,
        alchemy_submitted=snapshot.alchemy_total_submitted,
        alchemy_faulted=snapshot.alchemy_total_faulted,
        alchemy_pending=snapshot.alchemy_forms_pending,
        alchemy_active=snapshot.alchemy_forms_in_flight,
        alchemy_submitting=snapshot.alchemy_forms_awaiting_submit,
        text_submitted=snapshot.text_total_submitted,
        text_faulted=snapshot.text_total_faulted,
        text_in_flight=snapshot.text_jobs_in_flight,
        text_backend_ready=snapshot.text_backend_ready,
        text_model=snapshot.text_model_name,
        text_tokens_per_second=next(
            (
                process.tokens_per_second
                for process in process_states
                if process.is_external and process.tokens_per_second is not None
            ),
            None,
        ),
        effective_maintenance=snapshot.maintenance_mode,
        local_paused=snapshot.supervisor_paused,
        horde_maintenance=snapshot.worker_details_maintenance,
        horde_workers=_native_horde_workers(snapshot),
        self_throttle_paused=snapshot.self_throttle_paused,
        processes_alive=sum(process.alive for process in process_states),
        processes_total=len(process_states),
        processes_busy=sum(process.busy for process in process_states),
        active_jobs=_active_job_states(snapshot),
        recent_events=_recent_event_states(snapshot),
        process_states=process_states,
        active_models=list(snapshot.active_models),
        api_messages=list(snapshot.api_messages[:3]),
    )


class NativeDashboardBridge:
    """Translate native HTTP state/actions to one attached supervisor client."""

    def __init__(self, supervisor: NativeSupervisor) -> None:
        """Store the attached supervisor; the caller owns and closes it."""
        self.supervisor = supervisor

    def state(self) -> NativeDashboardState:
        """Return the current browser-facing state projection."""
        return build_native_dashboard_state(self.supervisor)

    def perform(self, action: NativeDashboardAction, workload: WorkloadKind | None = None) -> NativeActionResult:
        """Perform one explicit action without deriving a toggle from aggregate maintenance state.

        A maintenance action names the logical worker it addresses by the workload its role serves; None
        addresses every enabled role, which is what a page showing one worker asks for.
        """
        if action is NativeDashboardAction.START:
            self.supervisor.start()
            return NativeActionResult(accepted=True, message="Worker start requested.")
        if action is NativeDashboardAction.STOP:
            self.supervisor.request_graceful_stop()
            return NativeActionResult(accepted=True, message="Stop requested. Jobs in progress finish first.")
        if action is NativeDashboardAction.PAUSE:
            accepted = self.supervisor.request_pause()
            return NativeActionResult(
                accepted=accepted,
                message="Local pause requested." if accepted else "Worker host is not connected.",
            )
        if action is NativeDashboardAction.RESUME:
            accepted = self.supervisor.request_resume()
            return NativeActionResult(
                accepted=accepted,
                message="Local resume requested." if accepted else "Worker host is not connected.",
            )
        enable = action is NativeDashboardAction.MAINTENANCE_ON
        workloads = None if workload is None else (workload,)
        accepted = self.supervisor.request_set_server_maintenance(enable, workloads)
        subject = "" if workload is None else f" for {WORKLOAD_LABELS.get(workload, workload.value)}"
        return NativeActionResult(
            accepted=accepted,
            message=(
                f"Horde maintenance {'ON' if enable else 'OFF'}{subject} requested."
                if accepted
                else "Worker host is not connected."
            ),
        )


def _native_horde_workers(snapshot: WorkerStateSnapshot) -> list[NativeHordeWorkerState]:
    """Each enabled role's horde worker with the flags the last poll reported for it."""
    rows: list[NativeHordeWorkerState] = []
    for workload, name in snapshot.config.enabled_roles:
        details = snapshot.worker_details_by_workload.get(workload)
        rows.append(
            NativeHordeWorkerState(
                workload=workload.value,
                worker_name=name,
                maintenance=details is not None and details.maintenance,
                paused=details is not None and details.paused,
            ),
        )
    return rows


def _next_step(snapshot: WorkerStateSnapshot, report: health.HealthReport) -> tuple[str, Page, str] | None:
    """Choose the one page most likely to help, as a link label, the page and an optional query string."""
    downloads = snapshot.downloads
    phase = health.WorkerPhase
    if report.phase in (phase.MAINTENANCE, phase.PAUSED):
        return ("See why the worker is not taking requests", Page.CONTROL, "")
    if report.phase in (phase.DEGRADED, phase.UNRESPONSIVE, phase.DISCONNECTED):
        return ("See what went wrong", Page.DIAGNOSTICS, "")
    if downloads and (downloads.paused or downloads.failures or downloads.error_message):
        return ("Check the interrupted downloads", Page.DOWNLOADS, "")
    if report.phase in (phase.READY, phase.IDLE) and not snapshot.jobs_in_hand:
        if snapshot.last_pop_no_jobs_available and snapshot.config.dreamer:
            return ("Review the models you offer", Page.SETTINGS, "?key=models_to_load")
        if report.phase is phase.IDLE:
            return ("See what might be holding up requests", Page.INSIGHTS, "")
    return None


def contribution_summary(
    snapshot: WorkerStateSnapshot,
    report: health.HealthReport,
    can_open: Callable[[Page], bool],
) -> dict[str, object]:
    """Project the volunteer-facing totals, downloads and next step from the snapshot and the health report.

    Args:
        snapshot: The worker's latest state.
        report: The health report derived from that state.
        can_open: Whether this dashboard may open a page for the attached host. The next step is left out
            when its page cannot be opened.
    """
    config = snapshot.config
    downloads = snapshot.downloads
    step = _next_step(snapshot, report)
    next_step = (step[0], PAGES[step[1]].path + step[2]) if step is not None and can_open(step[1]) else None

    result: dict[str, object] = {
        "completed": sum(row.completed for row in snapshot.workload_totals.values()),
        "next_step": next_step,
        "seconds_since_request": snapshot.seconds_since_last_pop,
        "contributions": [
            {"label": WORKLOAD_LABELS.get(kind, kind.value), "completed": row.completed, "kudos": row.kudos}
            for kind, row in snapshot.workload_totals.items()
        ],
        "model_count": config.num_models if config.dreamer else None,
        "text_starting": config.scribe and not snapshot.text_backend_ready,
        "download_queue": len(downloads.pending) if downloads else 0,
        "checks": [
            {"name": check.name, "detail": check.detail}
            for check in report.checks
            if check.status >= health.HealthStatus.WARN
        ][:3],
    }
    if downloads:
        active = downloads.active or ([downloads.current] if downloads.current else [])
        result["transfers"] = [
            {
                "name": item.model_name,
                "percent": item.percent,
                "bytes": item.downloaded_bytes,
                "size": item.total_bytes,
                "speed": item.speed_bps,
                "eta": item.eta_seconds,
            }
            for item in active
        ]
        result["downloads_paused"] = downloads.paused
        result["downloads_failed"] = len(downloads.failures)
    return result
