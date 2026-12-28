"""Derive a worker's lifecycle phase and a health checklist from a snapshot.

This is what makes the dashboard feel like a status monitor: it turns the worker's instrumentation
(process states, connectivity flags, fault counters, snapshot freshness) into a single headline phase
plus a set of pass/warn/fail checks. It is pure and dependency-free so it is easy to test and cannot
stall the UI.
"""

from __future__ import annotations

import dataclasses
import enum
import os
import shutil
from pathlib import Path

from horde_worker_regen.process_management.config.worker_state import PopGate
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    DownloadPhase,
    TextBackendDetail,
    WorkerFatalConfigError,
    WorkerStateSnapshot,
)
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.tui.formatters import held_workers_phrase, human_bytes, human_duration
from horde_worker_regen.tui.worker_launcher import SupervisorStatus

STALE_SNAPSHOT_SECONDS = 20.0
"""No snapshot for this long (while the process is alive) means the worker is likely stuck.

Deliberately well above the worker's snapshot floor (~2s) so a momentarily busy control loop never
reads as "unresponsive". The previous 8s was aggressive enough that a single slow control-loop tick
(or a child blocking the parent on a control-pipe send) flipped the dashboard to UNRESPONSIVE and,
in attached/host setups, churned restarts. The underlying parent-stall is fixed at the source (the
child now drains its control pipe on a dedicated thread), so this is a backstop, not the front line."""

STALE_SNAPSHOT_DOWNLOAD_SECONDS = 90.0
"""More generous staleness budget when the last snapshot showed a model download/load in flight.

A worker fetching model weights or loading a model is legitimately busy and the operator expects it to
take a while, so the "unresponsive" alarm should hold off longer in that case rather than cry wolf on a
healthy WAN transfer. Applied via :func:`_stale_threshold`."""

IDLE_SECONDS = 600.0
"""No work for this long is treated as an idle/low-demand state rather than active serving."""

PROCESS_RECOVERY_WARN_SECONDS = 600.0
"""A process replaced within this long still reads as something happening now.

The session's recovery count never falls, so severity has to come from the last replacement's age or the
dashboard warns for the rest of the run over a lane that came back at startup. Past the window the count
is reported as information, which keeps the history visible without standing in for a live problem."""

POP_INTAKE_CHECK_NAME = "Pop intake"
"""Names the held-image-intake row, which the status bar shows when it is the worst check."""

_DISK_FLOOR_BYTES = 20 * 1024**3

_INFERENCE_STATES = frozenset(
    {"INFERENCE_PRIMED", "INFERENCE_STARTING", "POST_PROCESSING", "ALCHEMY_STARTING", "JOB_RECEIVED"},
)
"""States an inference lane is in while it holds work.

Every check keyed on this set, and on the ready/loading sets below, reads only the snapshot's non-external
rows: a supervised external program (the text backend) has its own states and its own card,
so counting it here would report a lane serving, warming up or starved on evidence from a process that is
none of those things."""
_GPU_DUTY_LOW_PERCENT = 5
"""Duty below this, with a job in flight on the card, is the near-idle condition worth an operator's eye."""

_READY_STATES = frozenset({"WAITING_FOR_JOB", "INFERENCE_COMPLETE", "ALCHEMY_COMPLETE", "PRELOADED_MODEL"})
_LOADING_STATES = frozenset(
    {"PROCESS_STARTING", "DOWNLOADING_MODEL", "PRELOADING_MODEL"},
)


class HealthStatus(enum.IntEnum):
    """A single check's outcome, ordered so worse outcomes compare greater."""

    OK = 0
    INFO = 1
    WARN = 2
    ERROR = 3

    @property
    def glyph(self) -> str:
        """A status glyph for the checklist."""
        return {HealthStatus.OK: "✓", HealthStatus.INFO: "•", HealthStatus.WARN: "⚠", HealthStatus.ERROR: "✗"}[self]

    @property
    def colour(self) -> str:
        """A Rich colour for this status."""
        return {
            HealthStatus.OK: "green",
            HealthStatus.INFO: "grey62",
            HealthStatus.WARN: "yellow",
            HealthStatus.ERROR: "bold red",
        }[self]


class WorkerPhase(enum.StrEnum):
    """The worker's headline lifecycle phase."""

    STOPPED = "stopped"
    CRASHED = "crashed"
    RESTARTING = "restarting"
    INITIALIZING = "initializing"
    WARMING_UP = "warming up"
    SERVING = "serving"
    READY = "ready"
    IDLE = "idle"
    MAINTENANCE = "maintenance"
    PAUSED = "paused"
    SHUTTING_DOWN = "shutting down"
    DEGRADED = "degraded"
    DISCONNECTED = "disconnected"
    UNRESPONSIVE = "unresponsive"


@dataclasses.dataclass(frozen=True)
class HealthCheck:
    """One named health check and its outcome."""

    name: str
    status: HealthStatus
    detail: str


@dataclasses.dataclass(frozen=True)
class HeldImageIntake:
    """Represents the worker's pop-liveness verdict on its image intake while that verdict is a concern."""

    status: HealthStatus
    """WARN past the sentinel's warn bound, ERROR past its error bound."""
    silent_seconds: float
    """Seconds since a pop attempt last concluded against the horde, on the worker's clock."""
    detail: str
    """The line the worker's sentinel logs for this verdict."""


@dataclasses.dataclass(frozen=True)
class HealthReport:
    """The derived headline phase plus the supporting checklist."""

    phase: WorkerPhase
    severity: HealthStatus
    headline: str
    detail: str
    checks: list[HealthCheck]
    animated: bool
    """Whether the hero indicator should pulse/spin (work in progress or attention needed)."""


class HomeHelp(enum.Enum):
    """The most relevant explanation or remedy to offer alongside a volunteer's status."""

    CONTROLS = enum.auto()
    DOWNLOADS = enum.auto()
    DIAGNOSTICS = enum.auto()
    INSIGHTS = enum.auto()


@dataclasses.dataclass(frozen=True)
class HomeStatus:
    """The same plain-language summary for browser Home and the terminal's Simple view."""

    headline: str
    detail: str
    help_topic: HomeHelp | None = None


def home_status(report: HealthReport, snapshot: WorkerStateSnapshot | None, *, pause_reason: str = "") -> HomeStatus:
    """Explain the existing health verdict without imposing new timeouts or inferring a cause from silence."""
    phase = report.phase
    if phase is WorkerPhase.STOPPED:
        return HomeStatus("Worker stopped", "Start contributing whenever you're ready.")
    if phase is WorkerPhase.CRASHED:
        # The worker supplies an exact remedy for non-retryable configuration errors.
        return HomeStatus(report.headline, report.detail, HomeHelp.DIAGNOSTICS)
    if phase is WorkerPhase.INITIALIZING:
        return HomeStatus("Getting ready", "The first start can take several minutes.")
    if phase is WorkerPhase.RESTARTING:
        return HomeStatus("Restarting worker", "The worker will start again automatically.")
    if phase is WorkerPhase.SHUTTING_DOWN:
        if snapshot and snapshot.jobs_in_hand:
            return HomeStatus("Finishing before stopping", _finishing_detail(snapshot))
        return HomeStatus("Stopping worker", "Releasing the worker's resources can take a few minutes.")
    if phase is WorkerPhase.UNRESPONSIVE:
        return HomeStatus("Waiting for a worker update", report.detail, HomeHelp.DIAGNOSTICS)
    if phase is WorkerPhase.DISCONNECTED:
        if snapshot and snapshot.in_error_backoff:
            return HomeStatus(
                "Trying to reconnect to AI Horde",
                "The worker will retry automatically. If this continues, check your internet connection.",
                HomeHelp.DIAGNOSTICS,
            )
        return HomeStatus(
            "Trouble reaching AI Horde",
            "The last account check failed. If this continues, check your connection and account settings.",
            HomeHelp.DIAGNOSTICS,
        )
    if snapshot is None:
        return HomeStatus(report.headline, report.detail)
    local = ""
    if snapshot.supervisor_paused:
        local = pause_reason or "Choose Resume to lift your local pause."
    if phase is WorkerPhase.MAINTENANCE or (snapshot.worker_details_paused and phase is WorkerPhase.PAUSED):
        if phase is WorkerPhase.MAINTENANCE and not _server_maintenance_active(snapshot):
            return HomeStatus("Requesting maintenance", report.detail, HomeHelp.CONTROLS)
        held = held_workers_phrase(snapshot) if phase is WorkerPhase.MAINTENANCE else ""
        title = "Paused for maintenance" if phase is WorkerPhase.MAINTENANCE else "Paused by AI Horde"
        detail = f"AI Horde is holding new requests for {held or 'this worker'}. Check the reason before resuming."
        return HomeStatus(title, f"{detail} {local}".strip(), HomeHelp.CONTROLS)
    if phase is WorkerPhase.PAUSED:
        if snapshot.self_throttle_paused:
            return HomeStatus(
                "Paused after repeated failures", f"{report.detail} {local}".strip(), HomeHelp.DIAGNOSTICS
            )
        if local:
            title = "Paused by your rules" if pause_reason else "Contributions paused"
            detail = f"{_finishing_detail(snapshot)} {local}" if snapshot.jobs_in_hand else local
            return HomeStatus(title, detail)
        return HomeStatus(
            "Contributions paused", "Check Controls to see what is holding new requests.", HomeHelp.CONTROLS
        )
    if phase is WorkerPhase.DEGRADED:
        return _degraded_home_status(report, snapshot)
    return _active_home_status(report, snapshot)


def _finishing_detail(snapshot: WorkerStateSnapshot) -> str:
    count = snapshot.jobs_in_hand
    return f"No new requests. At the last update, {count:,} request{' was' if count == 1 else 's were'} left."


def _degraded_home_status(report: HealthReport, snapshot: WorkerStateSnapshot) -> HomeStatus:
    if snapshot.gpu_torch_incompatible:
        title = "The worker can't use this graphics card"
        detail = "Check which version of the worker supports this card before restarting."
    elif snapshot.accelerator_unusable:
        title = "The graphics driver isn't responding"
        detail = "Check the graphics driver before starting the worker again."
    elif snapshot.too_many_consecutive_failed_jobs:
        title = "Several requests failed in a row"
        detail = "The worker paused to recover. Check the recent errors before restarting."
    elif held_image_intake(snapshot):
        title = "Image generation isn't getting new requests"
        detail = "Check what's preventing the worker from asking AI Horde for images."
    elif wait := text_backend_wait(snapshot):
        title = "Text generation isn't ready"
        if wait.provision_error:
            detail = "The worker couldn't obtain the text service. Check the download error in Diagnostics."
        elif wait.credentials_refused:
            detail = "The text service rejected the password. Check your text generation settings."
        else:
            detail = "Check whether the text service has started and loaded its model."
    else:
        return HomeStatus(report.headline, report.detail, HomeHelp.DIAGNOSTICS)
    return HomeStatus(title, detail, HomeHelp.DIAGNOSTICS)


def _active_home_status(report: HealthReport, snapshot: WorkerStateSnapshot) -> HomeStatus:
    """Give accepted requests precedence over a quiet period or a background transfer."""
    phase = report.phase
    working = phase is WorkerPhase.SERVING or snapshot.jobs_in_hand > 0
    if working:
        title = "Working on community requests"
        if snapshot.jobs_pending_submit and snapshot.jobs_pending_submit == snapshot.jobs_in_hand:
            detail = "Sending results back to AI Horde."
        elif snapshot.image_jobs_waiting and snapshot.image_jobs_waiting == snapshot.jobs_in_hand:
            detail = "Preparing to generate images."
        elif snapshot.text_jobs_in_flight and snapshot.text_jobs_in_flight == snapshot.jobs_in_hand:
            detail = "Handling text requests."
        elif snapshot.alchemy_forms_in_flight and snapshot.alchemy_forms_in_flight == snapshot.jobs_in_hand:
            detail = "Processing images."
        elif snapshot.image_jobs_running and snapshot.image_jobs_running == snapshot.jobs_in_hand:
            detail = "Generating images."
        else:
            detail = "Each completed request counts when its result is delivered."
    elif phase is WorkerPhase.WARMING_UP:
        title = "Getting ready"
        detail = "Preparing the worker to take requests. This can take a few minutes."
    else:
        title = "Waiting for requests"
        detail = "No action needed. Work starts automatically when a matching request arrives."

    downloads = snapshot.downloads
    if downloads and (downloads.failures or downloads.error_message or downloads.phase is DownloadPhase.ERROR):
        return HomeStatus(
            title if working else "Download interrupted",
            "Some files couldn't download. See Downloads for details.",
            HomeHelp.DOWNLOADS,
        )
    if downloads and (downloads.paused or downloads.phase is DownloadPhase.PAUSED):
        return HomeStatus(
            title if working else "Downloads paused",
            "Resume paused transfers in Downloads when you're ready.",
            HomeHelp.DOWNLOADS,
        )
    if any(check.status is HealthStatus.ERROR for check in report.checks):
        return HomeStatus(
            title if working else "Part of the worker needs attention",
            "Some features may be unavailable. Check the details to see what's affected.",
            HomeHelp.DIAGNOSTICS,
        )
    if not working and snapshot.pop_gate == PopGate.INTAKE_PAUSED:
        return HomeStatus(
            "New requests on hold",
            "The worker isn't asking for new requests. Check whether it's set to download only.",
            HomeHelp.CONTROLS,
        )
    if not working and snapshot.pop_gate == PopGate.RAM_PRESSURE:
        return HomeStatus(
            "Waiting for memory",
            "The worker will check for image requests again automatically. Closing unused apps can free up memory.",
        )
    if (
        downloads
        and not working
        and (downloads.active or downloads.current or downloads.phase is DownloadPhase.DOWNLOADING)
    ):
        if phase is WorkerPhase.WARMING_UP:
            return HomeStatus("Downloading models", "Large files can take a while. You can check back later.")
        return HomeStatus("Downloading models", "Files are downloading in the background. No action needed.")
    if not working and downloads and downloads.phase is DownloadPhase.SCANNING:
        return HomeStatus("Checking model files", "The first check can take several minutes. No action needed.")
    if working or phase is WorkerPhase.WARMING_UP:
        return HomeStatus(title, detail)
    if snapshot.pop_gate in (PopGate.NO_ELIGIBLE_MODELS, PopGate.EMPTY_OFFER, PopGate.NO_MODELS_CONFIGURED):
        return HomeStatus(
            "Waiting for an image model",
            "No model is available to offer AI Horde. Check your image model selection and downloads.",
            HomeHelp.INSIGHTS,
        )
    if snapshot.pop_gate in (PopGate.LARGE_MODEL_LIMITS, PopGate.WHOLE_CARD_POP_CLAIM):
        return HomeStatus(
            "Limiting image requests",
            "The worker is limiting image requests for a large model. It will check again automatically.",
        )
    if snapshot.pop_gate in (PopGate.NO_INFERENCE_PROCESS, PopGate.NO_SAFETY_PROCESS):
        return HomeStatus(
            "Waiting for image processing",
            "The worker will check again automatically. If this continues, check the worker processes.",
        )
    if snapshot.last_pop_no_jobs_available:
        return HomeStatus(
            title,
            "AI Horde found no matching image requests on the last check. Quiet spells are normal. No action needed.",
        )
    if phase is WorkerPhase.IDLE:
        return HomeStatus(
            "No recent check for work",
            "Check Insights on the worker's computer for possible causes.",
            HomeHelp.INSIGHTS,
        )
    return HomeStatus(title, detail)


def derive(
    snapshot: WorkerStateSnapshot | None,
    supervisor_status: SupervisorStatus,
    snapshot_age: float | None,
    *,
    offline_checks: list[HealthCheck] | None = None,
    optimistic_server_maintenance: bool = False,
    fatal_error: WorkerFatalConfigError | None = None,
) -> HealthReport:
    """Compute the worker's phase and health checklist (handles the no-snapshot startup case too).

    ``offline_checks`` are pre-flight checks the caller computes from the filesystem (see
    :func:`build_offline_checks`); they are shown while there is no live snapshot so the panel is
    useful before the worker starts rather than empty. ``fatal_error`` is the worker's reported
    non-retryable config problem (e.g. a taken worker name); when set on a crashed worker it replaces
    the generic crash message with the specific reason and remedy. This function itself stays pure.

    The phase decides the severity, and then :func:`_with_error_check_severity` has the last word: a
    headline that reads OK over a failed check is the one verdict the panel must never give.
    """
    return _with_error_check_severity(
        _derive_phase(
            snapshot,
            supervisor_status,
            snapshot_age,
            offline_checks=offline_checks,
            optimistic_server_maintenance=optimistic_server_maintenance,
            fatal_error=fatal_error,
        ),
    )


def _with_error_check_severity(report: HealthReport) -> HealthReport:
    """Return the report with its severity raised to ERROR while any of its checks failed.

    Applied to every check rather than the ones a phase happens to know about, so a check added later
    cannot report a failure the headline contradicts. A stale snapshot during teardown and offline preflight
    findings do not change lifecycle notices.
    """
    if report.phase not in (WorkerPhase.SERVING, WorkerPhase.WARMING_UP, WorkerPhase.READY, WorkerPhase.IDLE):
        return report
    if not any(check.status is HealthStatus.ERROR for check in report.checks):
        return report
    return dataclasses.replace(report, severity=HealthStatus.ERROR)


def _derive_phase(
    snapshot: WorkerStateSnapshot | None,
    supervisor_status: SupervisorStatus,
    snapshot_age: float | None,
    *,
    offline_checks: list[HealthCheck] | None = None,
    optimistic_server_maintenance: bool = False,
    fatal_error: WorkerFatalConfigError | None = None,
) -> HealthReport:
    """Return the phase, headline and checklist, before the failed-check severity floor is applied."""
    pre_flight = offline_checks or []
    if supervisor_status is SupervisorStatus.STOPPED:
        return HealthReport(
            WorkerPhase.STOPPED, HealthStatus.INFO, "Worker stopped", "The worker is not running.", pre_flight, False
        )
    if supervisor_status is SupervisorStatus.CRASHED:
        if fatal_error is not None:
            return HealthReport(
                WorkerPhase.CRASHED,
                HealthStatus.ERROR,
                fatal_error.title,
                f"{fatal_error.detail} The worker will not restart until this is fixed.",
                pre_flight,
                False,
            )
        return HealthReport(
            WorkerPhase.CRASHED,
            HealthStatus.ERROR,
            "Worker crashed",
            "The worker process exited unexpectedly and was not restarted. Check the logs.",
            pre_flight,
            False,
        )
    if supervisor_status is SupervisorStatus.STOPPING:
        return HealthReport(
            WorkerPhase.SHUTTING_DOWN,
            HealthStatus.INFO,
            "Stopping worker…",
            "Finishing in-flight jobs and ending the inference processes. It can take a few minutes.",
            pre_flight,
            True,
        )
    if supervisor_status is SupervisorStatus.RESTARTING:
        return HealthReport(
            WorkerPhase.RESTARTING,
            HealthStatus.INFO,
            "Restarting worker…",
            "Relaunching the worker. This is expected after a manual restart or an automatic recovery.",
            pre_flight,
            True,
        )
    if snapshot is None:
        return HealthReport(
            WorkerPhase.INITIALIZING,
            HealthStatus.INFO,
            "Starting worker…",
            "Loading the model reference and spawning inference processes. The first run can take several minutes.",
            pre_flight,
            True,
        )

    checks = _build_checks(snapshot, snapshot_age, optimistic_server_maintenance=optimistic_server_maintenance)

    stale = snapshot_age is not None and snapshot_is_stale(snapshot, snapshot_age)
    # A worker that announced it is shutting down and then goes quiet is finishing its teardown, not
    # wedged: ending its inference/safety children and unwinding the control loop legitimately stops it
    # stamping liveness for a stretch, so shutdown is checked *before* staleness. This covers the shutdowns
    # the worker decides on its own; an operator-requested stop is carried by ``SupervisorStatus.STOPPING``
    # above and does not depend on the worker reporting anything. A genuine hang here is still bounded: the
    # supervisor force-kills a worker that overruns its graceful-stop deadline and the phase flips to
    # STOPPED.
    if snapshot.shutting_down:
        detail = (
            "Ending its processes. No status updates arrive during this step."
            if stale
            else "Finishing in-flight jobs before exit."
        )
        return HealthReport(
            WorkerPhase.SHUTTING_DOWN,
            HealthStatus.INFO,
            "Shutting down…",
            detail,
            checks,
            True,
        )
    if snapshot_age is not None and snapshot_is_stale(snapshot, snapshot_age):
        return HealthReport(
            WorkerPhase.UNRESPONSIVE,
            HealthStatus.ERROR,
            "Worker not responding",
            f"No update received for {human_duration(snapshot_age)}. The worker may be stuck or overloaded.",
            checks,
            True,
        )
    if snapshot.gpu_torch_incompatible:
        reason = snapshot.gpu_torch_incompatible_reason or (
            "The installed PyTorch does not include CUDA kernels for this GPU, so jobs cannot run."
        )
        return HealthReport(
            WorkerPhase.DEGRADED,
            HealthStatus.ERROR,
            "PyTorch cannot use this GPU",
            f"{reason} The worker has stopped popping jobs until this is fixed.",
            checks,
            True,
        )
    if snapshot.accelerator_unusable:
        reason = snapshot.accelerator_unusable_reason or (
            "The accelerator refused work at start, which is a host driver fault."
        )
        return HealthReport(
            WorkerPhase.DEGRADED,
            HealthStatus.ERROR,
            "The GPU driver is refusing work",
            f"{reason} The worker has stopped popping jobs until this is fixed.",
            checks,
            True,
        )
    if _server_maintenance_active(snapshot, optimistic_server_maintenance=optimistic_server_maintenance):
        return HealthReport(
            WorkerPhase.MAINTENANCE,
            HealthStatus.WARN,
            "Maintenance mode",
            _maintenance_detail(snapshot, optimistic_server_maintenance=optimistic_server_maintenance),
            checks,
            False,
        )

    if snapshot.user_info_failed or snapshot.in_error_backoff:
        reason = snapshot.user_info_failed_reason or "Job pops keep failing. The server or network is unreachable."
        return HealthReport(
            WorkerPhase.DISCONNECTED,
            HealthStatus.ERROR,
            "Connection problem",
            f"Cannot reach the AI Horde API. {reason}",
            checks,
            False,
        )
    if snapshot.too_many_consecutive_failed_jobs:
        return HealthReport(
            WorkerPhase.DEGRADED,
            HealthStatus.ERROR,
            "Repeated job failures",
            f"{snapshot.consecutive_failed_jobs} jobs failed in a row, so the worker paused to recover. "
            "Check the logs.",
            checks,
            False,
        )
    if snapshot.maintenance_mode or snapshot.worker_details_paused:
        local_pause = snapshot.supervisor_paused and not (
            snapshot.worker_details_paused or snapshot.self_throttle_paused
        )
        return HealthReport(
            WorkerPhase.PAUSED,
            HealthStatus.INFO if local_pause else HealthStatus.WARN,
            "Paused",
            _maintenance_detail(snapshot, optimistic_server_maintenance=optimistic_server_maintenance),
            checks,
            False,
        )
    held_intake = held_image_intake(snapshot)
    if held_intake is not None:
        return _held_image_intake_report(snapshot, held_intake, checks)

    # A text job runs in the external backend and moves no lane's state, so the flow's own count of jobs in
    # hand is what says a text worker is working. The backend's process state is not read for this: a backend
    # that is up is ready to serve, which is not the same as serving.
    serving = snapshot.text_jobs_in_flight > 0 or any(
        process.last_process_state in _INFERENCE_STATES for process in snapshot.processes if not process.is_external
    )
    if serving:
        kudos = "" if snapshot.kudos_per_hour is None else f" · {snapshot.kudos_per_hour:,.0f} kudos/hr"
        return HealthReport(
            WorkerPhase.SERVING,
            HealthStatus.OK,
            f"Serving: {snapshot.num_jobs_submitted} jobs done{kudos}",
            "Generating for the horde.",
            checks,
            True,
        )

    if _is_warming_up(snapshot):
        what, detail = _warmup_detail(snapshot)
        return HealthReport(WorkerPhase.WARMING_UP, HealthStatus.INFO, f"Warming up: {what}", detail, checks, True)

    # The text backend sits where image warming-up sits: a worker whose image side is further along the
    # ladder (serving a job, or still loading its own models) keeps that headline, and a scribe whose
    # backend is not up is not "ready" for anything.
    text_posture = _text_posture_report(snapshot, checks)
    if text_posture is not None:
        return text_posture

    idle_for = snapshot.seconds_since_last_pop
    # The empty-offer counter is cumulative. Only use it as a fallback without a clock for the last attempt.
    if (idle_for if idle_for is not None else snapshot.time_spent_no_jobs_available) > IDLE_SECONDS:
        return HealthReport(
            WorkerPhase.IDLE,
            HealthStatus.INFO,
            "Idle, waiting for work",
            "Recent offers found no matching jobs. The worker will keep checking."
            if snapshot.last_pop_no_jobs_available
            else "No recent check for work. Check intake gates and API connectivity.",
            checks,
            False,
        )

    if snapshot.last_pop_no_jobs_available:
        detail = "No jobs were available on the last check (low demand or your config matched none)."
        why = summarize_skips(snapshot.last_pop_skipped_reasons)
        if why:
            detail += f" Recently skipped: {why}."
        reduced = summarize_reduced_skips(snapshot)
        if reduced:
            detail += f" {reduced}."
        return HealthReport(
            WorkerPhase.READY,
            HealthStatus.OK,
            "Ready, no jobs available right now",
            detail,
            checks,
            False,
        )

    return HealthReport(
        WorkerPhase.READY,
        HealthStatus.OK,
        "Ready, waiting for the next job",
        "Models are loaded and the worker is ready to serve.",
        checks,
        False,
    )


def held_image_intake(snapshot: WorkerStateSnapshot) -> HeldImageIntake | None:
    """Return the worker's pop-liveness concern about its image intake, or None while it has none.

    The worker applies the bounds and the exemptions, including the one for a worker that serves no image
    work, and this renders its verdict. A worker still warming up is excluded: the gates held while its
    processes come up are part of that start, and the warm-up headline covers them.
    """
    verdict = snapshot.pop_liveness
    if verdict.level is None or verdict.silent_seconds is None or verdict.detail is None:
        return None
    if _is_warming_up(snapshot):
        return None
    status = HealthStatus.ERROR if verdict.level == "error" else HealthStatus.WARN
    return HeldImageIntake(status=status, silent_seconds=verdict.silent_seconds, detail=verdict.detail)


def _held_image_intake_report(
    snapshot: WorkerStateSnapshot,
    held: HeldImageIntake,
    checks: list[HealthCheck],
) -> HealthReport:
    """Return the headline for a held image intake, naming the work that goes on without it.

    Ahead of the serving headline because the flows still working can hide the one that stopped: a text job
    in flight reads as serving while no image job has been taken for hours.
    """
    continuing = _work_continuing(snapshot)
    detail = held.detail
    if continuing:
        verb = "continues" if len(continuing) == 1 else "continue"
        joined = " and ".join(continuing)
        detail += f" {joined[:1].upper()}{joined[1:]} {verb}."
    return HealthReport(
        WorkerPhase.DEGRADED,
        held.status,
        f"Image intake held for {human_duration(held.silent_seconds)}",
        detail,
        checks,
        bool(continuing),
    )


def _work_continuing(snapshot: WorkerStateSnapshot) -> list[str]:
    """Return the work in hand that goes on while the image intake is held, in operator words."""
    continuing: list[str] = []
    image_lane_busy = any(
        process.last_process_state in _INFERENCE_STATES and not process.last_process_state.startswith("ALCHEMY")
        for process in snapshot.processes
        if not process.is_external
    )
    if image_lane_busy:
        continuing.append("accepted image jobs")
    if snapshot.text_jobs_in_flight > 0:
        continuing.append("text generation")
    if snapshot.alchemy_forms_in_flight + snapshot.alchemy_forms_pending > 0:
        continuing.append("alchemy")
    return continuing


def _pop_intake_check(snapshot: WorkerStateSnapshot) -> HealthCheck | None:
    """Render the worker's pop-liveness verdict on its image intake, or None while it has no concern."""
    held = held_image_intake(snapshot)
    if held is None:
        return None
    return HealthCheck(POP_INTAKE_CHECK_NAME, held.status, held.detail)


def snapshot_is_stale(snapshot: WorkerStateSnapshot, age: float) -> bool:
    """Return whether a reading is too old to present as current, allowing for active downloads."""
    return age > _stale_threshold(snapshot)


def _stale_threshold(snapshot: WorkerStateSnapshot) -> float:
    """The staleness budget for this snapshot: extended while a model download/load is in flight.

    Reads the *last* snapshot we have (possibly the stale one itself): if it shows any process mid
    download or load, a longer silence is expected and tolerated before declaring the worker stuck.
    """
    if any(process.last_process_state in _LOADING_STATES for process in snapshot.processes if not process.is_external):
        return STALE_SNAPSHOT_DOWNLOAD_SECONDS
    return STALE_SNAPSHOT_SECONDS


def summarize_skips(skipped_reasons: dict[str, int], *, limit: int = 4) -> str:
    """Render the last pop's skip reasons as a compact, count-ordered phrase ("3 models · 1 nsfw")."""
    ranked = sorted(((reason, count) for reason, count in skipped_reasons.items() if count), key=lambda r: -r[1])
    return " · ".join(f"{count} {reason}" for reason, count in ranked[:limit])


def summarize_reduced_skips(snapshot: WorkerStateSnapshot, *, limit: int = 4) -> str:
    """Render the last reduced-size pop's skip reasons with the size it asked at, or "" when none is outstanding.

    A constrained model rides its own pop at a lowered ``max_power``, so its "no work" answer is a different
    question from the regular lane's and is shown as its own line, only while such a pop has gone unanswered.
    """
    skips = summarize_skips(snapshot.last_reduced_pop_skipped_reasons, limit=limit)
    if not skips:
        return ""
    size = snapshot.last_reduced_pop_max_power
    label = f"reduced-size pop (max_power {size})" if size is not None else "reduced-size pop"
    return f"{label}: {skips}"


def _server_maintenance_active(
    snapshot: WorkerStateSnapshot,
    *,
    optimistic_server_maintenance: bool = False,
) -> bool:
    """True when the horde, the last pop response, or the TUI's pending command says maintenance is active."""
    return optimistic_server_maintenance or snapshot.worker_details_maintenance or snapshot.last_pop_maintenance_mode


def _maintenance_detail(
    snapshot: WorkerStateSnapshot,
    *,
    optimistic_server_maintenance: bool = False,
) -> str:
    """Explain a paused/maintenance worker, naming the source (horde-forced, self-throttle, or local)."""
    if (
        optimistic_server_maintenance
        and not snapshot.worker_details_maintenance
        and not snapshot.last_pop_maintenance_mode
    ):
        return (
            "The dashboard asked the horde to turn maintenance on. It is shown here before the horde "
            "confirms the change."
        )
    note_on_maintenance = (
        " If you did not set this, the worker faulted or timed out on several jobs."
        " Check the diagnostics and logs and fix the cause before clearing maintenance mode,"
        " or the horde will set it again."
    )

    if snapshot.worker_details_maintenance or snapshot.worker_details_paused:
        what = "maintenance" if snapshot.worker_details_maintenance else "paused"
        held = held_workers_phrase(snapshot)
        subject = f"the {held} worker" if held else "this worker"
        return (
            f"The horde has {subject} set to {what} (server-side). It will not be given new jobs until "
            "this is cleared. In-flight jobs finish. Press the Maintenance (horde) key to change it."
            f"{note_on_maintenance}"
        )
    if snapshot.last_pop_maintenance_mode:
        return (
            "The horde refused the last job pop with a maintenance-mode error and has stopped sending this "
            "worker jobs. Press the Maintenance (horde) key to clear it."
            f"{note_on_maintenance}"
        )
    if snapshot.self_throttle_paused:
        if snapshot.supervisor_paused:
            return "New requests must wait for both the automatic cooldown and the local pause to end."
        return "The worker will try again automatically after a cooldown. If this repeats, check Diagnostics."
    return "Not popping new jobs (locally paused). In-flight jobs will finish."


def _is_warming_up(snapshot: WorkerStateSnapshot) -> bool:
    """True before any process has become ready/serving (startup, first model load).

    A worker serving only text starts no child of its own, so an empty process list there is its steady
    state and the text backend's posture is the headline instead. A snapshot that reports no workloads
    is read as one that will start children.
    """
    inference_processes = [process for process in snapshot.processes if not process.is_external]
    if not inference_processes:
        return snapshot.enabled_workloads != [WorkloadKind.TEXT_GENERATION.value]
    if any(process.last_process_state in (_READY_STATES | _INFERENCE_STATES) for process in inference_processes):
        return False
    return any(process.last_process_state in _LOADING_STATES for process in inference_processes)


def _warmup_detail(snapshot: WorkerStateSnapshot) -> tuple[str, str]:
    """Describe what the worker is doing while warming up (downloading/loading which model)."""
    for process in snapshot.processes:
        if process.is_external:
            continue
        model = process.loaded_horde_model_name or "models"
        if process.last_process_state == "DOWNLOADING_MODEL":
            return f"downloading {model}", "Fetching model weights. First-time downloads can be large."
        if process.last_process_state == "PRELOADING_MODEL":
            return f"loading {model} into VRAM", "Moving the model onto the GPU."
    return "starting processes", "Spawning and initialising the inference processes."


def _build_checks(
    snapshot: WorkerStateSnapshot,
    snapshot_age: float | None,
    *,
    optimistic_server_maintenance: bool = False,
) -> list[HealthCheck]:
    """Build the supporting health checklist from a snapshot."""
    checks: list[HealthCheck] = []

    checks.append(_api_check(snapshot, optimistic_server_maintenance=optimistic_server_maintenance))
    # Second, so that when it ties another row for the worst status the status bar names the held intake.
    pop_intake = _pop_intake_check(snapshot)
    if pop_intake is not None:
        checks.append(pop_intake)

    if snapshot.gpu_torch_incompatible:
        checks.append(
            HealthCheck(
                "PyTorch/GPU",
                HealthStatus.ERROR,
                snapshot.gpu_torch_incompatible_reason or "Installed PyTorch does not include kernels for this GPU.",
            )
        )
    if snapshot.accelerator_unusable:
        checks.append(
            HealthCheck(
                "GPU driver",
                HealthStatus.ERROR,
                snapshot.accelerator_unusable_reason or "The accelerator refused work at start.",
            )
        )
    checks.extend(_per_card_checks(snapshot))
    checks.extend(_model_fit_checks(snapshot))
    checks.extend(_text_checks(snapshot))
    checks.append(_disk_check(snapshot))
    if snapshot.lora_pops_blocked_by_disk:
        checks.append(
            HealthCheck(
                "LoRA",
                HealthStatus.ERROR,
                "Disabled. The LoRA cache disk is full and cannot be cleared. Free disk space to enable LoRA again.",
            )
        )
    if snapshot.post_processing_disabled:
        checks.append(
            HealthCheck(
                "Post-processing",
                HealthStatus.WARN,
                snapshot.post_processing_disabled_reason or "Disabled after post-processing failures.",
            )
        )
    elif snapshot.config.allow_post_processing and snapshot.post_processing_offered is False:
        # The breaker row above already explains its own withholding; this covers the per-pop reasons that
        # leave the configured flag True while the request on the wire says False.
        checks.append(
            HealthCheck(
                "Post-processing",
                HealthStatus.WARN,
                f"Not offered: {snapshot.post_processing_offer_withheld_reason or 'reason not reported'}",
            )
        )

    if snapshot.too_many_consecutive_failed_jobs:
        checks.append(
            HealthCheck("Job health", HealthStatus.ERROR, f"{snapshot.consecutive_failed_jobs} consecutive failures")
        )
    elif snapshot.consecutive_failed_jobs > 0:
        failed = snapshot.consecutive_failed_jobs
        checks.append(
            HealthCheck("Job health", HealthStatus.WARN, f"{failed} consecutive failure{'' if failed == 1 else 's'}")
        )
    else:
        checks.append(HealthCheck("Job health", HealthStatus.OK, "OK"))

    recovery_check = _process_recovery_check(snapshot)
    if recovery_check is not None:
        checks.append(recovery_check)

    skips = summarize_skips(snapshot.last_pop_skipped_reasons)
    if skips:
        checks.append(HealthCheck("Work", HealthStatus.INFO, f"Last pop skipped: {skips}"))
    reduced = summarize_reduced_skips(snapshot)
    if reduced:
        checks.append(HealthCheck("Work", HealthStatus.INFO, f"Last {reduced}"))

    if snapshot_age is not None:
        responsive = snapshot_age <= _stale_threshold(snapshot)
        status = HealthStatus.OK if responsive else HealthStatus.ERROR
        checks.append(HealthCheck("Responsiveness", status, f"Last update {human_duration(snapshot_age)} ago"))

    return checks


def _process_recovery_check(snapshot: WorkerStateSnapshot) -> HealthCheck | None:
    """Report the child processes this session has replaced, or None while it has replaced none.

    Its own check rather than a branch of the job-failure one: a replaced lane is not a failed job, and
    reporting it under that name sent operators looking through job diagnostics that had nothing to show.
    The count only ever rises, so severity follows how recently the last replacement happened: a lane that
    is cycling now is worth attention, while a startup replacement the worker recovered from hours ago is
    history, and keeping it at WARN would leave the dashboard's headline warning for the rest of the run.
    """
    if snapshot.num_process_recoveries <= 0:
        return None

    count = snapshot.num_process_recoveries
    detail = f"{count} process {'recovery' if count == 1 else 'recoveries'} this session"

    last = snapshot.last_process_recovery_time
    if last is None:
        return HealthCheck("Processes", HealthStatus.INFO, detail)

    age = max(0.0, snapshot.timestamp - last)
    lane = snapshot.last_process_recovery_lane
    detail = f"{detail}, last {human_duration(age)} ago{f' ({lane})' if lane else ''}"
    status = HealthStatus.WARN if age <= PROCESS_RECOVERY_WARN_SECONDS else HealthStatus.INFO
    return HealthCheck("Processes", status, detail)


def _api_check(
    snapshot: WorkerStateSnapshot,
    *,
    optimistic_server_maintenance: bool = False,
) -> HealthCheck:
    """A single check folding API reachability and horde registration into one row.

    Connectivity dominates: an unreachable or backing-off API is reported first, since registration is
    meaningless while the worker cannot talk to the horde. Once reachable, the detail names whether the
    horde has acknowledged this worker so both facts read from one line.
    """
    if _server_maintenance_active(snapshot, optimistic_server_maintenance=optimistic_server_maintenance):
        return HealthCheck("API", HealthStatus.INFO, "Worker is in horde maintenance mode")
    if snapshot.user_info_failed:
        reason = snapshot.user_info_failed_reason or "request failed"
        return HealthCheck("API", HealthStatus.ERROR, f"AI Horde API unreachable ({reason})")
    if snapshot.in_error_backoff:
        return HealthCheck("API", HealthStatus.WARN, "Backing off after pop failures")
    if snapshot.worker_registered:
        return HealthCheck("API", HealthStatus.OK, f"Reachable, registered as {snapshot.config.worker_display_name}")
    return HealthCheck("API", HealthStatus.INFO, "Reachable, not yet acknowledged by the horde")


def _per_card_checks(snapshot: WorkerStateSnapshot) -> list[HealthCheck]:
    """Per-card VRAM-pressure / unservable-model checks, only on a multi-GPU host (quiet on single-GPU).

    A single-GPU host's VRAM and faults are already covered by the GPU and job-health checks, so this stays
    silent there to avoid a redundant row. On a multi-GPU host a healthy fleet gets one reassuring summary,
    while a pressured or quarantining card gets its own named WARN so the operator can see *which* card needs
    attention rather than a blurred worker-wide figure.
    """
    cards = snapshot.per_card
    if len(cards) <= 1:
        return []
    problems: list[HealthCheck] = []
    for card in cards:
        name = f"GPU {card.device_index}"
        if card.is_vram_pressured:
            free = "?" if card.free_vram_mb is None else f"{card.free_vram_mb / 1024:.1f}G"
            problems.append(HealthCheck(name, HealthStatus.WARN, f"VRAM pressure: only {free} free"))
        elif card.unservable_models:
            count = len(card.unservable_models)
            problems.append(
                HealthCheck(
                    name,
                    HealthStatus.WARN,
                    f"{count} model{'' if count == 1 else 's'} not run on this card after repeated faults",
                ),
            )
    if problems:
        return problems
    return [HealthCheck("GPUs", HealthStatus.OK, f"{len(cards)} cards healthy")]


def _model_fit_checks(snapshot: WorkerStateSnapshot) -> list[HealthCheck]:
    """Per-card model-fit rows: models the card cannot run at all, and models it runs only at reduced size.

    Silent when every configured model fits at the configured ``max_power``. An unserviceable model is an
    ERROR because the operator configured something the worker silently never offers; a constrained model is
    a WARN because it is still served, only with pops asking for smaller jobs.
    """
    rows: list[HealthCheck] = []
    for card in snapshot.per_card:
        name = f"Models GPU {card.device_index}" if len(snapshot.per_card) > 1 else "Models"
        if card.unserviceable_models:
            names = ", ".join(card.unserviceable_models[:3])
            more = f" (+{len(card.unserviceable_models) - 3})" if len(card.unserviceable_models) > 3 else ""
            rows.append(HealthCheck(name, HealthStatus.ERROR, f"Not offered, cannot fit this card: {names}{more}"))
        if card.constrained_models:
            names = ", ".join(f"{model} (max_power {cap})" for model, cap in list(card.constrained_models.items())[:3])
            more = f" (+{len(card.constrained_models) - 3})" if len(card.constrained_models) > 3 else ""
            rows.append(
                HealthCheck(name, HealthStatus.WARN, f"Offered with a lower max_power: {names}{more}"),
            )
    return rows


TEXT_BACKEND_CHECK_NAME = "Text backend"
"""Names the readiness row. A surface that rewords a finding matches on the name, so the two text rows
are named apart: "the backend never started" and "a generation stopped mid-flight" are different
situations with different remedies."""

TEXT_GENERATION_CHECK_NAME = "Text generation"
"""Names the stall row (see :data:`TEXT_BACKEND_CHECK_NAME`)."""


@dataclasses.dataclass(frozen=True)
class TextBackendWait:
    """Represents a text backend that is not ready yet, and how long that has been true."""

    managed: bool
    """Whether the worker launches the backend itself, which decides the remedy and the wording."""
    seconds: float | None
    """How long the worker has been waiting for the backend to answer, measured from its launch attempt.

    None while a managed backend has not been launched at all, which is the worker obtaining the program:
    a first run downloads it, and nothing about that is the backend failing to start."""
    provision_error: str | None = None
    """Why the program could not be obtained, or None while that has not happened.

    A backend that cannot be obtained is never launched and so never late, which is exactly why this is
    reported rather than waited on: no clock would ever run out."""
    credentials_refused: bool = False
    """Whether the backend responded and refused the worker's credentials, reported at once for the same
    reason: it is not late, and waiting changes nothing."""


def text_backend_wait(snapshot: WorkerStateSnapshot) -> TextBackendWait | None:
    """Return how long the scribe's backend has been unready, or None when there is nothing to report.

    The clock a managed backend is judged by starts at its launch attempt rather than at the flow's first
    look, because the worker legitimately spends minutes obtaining the program before there is anything to
    launch. An attached backend has no launch the worker can time, so its clock is the readiness gate's own.
    """
    if not snapshot.config.scribe or snapshot.text_backend_ready or not snapshot.timestamp:
        return None
    if snapshot.config.text_backend_managed:
        detail = _text_backend_detail(snapshot)
        launching_since = detail.launching_since if detail is not None else None
        provision_error = detail.provision_error if detail is not None else None
        seconds = None if launching_since is None else max(0.0, snapshot.timestamp - launching_since)
        return TextBackendWait(managed=True, seconds=seconds, provision_error=provision_error)
    if snapshot.text_backend_not_ready_since is None:
        return None
    return TextBackendWait(
        managed=False,
        seconds=max(0.0, snapshot.timestamp - snapshot.text_backend_not_ready_since),
        credentials_refused=snapshot.text_backend_credentials_refused,
    )


def _text_backend_detail(snapshot: WorkerStateSnapshot) -> TextBackendDetail | None:
    """Return the supervised text backend's row detail, or None when the snapshot carries no such row."""
    for process in snapshot.processes:
        if process.text_backend is not None:
            return process.text_backend
    return None


def _text_posture_report(snapshot: WorkerStateSnapshot, checks: list[HealthCheck]) -> HealthReport | None:
    """Return the headline a scribe's unready backend earns, or None when it has nothing to say.

    A backend still being obtained or started is warming up, on the same footing as an image worker loading
    its first model. Past the worker's own patience the cold start has stopped being a cold start and the
    worker is serving nothing, which is a degraded worker rather than a slow one; past twice that, the
    headline includes the remedy, because by then nothing is going to happen without the operator.
    """
    wait = text_backend_wait(snapshot)
    if wait is None:
        return None
    if wait.provision_error is not None:
        return HealthReport(
            WorkerPhase.DEGRADED,
            HealthStatus.ERROR,
            "Text backend could not be obtained",
            f"{wait.provision_error} No text jobs can be served until the program is available. "
            "`text_backend_executable` can point at one you already have.",
            checks,
            False,
        )
    if wait.seconds is None:
        return HealthReport(
            WorkerPhase.WARMING_UP,
            HealthStatus.INFO,
            "Warming up: obtaining the text backend",
            "Fetching the text-inference program before it can be started. A first run downloads it.",
            checks,
            True,
        )
    patience = snapshot.config.text_backend_ready_patience_seconds
    if wait.seconds <= patience:
        started_by = "starting" if wait.managed else "waiting for"
        return HealthReport(
            WorkerPhase.WARMING_UP,
            HealthStatus.INFO,
            f"Warming up: {started_by} the text backend, {human_duration(wait.seconds)} so far",
            "Loading the model into the backend. No text jobs are popped until the backend reports a loaded model.",
            checks,
            True,
        )
    failed = wait.seconds > patience * 2
    detail = (
        f"The backend has reported no loaded model. {_text_backend_remedy(wait)}"
        if failed
        else "The backend has not reported a loaded model yet. A large model on a cold disk can take minutes."
    )
    return HealthReport(
        WorkerPhase.DEGRADED,
        HealthStatus.ERROR if failed else HealthStatus.WARN,
        f"Text backend not ready for {human_duration(wait.seconds)}",
        detail,
        checks,
        True,
    )


def _text_backend_remedy(wait: TextBackendWait) -> str:
    """Return what an operator should look at for a backend that is not answering."""
    if wait.credentials_refused:
        return "Set `text_backend_password` to the password your backend was started with."
    if wait.managed:
        return "The worker launches it. See the Text Backend row and logs/text_backend.log."
    return "Check that it is running and that `kai_url` is its address."


def _text_checks(snapshot: WorkerStateSnapshot) -> list[HealthCheck]:
    """Text-generation rows: a backend that will not become ready, and a generation that stopped.

    Silent on a worker whose operator did not select the scribe role, which is nearly every worker: a
    row about a backend nobody configured is noise on every other dashboard. Silent, too, while the worker
    is still obtaining a managed backend, which is work in progress rather than a backend that is late; a
    program that could not be obtained at all is reported at once instead, since no clock would run out.

    Both thresholds come off the config summary rather than being stated here, so the dashboard's verdict
    and the worker's own patience cannot drift apart. Readiness escalates rather than alarming at once
    because a cold start legitimately runs to minutes: past the gate's own patience it is worth saying,
    and past twice that the backend is not starting at all.
    """
    if not snapshot.config.scribe:
        return []
    rows: list[HealthCheck] = []
    wait = text_backend_wait(snapshot)
    patience = snapshot.config.text_backend_ready_patience_seconds
    if wait is not None and wait.provision_error is not None:
        rows.append(HealthCheck(TEXT_BACKEND_CHECK_NAME, HealthStatus.ERROR, wait.provision_error))
    elif wait is not None and wait.credentials_refused:
        rows.append(
            HealthCheck(
                TEXT_BACKEND_CHECK_NAME,
                HealthStatus.ERROR,
                "The text backend refused the worker's credentials, so no text jobs are being popped. "
                f"{_text_backend_remedy(wait)}",
            ),
        )
    elif wait is not None and wait.seconds is not None and wait.seconds > patience:
        failed = wait.seconds > patience * 2
        rows.append(
            HealthCheck(
                TEXT_BACKEND_CHECK_NAME,
                HealthStatus.ERROR if failed else HealthStatus.WARN,
                f"No loaded model reported for {human_duration(wait.seconds)}, so no text jobs are being "
                f"popped. {_text_backend_remedy(wait)}",
            ),
        )
    stalled = _text_stall_seconds(snapshot)
    if stalled is not None:
        rows.append(
            HealthCheck(
                TEXT_GENERATION_CHECK_NAME,
                HealthStatus.WARN,
                f"A text generation has produced nothing for {human_duration(stalled)}. The worker abandons a "
                f"generation after {snapshot.config.text_stall_seconds:.0f}s without output (`text_stall_seconds`) "
                "and faults the job.",
            ),
        )
    return rows


def _text_stall_seconds(snapshot: WorkerStateSnapshot) -> float | None:
    """Return the longest silence on an in-flight text generation past its bound, or None when none is.

    The worker's own bound plus one snapshot interval, so the check never fires on a generation the
    worker is in the act of abandoning: by the time the dashboard could warn, the next snapshot has
    already dropped the row.
    """
    bound = snapshot.config.text_stall_seconds + snapshot.snapshot_interval_seconds
    stalled = [
        entry.progress_age_seconds
        for entry in snapshot.work_ledger
        if entry.workload is WorkloadKind.TEXT_GENERATION
        and entry.progress_age_seconds is not None
        and entry.progress_age_seconds > bound
    ]
    return max(stalled) if stalled else None


def gpu_duty_low_cards(snapshot: WorkerStateSnapshot) -> list[int]:
    """Device indices of cards that are near-idle while a job is in flight on them, ascending.

    The duty cycle itself is surfaced in the Trends region rather than as a health row, so this lets that
    region flag the concerning case (a job running against an idle card) without duplicating a check.

    Decided per card: a worker driving several cards has one duty cycle per card, and a busy card beside a
    starved one reduces to a worker-wide figure that flags neither. A card qualifies only on its own
    evidence: its own processes mid-job and its own sampled duty near zero. When no per-card duty is
    present the worker-wide figure stands in for every busy card, which is exact on a single-card worker.
    """
    duty_per_card = snapshot.gpu_utilization_mean_percent_per_card
    busy_cards = {
        process.device_index
        for process in snapshot.processes
        if not process.is_external
        and process.device_index is not None
        and process.last_process_state in _INFERENCE_STATES
    }
    low: list[int] = []
    for device_index in sorted(busy_cards):
        duty = duty_per_card.get(device_index) if duty_per_card else snapshot.gpu_utilization_mean_percent
        if duty is not None and duty < _GPU_DUTY_LOW_PERCENT:
            low.append(device_index)
    return low


def is_gpu_duty_low(snapshot: WorkerStateSnapshot) -> bool:
    """True when any driven card is near-idle while a job is in flight on it."""
    return bool(gpu_duty_low_cards(snapshot))


def _disk_check(snapshot: WorkerStateSnapshot) -> HealthCheck:
    """A free-disk check against the worker's warning floor."""
    if not snapshot.disk_free_bytes:
        return HealthCheck("Disk", HealthStatus.INFO, "Free space not sampled")
    worst_path, worst_free = min(snapshot.disk_free_bytes.items(), key=lambda item: item[1])
    if worst_free < _DISK_FLOOR_BYTES:
        return HealthCheck("Disk", HealthStatus.WARN, f"Low: {human_bytes(worst_free)} free on {worst_path}")
    return HealthCheck("Disk", HealthStatus.OK, f"{human_bytes(worst_free)} free")


def build_offline_checks(config_path: Path) -> list[HealthCheck]:
    """Build pre-flight checks shown while the worker is stopped (config presence, free disk).

    Unlike :func:`derive`, this touches the filesystem: it reads the config file and queries free disk
    space. Both are cheap and wrapped so a failure degrades to an informational check rather than
    raising into the UI tick.
    """
    return [_config_file_check(config_path), _offline_disk_check()]


def _config_file_check(config_path: Path) -> HealthCheck:
    """Check that the bridgeData config exists and parses, for the stopped-worker pre-flight."""
    if not config_path.exists():
        return HealthCheck("Config", HealthStatus.WARN, f"{config_path} not found. Getting started creates it.")
    from ruamel.yaml import YAMLError

    from horde_worker_regen.tui.config_form import load_config

    try:
        load_config(config_path)
    except (OSError, YAMLError) as config_error:
        return HealthCheck("Config", HealthStatus.ERROR, f"{config_path} is unreadable: {config_error}")
    return HealthCheck("Config", HealthStatus.OK, f"{config_path} present and valid")


def _offline_disk_check() -> HealthCheck:
    """Check free space on the model-cache disk (or the working directory) before the worker starts."""
    cache_home = os.environ.get("AIWORKER_CACHE_HOME")
    target = Path(cache_home) if cache_home else Path.cwd()
    probe = target if target.exists() else Path.cwd()
    try:
        free_bytes = shutil.disk_usage(probe).free
    except OSError as disk_error:
        return HealthCheck("Disk", HealthStatus.INFO, f"Free space unavailable: {disk_error}")
    if free_bytes < _DISK_FLOOR_BYTES:
        return HealthCheck("Disk", HealthStatus.WARN, f"Low: {human_bytes(free_bytes)} free on {probe}")
    return HealthCheck("Disk", HealthStatus.OK, f"{human_bytes(free_bytes)} free on {probe}")
