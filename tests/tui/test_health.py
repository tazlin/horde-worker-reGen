"""Unit tests for the worker health/phase derivation."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from horde_worker_regen.process_management.ipc.supervisor_channel import (
    PopLivenessSnapshot,
    ProcessSnapshot,
    TextBackendDetail,
    WholeCardResidencyStatus,
    WorkerConfigSummary,
    WorkerFatalConfigError,
    WorkerStateSnapshot,
    WorkLedgerEntry,
    WorkLedgerProgressUnit,
    WorkLedgerStage,
)
from horde_worker_regen.process_management.scheduling.workload_flow import WorkloadKind
from horde_worker_regen.tui.health import (
    POP_INTAKE_CHECK_NAME,
    PROCESS_RECOVERY_WARN_SECONDS,
    TEXT_BACKEND_CHECK_NAME,
    TEXT_GENERATION_CHECK_NAME,
    HealthCheck,
    HealthStatus,
    HomeHelp,
    WorkerPhase,
    build_offline_checks,
    derive,
    gpu_duty_low_cards,
    home_status,
    summarize_reduced_skips,
    summarize_skips,
)
from horde_worker_regen.tui.worker_launcher import SupervisorStatus


def _process(state: str, **overrides: object) -> ProcessSnapshot:
    base: dict[str, object] = {
        "process_id": 0,
        "process_type": "INFERENCE",
        "last_process_state": state,
        "is_alive": True,
        "is_busy": state != "WAITING_FOR_JOB",
    }
    base.update(overrides)
    return ProcessSnapshot(**base)  # type: ignore[arg-type]


def _snapshot(**overrides: object) -> WorkerStateSnapshot:
    base: dict[str, object] = {
        "config": WorkerConfigSummary(dreamer_name="Test", worker_version="12.0.0"),
        "worker_registered": True,
    }
    base.update(overrides)
    return WorkerStateSnapshot(**base)  # type: ignore[arg-type]


def test_no_snapshot_is_initializing() -> None:
    """Before the first snapshot (while starting) the phase is INITIALIZING."""
    report = derive(None, SupervisorStatus.STARTING, None)
    assert report.phase is WorkerPhase.INITIALIZING
    assert report.animated is True


def test_supervisor_crashed_and_restarting() -> None:
    """Supervisor-level crash/restart states surface directly."""
    assert derive(None, SupervisorStatus.CRASHED, None).phase is WorkerPhase.CRASHED
    assert derive(None, SupervisorStatus.RESTARTING, None).phase is WorkerPhase.RESTARTING
    assert derive(None, SupervisorStatus.STOPPED, None).phase is WorkerPhase.STOPPED


def test_crashed_with_fatal_error_shows_specific_reason() -> None:
    """A fatal config error replaces the generic crash message with its title and remedy detail."""
    fatal = WorkerFatalConfigError(
        title="Worker name problem",
        detail="Worker name 'Foo' is already registered to another account; choose a different name.",
    )
    report = derive(None, SupervisorStatus.CRASHED, None, fatal_error=fatal)
    assert report.phase is WorkerPhase.CRASHED
    assert report.headline == "Worker name problem"
    assert "already registered to another account" in report.detail
    assert "will not restart until this is fixed" in report.detail


def test_serving_when_a_process_is_inferencing() -> None:
    """A process mid-inference yields the SERVING phase (OK)."""
    report = derive(
        _snapshot(processes=[_process("INFERENCE_STARTING")], num_jobs_submitted=5), SupervisorStatus.RUNNING, 0.5
    )
    assert report.phase is WorkerPhase.SERVING
    assert report.severity is HealthStatus.OK
    assert report.animated is True


def test_disconnected_on_user_info_failure() -> None:
    """A failed user-info call surfaces as DISCONNECTED with an ERROR connectivity check."""
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            user_info_failed=True,
            user_info_failed_reason="HTTP error",
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.DISCONNECTED
    assert report.severity is HealthStatus.ERROR
    connectivity = next(check for check in report.checks if check.name == "API")
    assert connectivity.status is HealthStatus.ERROR


def test_unresponsive_on_stale_snapshot() -> None:
    """A snapshot older than the staleness threshold means the worker is unresponsive."""
    report = derive(_snapshot(processes=[_process("WAITING_FOR_JOB")]), SupervisorStatus.RUNNING, 30.0)
    assert report.phase is WorkerPhase.UNRESPONSIVE
    assert report.severity is HealthStatus.ERROR


def test_stale_but_shutting_down_reads_as_shutting_down_not_unresponsive() -> None:
    """A worker that announced shutdown and then went quiet is tearing down, not wedged.

    This is the clean-stop false alarm: once the control loop ends the inference/safety children and
    unwinds, it stops stamping liveness, so the snapshot ages past the staleness threshold. Because the
    last snapshot said ``shutting_down``, that silence must read as SHUTTING_DOWN, not UNRESPONSIVE.
    """
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], shutting_down=True),
        SupervisorStatus.RUNNING,
        30.0,
    )
    assert report.phase is WorkerPhase.SHUTTING_DOWN
    assert report.severity is HealthStatus.INFO
    assert "ending its processes" in report.detail.lower()


def test_shutting_down_with_fresh_snapshot_is_still_shutting_down() -> None:
    """A shutting-down worker that is still reporting shows the in-flight-drain detail."""
    report = derive(
        _snapshot(processes=[_process("INFERENCE_STARTING")], shutting_down=True),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.SHUTTING_DOWN
    assert "in-flight" in report.detail.lower()


def test_brief_silence_under_base_threshold_is_not_unresponsive() -> None:
    """A silence between the old (8s) and new (20s) base threshold must not read as unresponsive."""
    report = derive(_snapshot(processes=[_process("WAITING_FOR_JOB")]), SupervisorStatus.RUNNING, 15.0)
    assert report.phase is not WorkerPhase.UNRESPONSIVE


def test_download_in_flight_gets_a_longer_staleness_grace() -> None:
    """While a download/load is in flight the unresponsive alarm holds off past the base threshold."""
    downloading = _snapshot(processes=[_process("DOWNLOADING_MODEL", loaded_horde_model_name="SomeModel")])
    # Past the 20s base budget but within the 90s download budget: not unresponsive (it is warming up).
    report = derive(downloading, SupervisorStatus.RUNNING, 45.0)
    assert report.phase is not WorkerPhase.UNRESPONSIVE
    # Far enough past even the download budget: genuinely stuck.
    stuck = derive(downloading, SupervisorStatus.RUNNING, 120.0)
    assert stuck.phase is WorkerPhase.UNRESPONSIVE


def test_degraded_on_consecutive_failures() -> None:
    """The repeated-failure flag surfaces as DEGRADED."""
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")], too_many_consecutive_failed_jobs=True, consecutive_failed_jobs=4
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.DEGRADED


def test_gpu_torch_incompatible_is_degraded_error_and_names_the_reason() -> None:
    """An incompatible-PyTorch worker surfaces as a prominent DEGRADED/ERROR report carrying the reason."""
    reason = "PyTorch does not carry CUDA kernels for NVIDIA GeForce RTX 5070 (compute capability sm_120)."
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            gpu_torch_incompatible=True,
            gpu_torch_incompatible_reason=reason,
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.DEGRADED
    assert report.severity is HealthStatus.ERROR
    assert reason in report.detail
    assert any(check.status is HealthStatus.ERROR and "RTX 5070" in check.detail for check in report.checks)


def test_an_unusable_accelerator_is_degraded_error_and_names_the_reason() -> None:
    """A worker whose device refuses work surfaces as a DEGRADED/ERROR report carrying the reason."""
    reason = "The accelerator (cuda:0) refused work at start (RuntimeError: nvmlInit_v2_). Reboot the host."
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            accelerator_unusable=True,
            accelerator_unusable_reason=reason,
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.DEGRADED
    assert report.severity is HealthStatus.ERROR
    assert reason in report.detail
    assert any(check.status is HealthStatus.ERROR and "nvmlInit_v2_" in check.detail for check in report.checks)


def test_gpu_torch_incompatible_beats_serving() -> None:
    """The hardware/build mismatch dominates even a (transient) inferencing process state."""
    report = derive(
        _snapshot(processes=[_process("INFERENCE_STARTING")], gpu_torch_incompatible=True),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.DEGRADED
    assert report.severity is HealthStatus.ERROR


def test_paused_phase() -> None:
    """Maintenance/paused mode surfaces as PAUSED (warning)."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], maintenance_mode=True), SupervisorStatus.RUNNING, 0.5
    )
    assert report.phase is WorkerPhase.PAUSED
    assert report.severity is HealthStatus.WARN


def test_home_shows_accepted_requests_until_delivery_and_during_stop() -> None:
    """A quiet inference lane can still have results to submit."""
    snap = _snapshot(
        processes=[_process("WAITING_FOR_JOB")],
        jobs_in_hand=2,
        jobs_pending_submit=2,
        last_pop_no_jobs_available=True,
    )
    running = home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap)
    assert running.detail == "Sending results back to AI Horde."
    assert running.help_topic is None
    stopping = home_status(derive(snap, SupervisorStatus.STOPPING, 0), snap)
    assert "2 requests were left" in stopping.detail
    assert "No new requests" in stopping.detail


def test_home_handles_concurrent_roles_and_overlapping_image_counts() -> None:
    """Inference belongs to both worker counters. Every outstanding non-image request is in progress."""
    snap = _snapshot(jobs_in_hand=1, jobs_pending_inference=1, jobs_in_progress=1)
    assert home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap).detail == "Generating images."
    snap.jobs_in_progress = 0
    assert home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap).detail == "Preparing to generate images."
    snap.jobs_pending_inference = 0
    snap.jobs_in_hand = snap.jobs_in_progress = 4
    snap.text_jobs_in_flight = 1
    snap.alchemy_forms_in_flight = snap.alchemy_forms_pending = snap.alchemy_forms_awaiting_submit = 1
    assert snap.image_jobs_running == snap.image_jobs_waiting == 0
    assert "images" not in home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap).detail
    snap.jobs_in_progress = 5
    snap.jobs_pending_inference = 3
    assert snap.image_jobs_running == 1
    assert snap.image_jobs_waiting == 2


def test_home_distinguishes_automatic_cooldown_from_manual_pause() -> None:
    """The resource and fault breakers both set this flag, and a manual pause can overlap either one."""
    snap = _snapshot(maintenance_mode=True, self_throttle_paused=True)
    status = home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap)
    assert "automatically" in status.detail
    assert status.help_topic is HomeHelp.DIAGNOSTICS
    snap.supervisor_paused = True
    report = derive(snap, SupervisorStatus.RUNNING, 0)
    assert report.severity is HealthStatus.WARN
    assert "both" in home_status(report, snap).detail


def test_home_does_not_mistake_cumulative_wait_for_a_current_pause() -> None:
    """A recent check for work outweighs the session total."""
    snap = _snapshot(
        processes=[_process("WAITING_FOR_JOB")], time_spent_no_jobs_available=1000, seconds_since_last_pop=1
    )
    report = derive(snap, SupervisorStatus.RUNNING, 0)
    assert report.phase is WorkerPhase.READY
    assert home_status(report, snap).help_topic is None


def test_local_pause_is_quiet_and_distinct_from_horde_maintenance() -> None:
    """A scheduled or manual pause means the user does not need to investigate."""
    snap = _snapshot(supervisor_paused=True, maintenance_mode=True, jobs_in_hand=1)
    report = derive(snap, SupervisorStatus.RUNNING, 0)
    assert report.severity is HealthStatus.INFO
    status = home_status(report, snap)
    assert "1 request was left" in status.detail
    assert status.help_topic is None
    snap.worker_details_maintenance = True
    held = home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap)
    assert held.help_topic is HomeHelp.CONTROLS
    assert "AI Horde" in held.detail


def test_home_distinguishes_worker_and_horde_connection_problems() -> None:
    """Promise automatic retries only during a reported backoff, and give stale readings priority."""
    snap = _snapshot(user_info_failed=True, last_pop_no_jobs_available=True)
    failed = home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap)
    assert "account check failed" in failed.detail
    snap.in_error_backoff = True
    retry = home_status(derive(snap, SupervisorStatus.RUNNING, 0), snap)
    assert "retry automatically" in retry.detail
    assert retry.help_topic is HomeHelp.DIAGNOSTICS
    stale = home_status(derive(snap, SupervisorStatus.RUNNING, 31), snap)
    assert "No update received" in stale.detail
    assert "retry" not in stale.detail


def test_home_prioritises_an_error_over_an_empty_offer() -> None:
    """A normal quiet period must never mask a failing subsystem."""
    snap = _snapshot(
        processes=[_process("WAITING_FOR_JOB")], lora_pops_blocked_by_disk=True, last_pop_no_jobs_available=True
    )
    snap.seconds_since_last_pop = 700
    report = derive(snap, SupervisorStatus.RUNNING, 0)
    assert report.phase is WorkerPhase.IDLE
    assert report.severity is HealthStatus.ERROR
    status = home_status(report, snap)
    assert "attention" in status.headline
    assert status.help_topic is HomeHelp.DIAGNOSTICS


def test_warming_up_while_loading() -> None:
    """Processes still loading, with no job done, is WARMING_UP."""
    report = derive(
        _snapshot(
            processes=[_process("DOWNLOADING_MODEL", loaded_horde_model_name="Deliberate")], num_jobs_submitted=0
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.WARMING_UP
    assert "downloading" in report.headline.lower()


def test_ready_and_idle() -> None:
    """Waiting processes are READY; long idle time becomes IDLE."""
    ready = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], seconds_since_last_pop=5.0), SupervisorStatus.RUNNING, 0.5
    )
    assert ready.phase is WorkerPhase.READY

    idle = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], time_spent_no_jobs_available=1200.0),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert idle.phase is WorkerPhase.IDLE
    assert "low demand" not in idle.detail
    assert "intake gates" in idle.detail


def test_worker_details_maintenance_is_paused_and_names_the_horde() -> None:
    """A worker the horde has placed in maintenance surfaces as PAUSED, attributed to the horde."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], worker_details_maintenance=True),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.MAINTENANCE
    assert "horde" in report.detail.lower()


def test_pop_maintenance_mode_detail_is_specific_not_local_pause() -> None:
    """A pop-response maintenance error produces a distinct detail, not the generic 'locally paused' text.

    There is a gap between when the pop loop first sees a maintenance-mode error and when the 15 s
    advisory poll confirms it. During that window maintenance_mode is True but worker_details_maintenance
    is still False. The detail must not mislead the operator into thinking this is a local pause.
    """
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            maintenance_mode=True,
            last_pop_maintenance_mode=True,
            worker_details_maintenance=False,
            supervisor_paused=False,
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.MAINTENANCE
    assert "locally paused" not in report.detail
    assert "maintenance" in report.detail.lower()


def test_maintenance_mode_beats_api_backoff_and_labels_connectivity() -> None:
    """Maintenance is not a network disconnect, even when pop backoff is active."""
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            last_pop_maintenance_mode=True,
            in_error_backoff=True,
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )

    assert report.phase is WorkerPhase.MAINTENANCE
    connectivity = next(check for check in report.checks if check.name == "API")
    assert connectivity.status is HealthStatus.INFO
    assert "maintenance" in connectivity.detail.lower()


def test_optimistic_server_maintenance_is_shown_before_poll_confirmation() -> None:
    """After the TUI sends maintenance ON, health shows maintenance before worker-details catches up."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], worker_details_maintenance=False),
        SupervisorStatus.RUNNING,
        0.5,
        optimistic_server_maintenance=True,
    )

    assert report.phase is WorkerPhase.MAINTENANCE
    assert "asked the horde" in report.detail.lower()
    connectivity = next(check for check in report.checks if check.name == "API")
    assert "maintenance" in connectivity.detail.lower()


def _residency_check(report: object) -> object | None:
    """Return the Residency health check from a report, or None if it was not added."""
    return next((check for check in report.checks if check.name == "Residency"), None)  # type: ignore[attr-defined]


def test_residency_is_not_a_health_row() -> None:
    """Whole-card residency is communicated in the hero/process/panel, not as a health checklist row.

    Even with residency active or armed, no "Residency" row is added: it is not a pass/warn/fail health
    dimension, so it stays out of the checklist to avoid duplicating what the residency banner already says.
    """
    active = derive(
        _snapshot(
            processes=[_process("INFERENCE_STARTING")],
            whole_card_residency=WholeCardResidencyStatus(active=True, model="Flux.1-dev"),
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    possible = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            whole_card_residency=WholeCardResidencyStatus(possible=True),
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert _residency_check(active) is None
    assert _residency_check(possible) is None


def test_short_term_no_jobs_is_ready_with_skip_reasons() -> None:
    """A pop that returned no job stays READY but explains why, including the skip-reason breakdown."""
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            last_pop_no_jobs_available=True,
            last_pop_skipped_reasons={"models": 3, "nsfw": 1},
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    assert report.phase is WorkerPhase.READY
    assert "no jobs available" in report.headline.lower()
    assert "3 models" in report.detail
    work = next(check for check in report.checks if check.name == "Work")
    assert "models" in work.detail


def test_summarize_skips_orders_by_count_and_drops_zeros() -> None:
    """The skip summary is count-ordered and omits zero-count reasons."""
    assert summarize_skips({"nsfw": 1, "models": 3, "untouched": 0}) == "3 models · 1 nsfw"
    assert summarize_skips({}) == ""


def test_reduced_size_skips_are_named_with_their_size_only_when_outstanding() -> None:
    """A reduced-size pop's skips render as their own phrase with the size asked; none outstanding renders nothing."""
    assert summarize_reduced_skips(_snapshot()) == ""
    snapshot = _snapshot(last_reduced_pop_skipped_reasons={"max_pixels": 4}, last_reduced_pop_max_power=17)
    assert summarize_reduced_skips(snapshot) == "reduced-size pop (max_power 17): 4 max_pixels"


def test_ready_report_lists_the_regular_and_reduced_lanes_separately() -> None:
    """With both lanes unanswered the report has a Work line for each. With one, only that one."""
    both = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            last_pop_no_jobs_available=True,
            last_pop_skipped_reasons={"models": 3},
            last_reduced_pop_skipped_reasons={"max_pixels": 4},
            last_reduced_pop_max_power=17,
        ),
        SupervisorStatus.RUNNING,
        0.0,
    )
    work = [check.detail for check in both.checks if check.name == "Work"]
    assert len(work) == 2
    assert "3 models" in work[0]
    assert "max_power 17" in work[1]
    assert "max_power 17" in both.detail

    regular_only = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            last_pop_no_jobs_available=True,
            last_pop_skipped_reasons={"models": 3},
        ),
        SupervisorStatus.RUNNING,
        0.0,
    )
    assert len([check for check in regular_only.checks if check.name == "Work"]) == 1


def test_offline_checks_surface_in_stopped_report(tmp_path: Path) -> None:
    """A stopped worker shows pre-flight checks (config + disk) instead of an empty checklist."""
    config_path = tmp_path / "bridgeData.yaml"
    config_path.write_text("dreamer_worker_name: Test\n", encoding="utf-8")
    offline = build_offline_checks(config_path)
    report = derive(None, SupervisorStatus.STOPPED, None, offline_checks=offline)
    assert report.phase is WorkerPhase.STOPPED
    names = {check.name for check in report.checks}
    assert {"Config", "Disk"} <= names
    config_check = next(check for check in report.checks if check.name == "Config")
    assert config_check.status is HealthStatus.OK


def test_offline_config_check_warns_when_missing(tmp_path: Path) -> None:
    """A missing config file is a warning (the setup wizard is the intended remedy), not an error."""
    checks = build_offline_checks(tmp_path / "absent.yaml")
    config_check = next(check for check in checks if check.name == "Config")
    assert config_check.status is HealthStatus.WARN


def test_offline_config_check_errors_on_unparseable_yaml(tmp_path: Path) -> None:
    """A present-but-corrupt config surfaces as an error."""
    config_path = tmp_path / "bridgeData.yaml"
    config_path.write_text("dreamer_worker_name: [unterminated\n", encoding="utf-8")
    checks = build_offline_checks(config_path)
    config_check = next(check for check in checks if check.name == "Config")
    assert config_check.status is HealthStatus.ERROR


def test_offline_disk_check_warns_below_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The offline disk check warns when free space is under the floor."""
    import horde_worker_regen.tui.health as health_module

    monkeypatch.setattr(
        health_module.shutil,
        "disk_usage",
        lambda _path: type("Usage", (), {"total": 0, "used": 0, "free": 1024})(),
    )
    monkeypatch.setenv("AIWORKER_CACHE_HOME", str(tmp_path))
    checks = build_offline_checks(tmp_path / "bridgeData.yaml")
    disk_check = next(check for check in checks if check.name == "Disk")
    assert disk_check.status is HealthStatus.WARN


def test_checks_cover_core_dimensions() -> None:
    """The checklist always reports the core health dimensions."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], active_models=["Deliberate"]), SupervisorStatus.RUNNING, 0.5
    )
    names = {check.name for check in report.checks}
    assert {"API", "Disk", "Job health"} <= names


def test_no_process_recovery_check_without_a_recovery() -> None:
    """A session that has replaced no process gets no 'Processes' row at all."""
    report = derive(_snapshot(processes=[_process("WAITING_FOR_JOB")]), SupervisorStatus.RUNNING, 0.5)
    assert all(check.name != "Processes" for check in report.checks)
    job_health = next(check for check in report.checks if check.name == "Job health")
    assert job_health.status is HealthStatus.OK


def test_process_recovery_does_not_report_as_job_health() -> None:
    """A replaced lane leaves 'Job health' OK and reports under its own name instead."""
    now = time.time()
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            timestamp=now,
            num_process_recoveries=6,
            last_process_recovery_time=now - 30.0,
            last_process_recovery_lane="image utilities",
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    job_health = next(check for check in report.checks if check.name == "Job health")
    assert job_health.status is HealthStatus.OK

    recoveries = next(check for check in report.checks if check.name == "Processes")
    assert recoveries.status is HealthStatus.WARN
    assert "6 process recoveries this session" in recoveries.detail
    assert "image utilities" in recoveries.detail


def test_process_recovery_stops_warning_once_it_is_old() -> None:
    """Past the warn window the recovery count is reported as information, not a live warning."""
    now = time.time()
    report = derive(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            timestamp=now,
            num_process_recoveries=1,
            last_process_recovery_time=now - PROCESS_RECOVERY_WARN_SECONDS - 1.0,
            last_process_recovery_lane="image utilities",
        ),
        SupervisorStatus.RUNNING,
        0.5,
    )
    recoveries = next(check for check in report.checks if check.name == "Processes")
    assert recoveries.status is HealthStatus.INFO
    assert "1 process recovery this session" in recoveries.detail


def test_process_recovery_without_a_recorded_time_is_informational() -> None:
    """A count from a worker too old to report the instant is shown without a false 'happening now'."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], num_process_recoveries=3),
        SupervisorStatus.RUNNING,
        0.5,
    )
    recoveries = next(check for check in report.checks if check.name == "Processes")
    assert recoveries.status is HealthStatus.INFO
    assert recoveries.detail == "3 process recoveries this session"


def _post_processing_checks(snapshot: WorkerStateSnapshot) -> list[HealthCheck]:
    report = derive(snapshot, SupervisorStatus.RUNNING, 0.5)
    return [check for check in report.checks if check.name == "Post-processing"]


def test_withheld_post_processing_offer_warns_with_its_reason() -> None:
    """The config says post-processing is on but the pop carried False, so the row names why."""
    checks = _post_processing_checks(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            post_processing_offered=False,
            post_processing_offer_withheld_reason="post-processing models are not on disk yet",
        ),
    )

    assert len(checks) == 1
    assert checks[0].status is HealthStatus.WARN
    assert checks[0].detail == "Not offered: post-processing models are not on disk yet"


def test_offered_or_unbuilt_post_processing_offer_has_no_row() -> None:
    """An offered capability, or a worker that has not built a pop yet, reports nothing."""
    for offered in (True, None):
        checks = _post_processing_checks(
            _snapshot(processes=[_process("WAITING_FOR_JOB")], post_processing_offered=offered),
        )
        assert checks == []


def test_withheld_offer_with_post_processing_off_in_config_has_no_row() -> None:
    """An operator who turned post-processing off is not warned that it is not offered."""
    checks = _post_processing_checks(
        _snapshot(
            config=WorkerConfigSummary(dreamer_name="Test", worker_version="12.0.0", allow_post_processing=False),
            processes=[_process("WAITING_FOR_JOB")],
            post_processing_offered=False,
            post_processing_offer_withheld_reason="post-processing is off in the config",
        ),
    )

    assert checks == []


def test_breaker_withholding_reports_one_post_processing_row() -> None:
    """The breaker's own row covers its withholding, so the offer row does not repeat it."""
    checks = _post_processing_checks(
        _snapshot(
            processes=[_process("WAITING_FOR_JOB")],
            post_processing_disabled=True,
            post_processing_disabled_reason="Disabled after repeated over-commit faults.",
            post_processing_offered=False,
            post_processing_offer_withheld_reason=(
                "the fault breaker latch: Disabled after repeated over-commit faults."
            ),
        ),
    )

    assert len(checks) == 1
    assert checks[0].detail == "Disabled after repeated over-commit faults."


def test_api_check_folds_reachability_and_registration() -> None:
    """A reachable, registered worker reports one 'API' row naming the registered dreamer name."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], worker_registered=True),
        SupervisorStatus.RUNNING,
        0.5,
    )
    api = next(check for check in report.checks if check.name == "API")
    assert api.status is HealthStatus.OK
    assert "registered as Test" in api.detail


def test_api_check_notes_pending_registration_when_reachable() -> None:
    """A reachable but not-yet-acknowledged worker reports an INFO 'API' row, not a separate row."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], worker_registered=False),
        SupervisorStatus.RUNNING,
        0.5,
    )
    api = next(check for check in report.checks if check.name == "API")
    assert api.status is HealthStatus.INFO
    assert "not yet acknowledged" in api.detail


def test_processes_models_and_gpu_duty_are_not_health_rows() -> None:
    """Process count, model count, and GPU duty moved out of the checklist to titles/Trends."""
    report = derive(
        _snapshot(processes=[_process("WAITING_FOR_JOB")], active_models=["Deliberate"]),
        SupervisorStatus.RUNNING,
        0.5,
    )
    names = {check.name for check in report.checks}
    assert {"Processes", "Models", "GPU", "Registration", "API connectivity"}.isdisjoint(names)


def test_is_gpu_duty_low_flags_idle_gpu_during_a_job() -> None:
    """The Trends low-duty predicate is True only when a job is running against a near-idle GPU."""
    from horde_worker_regen.tui.health import is_gpu_duty_low

    running_idle = _snapshot(processes=[_process("INFERENCE_STARTING")], gpu_utilization_mean_percent=1.0)
    running_busy = _snapshot(processes=[_process("INFERENCE_STARTING")], gpu_utilization_mean_percent=80.0)
    waiting_idle = _snapshot(processes=[_process("WAITING_FOR_JOB")], gpu_utilization_mean_percent=1.0)
    unsampled = _snapshot(processes=[_process("INFERENCE_STARTING")])

    assert is_gpu_duty_low(running_idle) is True
    assert is_gpu_duty_low(running_busy) is False
    assert is_gpu_duty_low(waiting_idle) is False
    assert is_gpu_duty_low(unsampled) is False


def test_gpu_duty_low_is_decided_per_card() -> None:
    """A card is flagged only on its own evidence: its processes mid-job and its own duty near idle."""
    from horde_worker_regen.tui.health import gpu_duty_low_cards

    busy_card_one = _snapshot(
        processes=[_process("WAITING_FOR_JOB", device_index=0), _process("INFERENCE_STARTING", device_index=1)],
        gpu_utilization_mean_percent=45.0,
        gpu_utilization_mean_percent_per_card={0: 89.0, 1: 1.0},
    )
    assert gpu_duty_low_cards(busy_card_one) == [1]

    # Card 0 is idle because it has no work, not because it is starved; only the working card can qualify.
    idle_card_zero = _snapshot(
        processes=[_process("WAITING_FOR_JOB", device_index=0), _process("INFERENCE_STARTING", device_index=1)],
        gpu_utilization_mean_percent=45.0,
        gpu_utilization_mean_percent_per_card={0: 0.0, 1: 90.0},
    )
    assert gpu_duty_low_cards(idle_card_zero) == []

    both_starved = _snapshot(
        processes=[_process("INFERENCE_STARTING", device_index=0), _process("INFERENCE_STARTING", device_index=1)],
        gpu_utilization_mean_percent=1.0,
        gpu_utilization_mean_percent_per_card={0: 1.0, 1: 2.0},
    )
    assert gpu_duty_low_cards(both_starved) == [0, 1]


def test_gpu_duty_low_falls_back_to_the_worker_wide_figure() -> None:
    """Without per-card duty (a single-card worker, or an older snapshot) the scalar decides."""
    from horde_worker_regen.tui.health import gpu_duty_low_cards, is_gpu_duty_low

    running_idle = _snapshot(processes=[_process("INFERENCE_STARTING")], gpu_utilization_mean_percent=1.0)
    assert gpu_duty_low_cards(running_idle) == [0]
    assert is_gpu_duty_low(running_idle) is True


def test_per_card_duty_survives_a_snapshot_round_trip() -> None:
    """The per-card duty fields cross the supervisor channel intact, keyed by device index."""
    snapshot = _snapshot(
        gpu_utilization_mean_percent=45.0,
        gpu_utilization_busy_fraction=0.5,
        gpu_utilization_samples=8,
        gpu_utilization_mean_percent_per_card={0: 89.0, 1: 1.0},
        gpu_utilization_busy_fraction_per_card={0: 0.9, 1: 0.1},
        gpu_utilization_samples_per_card={0: 4, 1: 4},
    )
    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored.gpu_utilization_mean_percent_per_card == {0: 89.0, 1: 1.0}
    assert restored.gpu_utilization_busy_fraction_per_card == {0: 0.9, 1: 0.1}
    assert restored.gpu_utilization_samples_per_card == {0: 4, 1: 4}
    assert restored.gpu_utilization_mean_percent == 45.0


def test_model_fit_rows_name_unserviceable_and_constrained_models() -> None:
    """A model the card cannot fit is an ERROR row; one offered at reduced size is a WARN naming the cap."""
    from horde_worker_regen.process_management.ipc.supervisor_channel import CardSnapshot

    snapshot = _snapshot(
        per_card=[
            CardSnapshot(
                device_index=0,
                kind="cuda",
                unserviceable_models=["Flux.1-Schnell fp8 (Compact)"],
                constrained_models={"AlbedoBase XL (SDXL)": 40},
            ),
        ],
    )

    report = derive(snapshot, snapshot_age=1.0, supervisor_status=SupervisorStatus.RUNNING)
    rows = {check.name: check for check in report.checks if check.name == "Models"}
    statuses = [(check.status, check.detail) for check in report.checks if check.name == "Models"]

    assert rows
    assert any(status is HealthStatus.ERROR and "Flux.1-Schnell" in detail for status, detail in statuses)
    assert any(status is HealthStatus.WARN and "max_power 40" in detail for status, detail in statuses)


def _text_backend_process(state: str = "SERVING") -> ProcessSnapshot:
    """The supervised text backend's row in the given supervisor state."""
    return ProcessSnapshot(
        process_id=9100,
        process_type="TEXT_BACKEND",
        device_index=None,
        last_process_state=state,
        is_alive=True,
        is_busy=False,
        is_external=True,
        display_state="ready",
        loaded_horde_model_name="Llama-3.2-3B",
    )


def test_a_ready_text_backend_is_not_an_inference_lane_serving() -> None:
    """A serving external backend beside an idle slot leaves the worker reading as ready, not serving."""
    snapshot = _snapshot(processes=[_process("WAITING_FOR_JOB"), _text_backend_process()])

    report = derive(snapshot, SupervisorStatus.RUNNING, 0.5)

    assert report.phase is not WorkerPhase.SERVING


def test_a_text_job_in_flight_reads_as_serving_with_no_lane_busy() -> None:
    """A text job runs in the external backend, so the flow's in-flight count is what says the worker is working."""
    snapshot = _snapshot(
        config=_SCRIBE_CONFIG,
        processes=[_text_backend_process()],
        enabled_workloads=[WorkloadKind.TEXT_GENERATION.value],
        text_backend_ready=True,
        text_jobs_in_flight=1,
    )

    report = derive(snapshot, SupervisorStatus.RUNNING, 0.5)

    assert report.phase is WorkerPhase.SERVING


def test_a_text_backend_alone_does_not_end_the_warm_up() -> None:
    """A worker whose only row is its external backend is still warming up, as one with no rows is."""
    snapshot = _snapshot(processes=[_text_backend_process()])

    report = derive(snapshot, SupervisorStatus.RUNNING, 0.5)

    assert report.phase is WorkerPhase.WARMING_UP


def test_a_text_backend_is_not_a_card_with_low_duty() -> None:
    """The near-idle-card check reads inference lanes only; an external row names no card of its own."""
    snapshot = _snapshot(
        processes=[_text_backend_process()],
        gpu_utilization_mean_percent_per_card={0: 0.0},
    )

    assert gpu_duty_low_cards(snapshot) == []


_SCRIBE_CONFIG = WorkerConfigSummary(
    dreamer_name="Test",
    scribe_name="Test-Scribe",
    worker_version="12.0.0",
    scribe=True,
    text_stall_seconds=30.0,
    text_backend_ready_patience_seconds=120.0,
)
"""A scribe worker's config summary carrying the two patiences the text checks derive from."""


def _text_checks(snapshot: WorkerStateSnapshot) -> list[HealthCheck]:
    """Return the text rows of a derived report, which is where both text findings land."""
    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)
    return [check for check in report.checks if check.name in (TEXT_BACKEND_CHECK_NAME, TEXT_GENERATION_CHECK_NAME)]


def _unready_scribe(*, seconds: float) -> WorkerStateSnapshot:
    """A scribe worker whose readiness gate has been open for ``seconds``."""
    return _snapshot(
        config=_SCRIBE_CONFIG,
        timestamp=10_000.0,
        text_backend_ready=False,
        text_backend_not_ready_since=10_000.0 - seconds,
    )


def _generating_scribe(*, silent_for: float) -> WorkerStateSnapshot:
    """A scribe worker with one generation in hand that last produced text ``silent_for`` ago."""
    return _snapshot(
        config=_SCRIBE_CONFIG,
        timestamp=10_000.0,
        text_backend_ready=True,
        text_jobs_in_flight=1,
        snapshot_interval_seconds=1.0,
        work_ledger=[
            WorkLedgerEntry(
                job_id="running",
                stage=WorkLedgerStage.INFERENCE,
                workload=WorkloadKind.TEXT_GENERATION,
                progress_current=12,
                progress_unit=WorkLedgerProgressUnit.CHUNKS,
                progress_age_seconds=silent_for,
            ),
        ],
    )


def test_a_backend_within_its_readiness_patience_raises_nothing() -> None:
    """A cold start legitimately runs to minutes, so the wait itself is not a finding."""
    assert _text_checks(_unready_scribe(seconds=90.0)) == []


def test_a_refused_credential_is_an_error_at_once_with_the_password_as_the_remedy() -> None:
    """The backend is up and waiting changes nothing, so the finding does not wait out the patience window."""
    snapshot = _unready_scribe(seconds=5.0).model_copy(update={"text_backend_credentials_refused": True})

    checks = _text_checks(snapshot)

    assert [(check.name, check.status) for check in checks] == [(TEXT_BACKEND_CHECK_NAME, HealthStatus.ERROR)]
    assert "refused the worker's credentials" in checks[0].detail
    assert "text_backend_password" in checks[0].detail


def test_a_backend_past_its_readiness_patience_warns_and_says_why_no_jobs_are_popped() -> None:
    """Past the gate's own patience the wait stops being a cold start and is worth an operator's eye."""
    checks = _text_checks(_unready_scribe(seconds=150.0))

    assert [check.name for check in checks] == [TEXT_BACKEND_CHECK_NAME]
    assert checks[0].status is HealthStatus.WARN
    assert "no text jobs are being popped" in checks[0].detail


def test_a_backend_past_twice_its_readiness_patience_is_a_fault() -> None:
    """At that point the backend is not starting at all, which is a different situation from slow."""
    checks = _text_checks(_unready_scribe(seconds=260.0))

    assert checks[0].status is HealthStatus.ERROR


def test_a_generation_within_its_stall_bound_raises_nothing() -> None:
    """The bound is the worker's own patience; below it the generation is merely slow."""
    assert _text_checks(_generating_scribe(silent_for=20.0)) == []


def test_a_generation_that_has_produced_nothing_past_its_bound_warns() -> None:
    """Silence is the one signal a deadline cannot give, and the worker faults the job on it."""
    checks = _text_checks(_generating_scribe(silent_for=45.0))

    assert [check.name for check in checks] == [TEXT_GENERATION_CHECK_NAME]
    assert checks[0].status is HealthStatus.WARN
    assert "produced nothing" in checks[0].detail


def test_a_generation_at_the_stall_bound_is_given_the_snapshot_interval() -> None:
    """The worker abandons the job at its own bound, so the dashboard must not warn about it first."""
    assert _text_checks(_generating_scribe(silent_for=30.5)) == []


def test_a_worker_without_the_scribe_role_never_sees_a_text_check() -> None:
    """A row about a backend nobody configured is noise on nearly every dashboard."""
    dreamer = _snapshot(
        timestamp=10_000.0,
        text_backend_ready=False,
        text_backend_not_ready_since=1.0,
        text_jobs_in_flight=1,
        work_ledger=[
            WorkLedgerEntry(
                job_id="running",
                stage=WorkLedgerStage.INFERENCE,
                workload=WorkloadKind.TEXT_GENERATION,
                progress_age_seconds=900.0,
            ),
        ],
    )

    assert _text_checks(dreamer) == []


_MANAGED_SCRIBE_CONFIG = _SCRIBE_CONFIG.model_copy(update={"text_backend_managed": True})
"""A scribe worker that launches its own backend, which has a different clock and a different remedy."""


def _managed_scribe(*, launching_for: float | None, gate_open_for: float) -> WorkerStateSnapshot:
    """A worker launching its own backend, with a launch attempt begun ``launching_for`` ago.

    ``launching_for`` of None is a worker still obtaining the program, which has no launch to time, and
    ``gate_open_for`` is the flow's own clock, deliberately set much larger so a row proves which of the two
    the check reads. The idle inference lane is what a scribe-only worker's own children look like once they
    are up, so the image warming-up phase does not stand in front of the text one.
    """
    processes: list[ProcessSnapshot] = [_process("WAITING_FOR_JOB")]
    if launching_for is not None:
        processes.append(
            ProcessSnapshot(
                process_id=9100,
                process_type="TEXT_BACKEND",
                device_index=None,
                last_process_state="LAUNCHING",
                is_alive=True,
                is_busy=False,
                is_external=True,
                display_state="launching",
                text_backend=TextBackendDetail(
                    kind="koboldcpp",
                    port=5011,
                    launching_since=10_000.0 - launching_for,
                ),
            ),
        )
    return _snapshot(
        config=_MANAGED_SCRIBE_CONFIG,
        timestamp=10_000.0,
        processes=processes,
        text_backend_ready=False,
        text_backend_not_ready_since=10_000.0 - gate_open_for,
    )


def test_a_managed_backend_still_being_obtained_is_warming_up_and_raises_nothing() -> None:
    """Downloading the program on a first run is work in progress, not a backend that will not start."""
    snapshot = _managed_scribe(launching_for=None, gate_open_for=400.0)

    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.WARMING_UP
    assert "obtaining the text backend" in report.headline
    assert _text_checks(snapshot) == []


def test_a_managed_backends_patience_is_measured_from_its_launch_not_the_flows_first_look() -> None:
    """The flow's clock starts with the worker, so a long provision would read as a late backend."""
    snapshot = _managed_scribe(launching_for=30.0, gate_open_for=400.0)

    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.WARMING_UP
    assert "starting the text backend" in report.headline
    assert _text_checks(snapshot) == []


def test_a_managed_backend_past_its_patience_is_a_warn_headline_and_a_warn_row() -> None:
    """A worker serving nothing while its own backend will not answer is not a ready worker."""
    snapshot = _managed_scribe(launching_for=150.0, gate_open_for=400.0)

    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.DEGRADED
    assert report.severity is HealthStatus.WARN
    assert "Text backend not ready" in report.headline
    assert _text_checks(snapshot)[0].status is HealthStatus.WARN


def test_a_managed_backend_past_twice_its_patience_names_the_worker_owned_remedy() -> None:
    """The worker started it, so there is nothing for the operator to start: its output is the evidence."""
    snapshot = _managed_scribe(launching_for=260.0, gate_open_for=400.0)

    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)

    assert report.severity is HealthStatus.ERROR
    assert "logs/text_backend.log" in report.detail
    row = _text_checks(snapshot)[0]
    assert row.status is HealthStatus.ERROR
    assert "logs/text_backend.log" in row.detail


def test_an_attached_backend_past_its_patience_points_at_kai_url() -> None:
    """A backend the operator runs is theirs to check, at the address they configured."""
    row = _text_checks(_unready_scribe(seconds=260.0))[0]

    assert "`kai_url` is its address" in row.detail


def test_a_failed_check_is_never_reported_under_an_ok_headline() -> None:
    """A headline at OK over a failed row tells an operator the opposite of what the row says."""
    snapshot = _snapshot(processes=[_process("WAITING_FOR_JOB")], lora_pops_blocked_by_disk=True)

    report = derive(snapshot, SupervisorStatus.RUNNING, 0.5)

    assert report.phase is WorkerPhase.READY
    assert report.severity is HealthStatus.ERROR


def test_a_program_that_could_not_be_obtained_is_an_error_not_a_warm_up() -> None:
    """Nothing is retried after that failure, so a headline still reading "obtaining" would never resolve."""
    snapshot = _managed_scribe(launching_for=None, gate_open_for=400.0)
    row = ProcessSnapshot(
        process_id=9100,
        process_type="TEXT_BACKEND",
        device_index=None,
        last_process_state="STOPPED",
        is_alive=False,
        is_busy=False,
        is_external=True,
        display_state="not obtained",
        text_backend=TextBackendDetail(kind="koboldcpp", provision_error="the release download failed"),
    )
    snapshot.processes = [_process("WAITING_FOR_JOB"), row]

    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.DEGRADED
    assert report.severity is HealthStatus.ERROR
    assert report.headline == "Text backend could not be obtained"
    assert "the release download failed" in report.detail
    checks = _text_checks(snapshot)
    assert [check.name for check in checks] == [TEXT_BACKEND_CHECK_NAME]
    assert checks[0].status is HealthStatus.ERROR


# --- Held image intake ---------------------------------------------------------------------------------------

_HELD_FOR = 3600.0
"""The noa3 hold: an hour past engagement, well past both pop-liveness bounds."""

_SENTINEL_LINE = (
    "Pop liveness: no pop attempt has reached the horde for 3600s; pops are held at gate 'no_safety_process' "
    "(held 3600s). The worker is serving nothing while that gate stands, so check whatever it waits on (the "
    "inference pool, the local queue, or the downstream stages)."
)
"""The line the worker's sentinel logs and publishes for the noa3 hold."""


def _held_gate_snapshot(
    *,
    workloads: tuple[WorkloadKind, ...] = (WorkloadKind.IMAGE_GENERATION, WorkloadKind.TEXT_GENERATION),
    verdict: PopLivenessSnapshot | None = None,
    text_jobs_in_flight: int = 0,
) -> WorkerStateSnapshot:
    """An image worker whose lanes are ready and idle while its popper has been held for an hour.

    The pop-liveness verdict defaults to the sentinel's error for that hold; pass ``verdict`` to publish another.
    """
    now = time.time()
    published = (
        verdict
        if verdict is not None
        else PopLivenessSnapshot(level="error", silent_seconds=_HELD_FOR, detail=_SENTINEL_LINE)
    )
    return _snapshot(
        timestamp=now,
        enabled_workloads=sorted(workload.value for workload in workloads),
        processes=[_process("WAITING_FOR_JOB", process_id=4), _process("WAITING_FOR_JOB", process_id=5)],
        pop_gate="no_safety_process",
        pop_gate_since=now - _HELD_FOR,
        pop_liveness=published,
        jobs_pending_safety_check=9,
        text_jobs_in_flight=text_jobs_in_flight,
        text_backend_ready=True,
        config=WorkerConfigSummary(dreamer_name="Test", worker_version="12.0.0", scribe=True),
    )


def _pop_intake(report: object) -> HealthCheck | None:
    return next((check for check in report.checks if check.name == POP_INTAKE_CHECK_NAME), None)  # type: ignore[attr-defined]


def test_a_held_image_intake_leads_while_a_text_job_is_in_flight() -> None:
    """A text job in flight no longer reads as serving the horde while no image job has been taken for an hour."""
    report = derive(_held_gate_snapshot(text_jobs_in_flight=1), SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.DEGRADED
    assert report.severity is HealthStatus.ERROR
    assert report.headline.startswith("Image intake held for 1h")
    assert report.detail == f"{_SENTINEL_LINE} Text generation continues."
    assert report.animated is True
    check = _pop_intake(report)
    assert check is not None and check.status is HealthStatus.ERROR
    assert check.detail == _SENTINEL_LINE


def test_a_held_image_intake_leads_between_text_jobs() -> None:
    """Between text jobs the worker read READY; the held intake is the headline and nothing is said to continue."""
    report = derive(_held_gate_snapshot(text_jobs_in_flight=0), SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.DEGRADED
    assert report.headline.startswith("Image intake held for 1h")
    assert report.detail == _SENTINEL_LINE
    assert report.animated is False


def test_a_held_image_intake_on_an_image_only_worker() -> None:
    """An image-only worker gets the same headline and check; there is no other flow to mention."""
    report = derive(
        _held_gate_snapshot(workloads=(WorkloadKind.IMAGE_GENERATION,)),
        SupervisorStatus.RUNNING,
        1.0,
    )

    assert report.phase is WorkerPhase.DEGRADED
    assert _pop_intake(report) is not None


def test_a_worker_with_no_image_role_has_no_verdict_and_its_text_flow_leads() -> None:
    """The worker publishes no concern for an image intake it does not serve, so the text flow's state leads."""
    report = derive(
        _held_gate_snapshot(
            workloads=(WorkloadKind.TEXT_GENERATION,),
            verdict=PopLivenessSnapshot(),
            text_jobs_in_flight=1,
        ),
        SupervisorStatus.RUNNING,
        1.0,
    )

    assert report.phase is WorkerPhase.SERVING
    assert _pop_intake(report) is None


def test_the_check_follows_the_published_level() -> None:
    """WARN and ERROR follow the worker's verdict, and a long-held gate with no verdict says nothing."""
    warned = derive(
        _held_gate_snapshot(verdict=PopLivenessSnapshot(level="warn", silent_seconds=90.0, detail=_SENTINEL_LINE)),
        SupervisorStatus.RUNNING,
        1.0,
    )
    check = _pop_intake(warned)
    assert check is not None and check.status is HealthStatus.WARN
    assert warned.severity is HealthStatus.WARN
    assert warned.headline == "Image intake held for 1m 30s"

    errored = derive(_held_gate_snapshot(), SupervisorStatus.RUNNING, 1.0)
    assert errored.severity is HealthStatus.ERROR

    quiet = derive(_held_gate_snapshot(verdict=PopLivenessSnapshot()), SupervisorStatus.RUNNING, 1.0)
    assert _pop_intake(quiet) is None
    assert quiet.phase is not WorkerPhase.DEGRADED


def test_a_worker_still_warming_up_does_not_report_its_start_as_a_held_intake() -> None:
    """Gates held while the processes come up belong to the start, which the warm-up headline covers."""
    snapshot = _held_gate_snapshot().model_copy(update={"processes": [_process("PRELOADING_MODEL")]})
    report = derive(snapshot, SupervisorStatus.RUNNING, 1.0)

    assert report.phase is WorkerPhase.WARMING_UP
    assert _pop_intake(report) is None
