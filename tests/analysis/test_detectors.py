"""Unit tests for the diagnosis detectors over synthetic sessions.

The marquee case is the one from the real incident: an inference pool that crashes on start and a worker
that spins through a recovery storm without ever giving up. The detectors must lift the child's
exception across the process boundary and distinguish "never gave up" (the bug) from "gave up cleanly"
(the healthy bail-out), even though both arise from the same crash cause.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from horde_worker_regen.analysis.bundle import LogBundle
from horde_worker_regen.analysis.correlate import build_session_context
from horde_worker_regen.analysis.detectors import (
    _OFFER_REASON_FRAGMENTS,
    Finding,
    FindingKind,
    Severity,
    _records_in_window,
    run_detectors,
)
from horde_worker_regen.analysis.log_ingest import LogRecord
from horde_worker_regen.analysis.sessions import segment_sessions
from horde_worker_regen.process_management.jobs import job_popper
from horde_worker_regen.process_management.workers.safety_process import SafetyEvaluationStage


def _diagnose(tmp_path: Path, bridge_log: str, child_logs: dict[str, str] | None = None) -> dict[str, Finding]:
    """Write a synthetic bundle and return the findings for its single session, keyed by id."""
    (tmp_path / "bridge.log").write_text(bridge_log, encoding="utf-8")
    for name, text in (child_logs or {}).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    bundle = LogBundle.from_path(tmp_path)
    session = segment_sessions(bundle.orchestrator_records())[0]
    findings = run_detectors(build_session_context(session, bundle))
    return {finding.id: finding for finding in findings}


_STARTUP = "Setting up logger for main process"


def _session_log(*lines: str) -> str:
    """A single-session bridge log: the startup boundary followed by the given lines."""
    return "\n".join(
        [f"2026-06-24 17:59:00.000 | DEBUG    | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
    )


def _driver_assert_fault(ts: str, *, slot: int = 6, model: str = "AMPonyXL") -> str:
    """message_dispatcher._handle_faulted_inference_result: a job faulted by torch's NVML driver assert."""
    return (
        f"2026-06-24 {ts} | WARNING  | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_faulted_inference_result:892 - "
        f"Job 0f231c1b-e704-41f1-a668-edc362571c79 faulted on process {slot} (PipelineExecutionError: Pipeline "
        f"failed to run - declared output node(s) ['output_image'] produced no results. Model: {model}. Error: "
        "negative_prompt (CLIPTextEncode): RuntimeError: NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() "
        'INTERNAL ASSERT FAILED at "/__w/pytorch/pytorch/c10/cuda/PeerToPeerAccess.cpp":83, please report a bug '
        "to PyTorch."
    )


def _accelerator_unusable(ts: str, *, slot: int = 3) -> str:
    """message_dispatcher._handle_process_state_change: a child's start check found the device refuses work."""
    return (
        f"2026-06-24 {ts} | CRITICAL | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_process_state_change:1547 - "
        f"Process {slot} reports the accelerator is unusable. The worker will stop popping jobs. The accelerator "
        "(cuda:0) refused work at start (RuntimeError: NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL "
        "ASSERT FAILED). This is a host driver fault. Reboot the host or reload its GPU driver modules, then "
        "restart the worker. The worker will not pop jobs until then."
    )


def _nvml_mismatch(ts: str) -> str:
    """hordelib.utils.nvml._nvml_module: the NVIDIA libraries do not match the loaded kernel module."""
    return (
        f"2026-06-24 {ts} | DEBUG    | hordelib.utils.nvml:_nvml_module:71 - NVML unavailable "
        "(NVMLError_LibRmVersionMismatch: RM has detected an NVML/RM version mismatch.); NVIDIA telemetry disabled"
    )


def _device_reading_missing(ts: str, *, model: str = "Flux.1-Schnell fp8 (Compact)", card: int = 0) -> str:
    """vram_arbiter._note_device_free_missing: a load deferred on a card the parent has no reading for."""
    return (
        f"2026-06-24 {ts} | WARNING  | horde_worker_regen.process_management.resources.vram_arbiter:_note_device_free_missing:1646 - "
        f"VRAM admission for {model} deferred: no device-free reading for card {card} this cycle. Admission "
        "neither denies nor fabricates a free figure on a missing measurement; it waits for the next NVML reading."
    )


def _device_reading_missing_run(count: int) -> list[str]:
    """``count`` deferrals on a missing reading, one per second from 18:00:00."""
    return [_device_reading_missing(f"18:{index // 60:02d}:{index % 60:02d}.000") for index in range(count)]


def _recovery(ts: str, pid: int, *, reason: str, last_state: str = "PROCESS_STARTING") -> str:
    return (
        f"2026-06-24 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:_log_recovery_diagnostics:367 - "
        f"Recovery diagnostics for process {pid} (os_pid={1000 + pid}, launch={pid}): reason='{reason}'; "
        f"last_state={last_state}; exitcode=1; last_heartbeat_type=OTHER; since_last_heartbeat=8.0s; "
        f"since_last_message=8.0s; last_job=None; recent_actions=[]"
    )


_TRACEBACK = """\
2026-06-24 18:29:26.000 | CRITICAL | inference_1:startup - worker child crashed before its log was ready:
Traceback (most recent call last):
  File "model_management.py", line 211, in get_torch_device
    return torch.device(torch.cuda.current_device())
AssertionError: Torch not compiled with CUDA enabled
"""


class TestCrashOnStart:
    """Lifting the child exception across the process boundary for a crash-on-start loop."""

    def test_reports_child_exception(self, tmp_path: Path) -> None:
        """The crash-on-start finding names the child's exception, joined from the startup log."""
        bridge = "\n".join(
            [
                f"2026-06-24 18:29:20.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _recovery("18:29:31.000", 1, reason="inference process replaced (crashed or hung)"),
                _recovery("18:29:40.000", 1, reason="inference process replaced (crashed or hung)"),
            ],
        )
        findings = _diagnose(tmp_path, bridge, {"bridge_inference_1_startup.log": _TRACEBACK})
        assert "crash_on_start_loop" in findings
        assert "Torch not compiled with CUDA enabled" in findings["crash_on_start_loop"].headline
        assert findings["crash_on_start_loop"].severity is Severity.CRITICAL


class TestPagefileExhaustion:
    """Windows error 1455 in a child log, which the parent only ever reports as a process stuck starting."""

    _STUCK_STARTING = "seems to be stuck starting"

    @staticmethod
    def _startup_crash(ts: str) -> str:
        return (
            f"2026-06-24 {ts} | CRITICAL | safety_0:startup - worker child (os_pid=105816, launch=27) crashed "
            "before its log was ready:\nTraceback (most recent call last):\n"
            "OSError: Die Auslagerungsdatei ist zu klein, um diesen Vorgang durchzuführen. (os error 1455)\n"
        )

    @staticmethod
    def _loop_log_catch(ts: str) -> str:
        return (
            f"2026-06-24 {ts} | ERROR    | horde_worker_regen.process_management.worker_entry_points:"
            "start_post_process_process:730 - An error has been caught in function 'start_post_process_process', "
            "process 'SpawnProcess-64' (114080), thread 'MainThread' (91652):\nTraceback (most recent call last):\n"
            "OSError: [WinError 1455] Die Auslagerungsdatei ist zu klein, um diesen Vorgang durchzuführen. Error "
            'loading "torch\\lib\\cufft64_12.dll" or one of its dependencies.\n'
        )

    def _bridge(self) -> str:
        return "\n".join(
            [
                f"2026-06-24 18:29:20.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _recovery("18:40:00.000", 0, reason=self._STUCK_STARTING),
            ],
        )

    def test_names_the_paging_file_from_a_startup_crash(self, tmp_path: Path) -> None:
        """The startup backstop's traceback is enough; the parent side only says the child was stuck."""
        findings = _diagnose(
            tmp_path,
            self._bridge(),
            {"bridge_safety_0_startup.log": self._startup_crash("18:35:00.000")},
        )
        assert "pagefile_exhaustion" in findings
        finding = findings["pagefile_exhaustion"]
        assert finding.severity is Severity.CRITICAL
        assert "once" in finding.headline
        assert "`max_threads`" in finding.action

    def test_counts_one_crash_logged_in_both_the_loop_and_startup_logs_once(self, tmp_path: Path) -> None:
        """A child whose sink is open writes the crash to its loop log and its backstop in the same second."""
        startup = self._startup_crash("18:35:00.814").replace("safety_0", "post_process_1")
        findings = _diagnose(
            tmp_path,
            self._bridge(),
            {
                "bridge_1.log": self._loop_log_catch("18:35:00.810"),
                "bridge_post_process_1_startup.log": startup,
                "bridge_safety_0_startup.log": self._startup_crash("18:36:00.000"),
            },
        )
        assert "2 times" in findings["pagefile_exhaustion"].headline

    def test_stays_quiet_without_error_1455(self, tmp_path: Path) -> None:
        """A startup crash for another reason is the crash-on-start finding's business, not this one."""
        findings = _diagnose(tmp_path, self._bridge(), {"bridge_safety_0_startup.log": _TRACEBACK})
        assert "pagefile_exhaustion" not in findings


class TestAcceleratorDriverFault:
    """A device that raises on tensors is reported as a driver fault, by whichever line the worker logged."""

    def test_jobs_failing_on_the_torch_assert_are_counted_once_each(self, tmp_path: Path) -> None:
        """The parent logs a fault's reason twice, and the headline counts the job, not the lines."""
        received = _driver_assert_fault("18:00:10.000").replace(
            "Job 0f231c1b-e704-41f1-a668-edc362571c79 faulted on process 6 (",
            "Received HordeInferenceResultMessage from process 6: (",
        )
        bridge = _session_log(
            received,
            _driver_assert_fault("18:00:10.100"),
            _driver_assert_fault("18:00:14.000"),
        )

        finding = _diagnose(tmp_path, bridge)["accelerator_driver_fault"]

        assert finding.severity is Severity.CRITICAL
        assert "2 times" in finding.headline
        assert "Restart the computer" in finding.action

    def test_a_start_check_report_says_the_worker_stopped_taking_jobs(self, tmp_path: Path) -> None:
        """A current worker reports the device unusable before any job runs, and the headline says so."""
        finding = _diagnose(tmp_path, _session_log(_accelerator_unusable("18:00:05.000")))["accelerator_driver_fault"]

        assert finding.severity is Severity.CRITICAL
        assert "stopped taking jobs" in finding.headline

    def test_a_library_mismatch_alone_is_a_warning(self, tmp_path: Path) -> None:
        """The mismatch is logged at every start, before a job has failed, so alone it asks for a look."""
        finding = _diagnose(tmp_path, _session_log(_nvml_mismatch("18:00:01.000")))["accelerator_driver_fault"]

        assert finding.severity is Severity.WARNING
        assert "do not match" in finding.headline

    def test_stays_quiet_on_another_fault(self, tmp_path: Path) -> None:
        """A job that faulted for another reason is not a driver fault."""
        other = _driver_assert_fault("18:00:10.000").replace(
            "NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED",
            "CUDA out of memory",
        )

        assert "accelerator_driver_fault" not in _diagnose(tmp_path, _session_log(other))


class TestDeviceReadingMissing:
    """Loads deferred all session for want of a memory reading are reported. A cold start's few are not."""

    def test_a_session_of_deferrals_is_reported_with_its_card(self, tmp_path: Path) -> None:
        """Past the cold-start count the finding names how often and on which card."""
        finding = _diagnose(tmp_path, _session_log(*_device_reading_missing_run(75)))["device_reading_missing"]

        assert finding.severity is Severity.CRITICAL
        assert "75 times" in finding.headline
        assert "card 0" in finding.headline
        assert "Update the worker" in finding.action

    def test_a_cold_start_is_not_reported(self, tmp_path: Path) -> None:
        """A handful of deferrals while the first reading arrives is ordinary."""
        findings = _diagnose(tmp_path, _session_log(*_device_reading_missing_run(12)))

        assert "device_reading_missing" not in findings


class TestDoomedPoolNoGiveup:
    """The recovery storm that never gave up vs. the worker that correctly abandoned ship."""

    def _stormy_bridge(self, *, gave_up: bool) -> str:
        lines = [
            f"2026-06-24 18:29:20.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
            "2026-06-24 18:29:21.000 | INFO | horde_worker_regen.reporting.status_reporter:_print_worker_info:442 -   dreamer_name: w | (v12.28.0) | num_models: 113 | max_power: 32 (1024x1024) | max_threads: 1 | queue_size: 3 | safety_on_gpu: True",
            "2026-06-24 18:29:47.000 | CRITICAL | horde_worker_regen.process_management.lifecycle.process_lifecycle:_quarantine_inference_slot:1182 - Inference slot 1 quarantined (crash on start: 3 consecutive failures before reaching readiness); not respawning it.",
            "2026-06-24 18:30:30.000 | ERROR | horde_worker_regen.process_management.process_manager:_perform_soft_reset:2070 - Save-our-ship soft reset #1: rebuilding process pools and limping by (effective max_threads -> 1).",
            "2026-06-24 18:31:00.000 | INFO | horde_worker_regen.process_management.process_manager:_run_recovery_supervisor:2062 - Save-our-ship: pools recovered; restored configured concurrency (limp-by cleared).",
            "2026-06-24 18:31:08.000 | INFO | horde_worker_regen.reporting.status_reporter:_print_job_info:295 -   Session job info: ... | process_recoveries: 24 | 0.00 seconds without jobs",
        ]
        if gave_up:
            lines.append(
                "2026-06-24 18:31:20.000 | CRITICAL | horde_worker_regen.process_management.process_manager:_give_up_on_wedged_jobs:2123 - Save-our-ship: the worker cannot restore a working process pool; abandoning ship",
            )
        else:
            lines.append(
                "2026-06-24 18:31:23.000 | WARNING | horde_worker_regen.process_management.process_manager:_apply_supervisor_command:2619 - Supervisor requested shutdown.",
            )
        return "\n".join(lines)

    def test_fires_when_storm_without_giveup(self, tmp_path: Path) -> None:
        """A quarantined pool that flapped and stormed without abandoning ship trips the bug detector."""
        findings = _diagnose(tmp_path, self._stormy_bridge(gave_up=False))
        assert "doomed_pool_no_giveup" in findings
        assert "gave_up_clean" not in findings

    def test_silent_when_worker_gave_up(self, tmp_path: Path) -> None:
        """The same storm that ended in abandon-ship is the healthy path, not the bug."""
        findings = _diagnose(tmp_path, self._stormy_bridge(gave_up=True))
        assert "doomed_pool_no_giveup" not in findings
        assert "gave_up_clean" in findings


def _maintenance_pop(ts: str, *, reason: str = "dropping too many jobs") -> str:
    """The orchestrator line the job popper logs when the horde rejects a pop with maintenance mode."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.jobs.job_popper:_handle_pop_error_response:475 - "
        f"Failed to pop job (Maintenance Mode): message='Maintenance mode activated because worker is {reason}.' "
        "object_data=None rc='WorkerMaintenance'"
    )


def _starvation_diagnostic(
    ts: str, *, starved_seconds: int, free_vram_mb: int, model: str = "AlbedoBase XL (SDXL)"
) -> str:
    """The VRAM arbiter's head-of-queue starvation diagnostic, verbatim from a live worker log."""
    available = free_vram_mb - 819
    return (
        f"2026-06-25 {ts} | WARNING  | "
        "horde_worker_regen.process_management.resources.vram_arbiter:_note_starvation_diagnostic:843 - "
        f"Head-of-queue {model} deferred {starved_seconds}s >= 60s with no verified progress; it stays queued "
        "for the structural-wedge recovery supervisor to reroute. Measured: candidate 14573 MB vs available "
        f"(device-free {free_vram_mb} - reservations 0 - noise 819) = {available} MB: does NOT fit."
    )


def _stuck_step_reap(ts: str, *, slot: int = 3, repeats: int = 3060) -> str:
    """The stuck-step watchdog's reap line for a slot looping on one sampling step."""
    return (
        f"2026-06-26 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:replace_hung_processes:1830 - "
        f"Inference slot {slot} is stuck on a non-advancing sampling step (reported step 24/25 without "
        f"advancing {repeats} times); the ComfyUI generation will not return a result, replacing it "
        f"(stuck-step watchdog)."
    )


class TestStuckInferenceStep:
    """The detector for a slot wedged repeating one sampling step (the non-silent hang)."""

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-06-26 09:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_fires_and_points_at_the_lora_shape_cause(self, tmp_path: Path) -> None:
        """The finding surfaces as a WARNING and steers the operator toward the upstream model/LoRA fault."""
        findings = _diagnose(tmp_path, self._bridge(_stuck_step_reap("09:48:02.000")))
        assert "stuck_inference_step" in findings
        finding = findings["stuck_inference_step"]
        assert finding.severity is Severity.WARNING
        assert "lora" in finding.action.lower()

    def test_silent_without_a_reap(self, tmp_path: Path) -> None:
        """No reap line means no finding (the detector keys on the watchdog's own emit)."""
        findings = _diagnose(tmp_path, self._bridge())
        assert "stuck_inference_step" not in findings


def _soft_reset(ts: str, *, level: int = 1) -> str:
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.process_manager:_perform_soft_reset:2070 - "
        f"Save-our-ship soft reset #{level}: rebuilding process pools and limping by (effective max_threads -> 1)."
    )


def _queue_deadlock(ts: str) -> str:
    """message_dispatcher.detect_deadlock: the worker declaring that the queue stopped with nothing running."""
    return (
        f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.ipc.message_dispatcher:detect_deadlock:2788 - "
        "Deadlock detected. pending=5 in_progress=0 pending_safety=0 pending_submit=0 "
        "slots=[#2:-[WAITING_FOR_JOB], #3:-[WAITING_FOR_JOB]] device_free_vram=5294MB"
    )


def _give_up(ts: str, *, jobs: int) -> str:
    return (
        f"2026-06-25 {ts} | CRITICAL | horde_worker_regen.process_management.process_manager:_give_up_on_wedged_jobs:2111 - "
        f"Save-our-ship: gave up on {jobs} unservable job(s) and reported them faulted so the horde reissues them."
    )


def _server_slow_abort(ts: str, *, job_id: str = "0a69c504-fd18-4474-8f99-3b9587a0fed9") -> str:
    """The verbatim server message the submitter logs when the horde aborts a too-slow generation."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.jobs.job_submitter:submit_single_generation:291 - "
        f"Processing Generation with ID {job_id} took too long to process and has been aborted! Please check "
        "your worker speed and do not onboard worker which generate slower than 1 it/s!"
    )


def _slowdown_grade(ts: str, *, pid: int = 4, ratio: float = 4.1, free_vram_mb: int = 5395) -> str:
    """The inference grader warning that a job is running N-times its expected sampling time."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.lifecycle.process_lifecycle:_grade_running_inference:1564 - "
        f"Inference on process {pid} is {ratio:.1f}x its expected sampling time (37s vs ~9s); watching for a "
        f"hang. slots=[#1:stable_diffusion[WAITING_FOR_JOB]] device_free_vram={free_vram_mb}MB"
    )


def _submit_latency(ts: str, *, popped_ago: float, gen: float, job_id: str = "abcd1234") -> str:
    """A successful-submit line reporting pop->submit latency and generation time."""
    return (
        f"2026-06-25 {ts} | SUCCESS  | horde_worker_regen.process_management.jobs.job_submitter:submit_single_generation:343 - "
        f"Submitted generation {job_id} (model: stable_diffusion) for 5.76 kudos. Job popped {popped_ago} seconds "
        f"ago and took {gen} to generate. (0.8 kudos/second for the whole batch. 0.4 or greater is ideal)"
    )


def _dispatch_line(ts: str, *, job_id: str, process: int = 3) -> str:
    """inference_scheduler.start_inference: the line that marks the end of a job's queue wait."""
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.scheduling.inference_scheduler:start_inference:10400 - "
        f"Starting inference for job {job_id} on process {process}"
    )


def _inference_finished_line(ts: str, *, job_id: str, seconds: float, process: int = 3) -> str:
    """message_dispatcher._handle_inference_result: the line that marks the end of generation."""
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_inference_result:1668 - "
        f"Inference finished for job {job_id} (stable_diffusion) on process {process}. It took {seconds} "
        f"seconds, finishing at 3.42 iterations per second and reported 0 faults."
    )


def _safety_duration(ts: str, *, seconds: float) -> str:
    """A safety-result line reporting how long the safety check took."""
    return (
        f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_safety_result:801 - "
        f"Job abcd1234-0000-0000-0000-000000000000 had 0 images censored and took {seconds} seconds to check safety"
    )


def _consecutive_pause(ts: str) -> str:
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.jobs.job_popper:_handle_consecutive_failures:371 - "
        "Too many consecutive failed jobs, pausing job pops. Please look into what happened and let the "
        "devs know. Waiting 180 seconds..."
    )


class TestForcedMaintenance:
    """The horde stepping in and forcing the worker into maintenance for dropping too many jobs.

    This is the incident headline: the symptom the operator actually sees. It is downstream of the
    worker faulting jobs locally, so the finding must name the drops as the cause, not the maintenance
    flag as the problem to clear.
    """

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [
                f"2026-06-25 13:59:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                *lines,
            ]
        )

    def test_forced_for_dropped_jobs_is_critical(self, tmp_path: Path) -> None:
        """A maintenance pop citing dropped jobs, alongside local give-up faults, is a critical finding."""
        bridge = self._bridge(
            _give_up("15:19:08.000", jobs=4),
            _maintenance_pop("15:19:10.000"),
            _give_up("16:09:31.000", jobs=4),
            _maintenance_pop("16:20:22.000"),
        )
        findings = _diagnose(tmp_path, bridge)
        assert "forced_maintenance" in findings
        assert findings["forced_maintenance"].severity is Severity.CRITICAL
        # The verdict accounts for the jobs the worker dropped (4 + 4), the reason the horde stepped in.
        assert "8" in findings["forced_maintenance"].headline

    def test_generic_maintenance_is_not_critical(self, tmp_path: Path) -> None:
        """Maintenance not attributed to dropped jobs (e.g. operator-set) is informational, not critical."""
        bridge = self._bridge(_maintenance_pop("15:19:10.000", reason="paused by its operator"))
        findings = _diagnose(tmp_path, bridge)
        assert "forced_maintenance" in findings
        assert findings["forced_maintenance"].severity is not Severity.CRITICAL

    def test_silent_without_maintenance(self, tmp_path: Path) -> None:
        """A session that was never put into maintenance produces no maintenance finding."""
        findings = _diagnose(tmp_path, self._bridge(_give_up("15:19:08.000", jobs=1)))
        assert "forced_maintenance" not in findings

    def test_forced_for_server_slow_aborts_names_the_aborts(self, tmp_path: Path) -> None:
        """Maintenance forced for drops that came from server-side slow-aborts (not give-ups) is critical.

        When all dropped jobs came from server-side slow-aborts with no give-ups, the verdict must name
        those aborts as the cause and point at the slow-generation finding, not the scheduler-wedge one.
        """
        bridge = self._bridge(
            _server_slow_abort("06:38:37.000"),
            _server_slow_abort("06:42:12.000"),
            _maintenance_pop("07:33:02.000"),
        )
        finding = _diagnose(tmp_path, bridge)["forced_maintenance"]
        assert finding.severity is Severity.CRITICAL
        assert "cancelled 2 jobs as too slow" in " ".join(finding.evidence)
        assert "gave up" not in " ".join(finding.evidence)
        assert finding.see_also is FindingKind.SLOW_GENERATION_DROP_SPIRAL

    def test_forced_for_both_drop_kinds_names_both(self, tmp_path: Path) -> None:
        """When the worker both gave up backlog jobs and had generations aborted, the verdict names both."""
        bridge = self._bridge(
            _give_up("07:30:00.000", jobs=3),
            _server_slow_abort("07:31:00.000"),
            _maintenance_pop("07:33:02.000"),
        )
        finding = _diagnose(tmp_path, bridge)["forced_maintenance"]
        assert finding.severity is Severity.CRITICAL
        assert "gave up on 3 queued jobs" in " ".join(finding.evidence)
        assert "cancelled 1 job as too slow" in " ".join(finding.evidence)

    def test_counts_enriched_giveup_phrasing(self, tmp_path: Path) -> None:
        """The dropped-job count survives the worker enriching the give-up line with its wedge cause.

        The worker logs the give-up with a parenthetical cause and a maintenance note; the count parse
        keys on the stable prefix so this worker-log/tool contract does not silently drift.
        """
        enriched = (
            "2026-06-25 15:19:08.000 | CRITICAL | horde_worker_regen.process_management.process_manager:_give_up_on_wedged_jobs:2120 - "
            "Save-our-ship: gave up on 4 unservable job(s) (scheduler wedged with idle processes (queue "
            "deadlock) despite a healthy pool) and reported them faulted so the horde reissues them. "
            "Repeated drops like this can trigger horde-forced maintenance."
        )
        findings = _diagnose(tmp_path, self._bridge(enriched, _maintenance_pop("15:19:10.000")))
        assert findings["forced_maintenance"].severity is Severity.CRITICAL
        assert "4" in findings["forced_maintenance"].headline


class TestSchedulerStarvationWedge:
    """The root cause: an over-conservative VRAM budget deferring head-of-queue jobs on an idle device.

    The budget refuses to admit the head-of-queue model on a device with ample free VRAM, so the queue
    deadlocks with idle processes; the recovery supervisor soft-resets the pools and faults the backlog.
    The detector must separate this self-inflicted wedge from a transient near-miss that cleared on its own.
    """

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [
                f"2026-06-25 13:59:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                *lines,
            ]
        )

    def test_wedge_with_soft_reset_and_giveup_is_critical(self, tmp_path: Path) -> None:
        """Starvation that escalated to a soft reset and faulted jobs is the critical root-cause finding."""
        bridge = self._bridge(
            _starvation_diagnostic("15:18:52.000", starved_seconds=110, free_vram_mb=19179),
            _soft_reset("15:18:43.000"),
            _give_up("15:19:08.000", jobs=4),
        )
        findings = _diagnose(tmp_path, bridge)
        assert "scheduler_starvation_wedge" in findings
        finding = findings["scheduler_starvation_wedge"]
        assert finding.severity is Severity.CRITICAL
        # It reports the ample free VRAM (the budget's mistake) and the starvation duration.
        assert "19179" in " ".join(finding.evidence)
        assert "110" in finding.headline

    def test_transient_starvation_is_warning(self, tmp_path: Path) -> None:
        """A lone starvation diagnostic that cleared without a soft reset is a near-miss warning, not critical."""
        bridge = self._bridge(_starvation_diagnostic("14:21:44.000", starved_seconds=15, free_vram_mb=19829))
        findings = _diagnose(tmp_path, bridge)
        assert "scheduler_starvation_wedge" in findings
        assert findings["scheduler_starvation_wedge"].severity is Severity.WARNING

    def test_silent_for_crash_on_start(self, tmp_path: Path) -> None:
        """A crash-on-start give-up has no budget starvation, so the starvation detector stays silent."""
        bridge = self._bridge(
            _recovery("18:29:31.000", 1, reason="inference process replaced (crashed or hung)"),
            _recovery("18:29:40.000", 1, reason="inference process replaced (crashed or hung)"),
            _give_up("18:30:00.000", jobs=2),
        )
        findings = _diagnose(tmp_path, bridge)
        assert "scheduler_starvation_wedge" not in findings


class TestSlowGenerationDropSpiral:
    """The horde aborting generations as too slow: the drop mechanism behind a slow-worker maintenance.

    The scenario the starvation-wedge detector does not cover: the worker is not wedged, it is generating
    slower than the horde's per-job deadline. The server aborts each late submission and faults it, and a
    sustained run of those aborts draws forced maintenance. The detector must separate a
    sustained spiral (critical) from a couple of isolated slow jobs (warning), and must still fire when
    only the server aborts are present (no worker-side slowdown grading).
    """

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [
                f"2026-06-25 05:09:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                *lines,
            ]
        )

    @staticmethod
    def _dropped_job(
        short_id: str,
        *,
        popped_at: datetime,
        waited: float,
        generated: float,
        process: int = 3,
    ) -> list[str]:
        """Return the pop, dispatch, finish and abort lines of one job dropped by the horde as too slow."""
        full_id = f"{short_id}-0000-4000-8000-000000000000"
        dispatched_at = popped_at + timedelta(seconds=waited)
        finished_at = dispatched_at + timedelta(seconds=generated)
        aborted_at = finished_at + timedelta(seconds=1)

        def clock(moment: datetime) -> str:
            return moment.strftime("%H:%M:%S.000")

        return [
            _popped_job(clock(popped_at), job_id=full_id),
            _dispatch_line(clock(dispatched_at), job_id=short_id, process=process),
            _inference_finished_line(clock(finished_at), job_id=short_id, seconds=generated, process=process),
            _server_slow_abort(clock(aborted_at), job_id=full_id),
        ]

    def test_sustained_aborts_with_maintenance_is_critical(self, tmp_path: Path) -> None:
        """A run of slow-aborts that drew maintenance is the critical root-cause finding, with the metrics.

        The slow-sampling lines are written while the dropped jobs generate on the process named in each line, so
        their multiple and free VRAM describe the dropped jobs.
        """
        lines: list[str] = []
        for index in range(3):
            popped_at = datetime(2026, 6, 25, 6, 30 + index * 10)
            lines.extend(self._dropped_job(f"dddd000{index}", popped_at=popped_at, waited=5, generated=200))
        bridge = self._bridge(
            *lines[:4],
            _slowdown_grade("06:32:00.000", pid=3, ratio=4.0, free_vram_mb=5395),
            *lines[4:],
            _slowdown_grade("06:52:00.000", pid=3, ratio=4.1, free_vram_mb=5378),
            _maintenance_pop("07:33:02.000"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert finding.severity is Severity.CRITICAL
        assert "dropped 3 jobs" in finding.headline
        # It corroborates with the worst slowdown ratio and the lowest free VRAM (the over-commit signature).
        assert "4.1x" in finding.headline
        assert "5378 MB" in " ".join(finding.evidence)
        assert "Lower `max_power`" in finding.action

    def test_dropped_jobs_that_waited_to_start_blame_the_queue_not_settings(self, tmp_path: Path) -> None:
        """Dropped jobs that waited minutes and generated in seconds are a scheduling problem.

        Slow-sampling lines from other jobs in the same session do not describe the dropped ones, so
        they are neither cited nor allowed to turn the verdict into a settings problem.
        """
        lines: list[str] = []
        for index in range(3):
            popped_at = datetime(2026, 6, 25, 6, 30 + index * 10)
            lines.extend(self._dropped_job(f"eeee000{index}", popped_at=popped_at, waited=240, generated=4))
        bridge = self._bridge(
            _slowdown_grade("06:20:00.000", pid=2, ratio=4.9, free_vram_mb=7053),
            *lines,
            _slowdown_grade("06:31:00.000", pid=2, ratio=4.7, free_vram_mb=7100),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert finding.title == "Jobs were dropped while waiting to start"
        assert "waiting to start" in finding.headline
        assert "4.9x" not in finding.headline
        assert "own queue" in finding.action
        assert "scheduling problem" in finding.action
        assert "Lower `max_power`" not in finding.action
        assert "`max_batch`" not in finding.action
        evidence = " ".join(finding.evidence)
        assert "expected sampling time" not in evidence
        assert "eeee0000: waited 240s to start, generated for 4s" in evidence
        assert "720s in total waiting to start" in evidence

    def test_only_a_slow_sampling_line_on_a_dropped_job_is_cited(self, tmp_path: Path) -> None:
        """Of two slow-sampling lines written while a dropped job generated, only the one on its process counts."""
        popped_at = datetime(2026, 6, 25, 6, 30)
        lines = self._dropped_job("ffff0000", popped_at=popped_at, waited=5, generated=180, process=3)
        bridge = self._bridge(
            *lines[:2],
            _slowdown_grade("06:32:00.000", pid=3, ratio=4.2, free_vram_mb=5500),
            _slowdown_grade("06:32:01.000", pid=2, ratio=9.9, free_vram_mb=1200),
            *lines[2:],
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert "4.2x" in finding.headline
        assert "9.9x" not in finding.headline
        evidence = " ".join(finding.evidence)
        assert "process 3 is 4.2x" in evidence
        assert "process 2" not in evidence
        assert "1200 MB" not in evidence

    def test_a_dropped_job_without_its_lines_is_named_and_left_out(self, tmp_path: Path) -> None:
        """A dropped job whose pop is not in the log is said to be unreadable rather than guessed at."""
        popped_at = datetime(2026, 6, 25, 6, 30)
        unread_id = "abab0000-0000-4000-8000-000000000000"
        bridge = self._bridge(
            *self._dropped_job("acac0000", popped_at=popped_at, waited=200, generated=4),
            _dispatch_line("06:40:00.000", job_id="abab0000"),
            _server_slow_abort("06:43:00.000", job_id=unread_id),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        evidence = " ".join(finding.evidence)
        assert "does not show where the time went for 1 of the 2 dropped jobs" in evidence
        assert "abab0000" in evidence
        assert "200s in total waiting to start" in evidence

    def test_no_readable_dropped_job_says_so(self, tmp_path: Path) -> None:
        """When the log does not split any dropped job, the evidence says so.

        The evidence says that the dropped jobs' own split is not in the log.
        """
        bridge = self._bridge(
            _server_slow_abort("06:38:37.000"),
            _server_slow_abort("06:42:12.000", job_id="1b69c504-fd18-4474-8f99-3b9587a0fed9"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert "does not show where the time went for 2 of the 2 dropped jobs" in " ".join(finding.evidence)

    def test_three_aborts_without_maintenance_is_critical(self, tmp_path: Path) -> None:
        """A spiral is defined by a sustained abort run; it is critical even before maintenance lands."""
        bridge = self._bridge(
            _server_slow_abort("06:38:37.000"),
            _server_slow_abort("06:42:12.000"),
            _server_slow_abort("07:03:16.000"),
        )
        assert _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"].severity is Severity.CRITICAL

    def test_isolated_aborts_are_a_warning(self, tmp_path: Path) -> None:
        """A couple of stray slow-aborts (below the spiral threshold, no maintenance) is a warning."""
        bridge = self._bridge(_server_slow_abort("06:38:37.000"), _server_slow_abort("06:42:12.000"))
        assert _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"].severity is Severity.WARNING

    def test_fires_without_worker_side_slowdown_grading(self, tmp_path: Path) -> None:
        """The server aborts alone are enough; the worker-side grade only enriches the verdict."""
        bridge = self._bridge(
            _server_slow_abort("06:38:37.000"),
            _server_slow_abort("06:42:12.000"),
            _server_slow_abort("07:03:16.000"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert finding.severity is Severity.CRITICAL
        assert "expected sampling time" not in finding.headline

    def test_silent_without_aborts(self, tmp_path: Path) -> None:
        """A worker that grades slow jobs but never has one server-aborted produces no spiral finding."""
        bridge = self._bridge(_slowdown_grade("05:15:13.000"))
        assert "slow_generation_drop_spiral" not in _diagnose(tmp_path, bridge)

    def test_post_inference_aging_is_distinguished_from_slow_gpu(self, tmp_path: Path) -> None:
        """Fast generation and a fast dispatch, but a long finished->submit tail, is pipeline aging.

        The wait is located from the lifecycle lines rather than inferred from the ratio: each job here
        is dispatched within seconds of its pop and generates in seconds, then sits between the
        inference-finished line and its submit. That is a downstream bottleneck (typically the safety
        stage), and the detector must say so rather than blaming generation throughput.
        """
        lines = []
        for index in range(3):
            job_id = f"aaaa000{index}"
            lines.extend(
                [
                    _dispatch_line(f"07:1{index}:03.000", job_id=job_id),
                    _inference_finished_line(f"07:1{index}:10.000", job_id=job_id, seconds=7.0),
                    _submit_latency(f"07:1{index}:59.000", popped_ago=59.0, gen=7.0, job_id=job_id),
                ],
            )
        bridge = self._bridge(
            *lines,
            _safety_duration("07:13:30.000", seconds=9.2),
            _server_slow_abort("07:14:00.000"),
            _server_slow_abort("07:18:00.000"),
            _server_slow_abort("07:22:00.000"),
            _maintenance_pop("07:33:02.000"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert finding.severity is Severity.CRITICAL
        assert "waiting after generation" in finding.headline
        assert "after generation finished" in " ".join(finding.evidence)
        # The remediation must not blame max_power for a pipeline-balance problem.
        assert "stops taking new jobs" in finding.detail
        assert "`max_power` will not help" in finding.action

    def test_pre_inference_aging_points_at_scheduling_not_safety(self, tmp_path: Path) -> None:
        """Jobs that wait for a lane, then generate and submit quickly, are a scheduling problem.

        This is the case the detector used to misattribute: it saw only the pop->submit total and blamed
        the post-inference queue and the safety stage, when the wait was entirely in front of inference.
        The verdict must name the pop->dispatch median and point at dispatch rather than at safety.
        """
        lines = []
        for index in range(3):
            job_id = f"bbbb000{index}"
            lines.extend(
                [
                    _dispatch_line(f"07:1{index}:50.000", job_id=job_id),
                    _inference_finished_line(f"07:1{index}:57.000", job_id=job_id, seconds=7.0),
                    _submit_latency(f"07:1{index}:59.000", popped_ago=59.0, gen=7.0, job_id=job_id),
                ],
            )
        bridge = self._bridge(
            *lines,
            _safety_duration("07:13:30.000", seconds=1.1),
            _server_slow_abort("07:14:00.000"),
            _server_slow_abort("07:18:00.000"),
            _server_slow_abort("07:22:00.000"),
            _maintenance_pop("07:33:02.000"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert finding.severity is Severity.CRITICAL
        assert "waiting to start" in finding.headline
        assert "before the job started" in " ".join(finding.evidence)
        assert "safety" not in finding.title
        assert finding.see_also is FindingKind.MULTI_CARD_DISPATCH_SERIALIZATION

    def test_aging_with_no_lifecycle_lines_declines_to_locate_the_wait(self, tmp_path: Path) -> None:
        """An older capture with only submit lines cannot say where the wait was, and must not guess."""
        bridge = self._bridge(
            _submit_latency("07:13:09.000", popped_ago=180.0, gen=7.0, job_id="cccc0001"),
            _submit_latency("07:13:19.000", popped_ago=175.0, gen=8.0, job_id="cccc0002"),
            _submit_latency("07:13:29.000", popped_ago=170.0, gen=7.5, job_id="cccc0003"),
            _server_slow_abort("07:14:00.000"),
            _server_slow_abort("07:18:00.000"),
            _server_slow_abort("07:22:00.000"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert "this log cannot say where" in finding.headline
        assert "cannot say where the time went" in finding.title

    def test_genuinely_slow_generation_keeps_gpu_framing(self, tmp_path: Path) -> None:
        """When generation itself is slow (latency ~ generation time), keep the slow-GPU remediation."""
        bridge = self._bridge(
            _submit_latency("07:13:09.000", popped_ago=40.0, gen=38.0),
            _submit_latency("07:13:59.000", popped_ago=42.0, gen=39.0),
            _slowdown_grade("07:04:00.000", ratio=4.1, free_vram_mb=5378),
            _server_slow_abort("07:14:00.000"),
            _server_slow_abort("07:18:00.000"),
            _server_slow_abort("07:22:00.000"),
        )
        finding = _diagnose(tmp_path, bridge)["slow_generation_drop_spiral"]
        assert "waiting after generation" not in finding.headline
        assert "Lower `max_power`" in finding.action


class TestConsecutiveFailurePause:
    """The worker self-pausing job pops after three consecutive faults."""

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [
                f"2026-06-25 13:59:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                *lines,
            ]
        )

    def test_pause_detected(self, tmp_path: Path) -> None:
        """The self-pause is surfaced as a warning so the fault cause gets investigated."""
        findings = _diagnose(tmp_path, self._bridge(_consecutive_pause("15:19:11.000")))
        assert "consecutive_failure_pause" in findings
        assert findings["consecutive_failure_pause"].severity is Severity.WARNING

    def test_silent_when_no_pause(self, tmp_path: Path) -> None:
        """A healthy session never self-pauses, so there is no pause finding."""
        bridge = self._bridge("2026-06-25 15:19:11.000 | INFO | x:y:1 - all good")
        assert "consecutive_failure_pause" not in _diagnose(tmp_path, bridge)


_TEXT_FLOW = "horde_worker_regen.process_management.jobs.text_generation_coordinator"
_TEXT_BUSY_REASON = (
    "Text backend is already generating (backend at http://127.0.0.1:5001, generation "
    "6dbc2470-de25-45d6-b003-606cc79cd552, status 503: ...)"
)


_TEXT_WEDGE_COUNTERS = "[backend counters: 41 generations completed at spell start, 41 now, idle no, queue 2]"
"""The bracket a current worker's wedge line carries for a backend that reports its own counters."""
_TEXT_WEDGE_NO_COUNTERS = "[backend reports no counters]"
"""The bracket a current worker's wedge line carries for a backend that keeps no counters."""


def _text_wedge_hold(ts: str, *, relaunch_bound: bool = False, counters: str | None = None) -> str:
    """The text flow's wedge-hold line: a relaunch, or the exhausted relaunch bound.

    ``counters`` is the bracket a current worker writes after the busy figures; None is the line a worker
    from before the counters wrote.
    """
    busy_for = (
        "The text backend at http://127.0.0.1:5001 has answered busy for 64s (5 busy answers) with no job "
        "receiving text"
    )
    if counters is not None:
        busy_for = f"{busy_for} {counters}"
    if relaunch_bound:
        return (
            f"2026-09-21 {ts} | ERROR    | {_TEXT_FLOW}:_enter_wedge_hold:1167 - {busy_for}, after 3 relaunches "
            "with no successful generation between them. It is not relaunched again, and no text jobs are popped "
            "until it generates or restarts."
        )
    return (
        f"2026-09-21 {ts} | WARNING  | {_TEXT_FLOW}:_enter_wedge_hold:1184 - {busy_for}; it looks wedged. "
        "Relaunching it (relaunch 1 of 3 without a successful generation). No text jobs are popped until it "
        "answers again."
    )


def _text_busy_reoffer(ts: str, job: str) -> str:
    """The flow re-offering a job the backend refused as busy (DEBUG, so present only at debug level)."""
    return (
        f"2026-09-21 {ts} | DEBUG    | {_TEXT_FLOW}:_offer_until_answered:1282 - Text backend busy for job {job}, "
        f"re-offering it: {_TEXT_BUSY_REASON}"
    )


def _text_busy_fault_legacy(ts: str, job: str) -> str:
    """An older worker faulting a job after a fixed number of busy answers."""
    return (
        f"2026-09-21 {ts} | WARNING  | {_TEXT_FLOW}:_offer_until_answered:1277 - Text backend was busy for all 5 "
        f"attempts at job {job}; faulting it rather than holding it longer: {_TEXT_BUSY_REASON}"
    )


def _text_fault_reported(ts: str, job: str) -> str:
    return f"2026-09-21 {ts} | INFO     | {_TEXT_FLOW}:_note_submitted:1500 - Reported text job {job} as faulted to the horde"


def _text_submitted(ts: str, job: str) -> str:
    return (
        f"2026-09-21 {ts} | SUCCESS  | {_TEXT_FLOW}:_note_submitted:1514 - Submitted text job {job} for 0.66 kudos. "
        "Job popped 3.84 seconds ago."
    )


class TestTextBackendWedged:
    """A text backend refusing every job as busy while it generates nothing, from either worker generation."""

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-09-21 20:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    @staticmethod
    def _refused_and_faulted(minute: int, job: str, *, legacy_warning: bool) -> list[str]:
        """One job refused as busy, then faulted back to the horde, a minute into the hour given."""
        refusal = _text_busy_fault_legacy if legacy_warning else _text_busy_reoffer
        return [refusal(f"20:{minute:02d}:10.000", job), _text_fault_reported(f"20:{minute:02d}:12.000", job)]

    def test_fires_on_the_wedge_hold_lines(self, tmp_path: Path) -> None:
        """A current worker's own wedge lines are the finding, and an exhausted relaunch bound is named."""
        bridge = self._bridge(
            _text_wedge_hold("20:05:00.000"),
            _text_wedge_hold("20:15:00.000", relaunch_bound=True),
        )

        finding = _diagnose(tmp_path, bridge)["text_backend_wedged"]

        assert finding.severity is Severity.CRITICAL
        assert "2 times" in finding.headline
        assert "restarting it did not help" in finding.headline
        assert "`text_threads`" in finding.action
        assert "failed to find a memory slot" in finding.action
        assert finding.see_also is FindingKind.FORCED_MAINTENANCE

    def test_the_headline_states_the_backends_standing_count(self, tmp_path: Path) -> None:
        """The count of finished generations standing still is the proof, so the headline carries it."""
        bridge = self._bridge(
            _text_wedge_hold("20:05:00.000", counters=_TEXT_WEDGE_COUNTERS),
            _text_wedge_hold("20:15:00.000", relaunch_bound=True, counters=_TEXT_WEDGE_COUNTERS),
        )

        finding = _diagnose(tmp_path, bridge)["text_backend_wedged"]

        assert "finished generations stopped at 41" in finding.headline
        assert "2 times" in finding.headline
        assert "restarting it did not help" in finding.headline
        assert "generating nothing" not in finding.headline, "the count replaces the claim it proves"

    def test_the_headline_says_when_the_backend_reported_no_counts(self, tmp_path: Path) -> None:
        """A hold on busy answers alone says so, since nothing but the refusals backs it."""
        bridge = self._bridge(_text_wedge_hold("20:05:00.000", counters=_TEXT_WEDGE_NO_COUNTERS))

        finding = _diagnose(tmp_path, bridge)["text_backend_wedged"]

        assert "once" in finding.headline
        assert "reported no generation counts" in finding.headline

    def test_a_line_from_before_the_counters_keeps_its_headline(self, tmp_path: Path) -> None:
        """An older worker's line states no counters, and its headline claims none."""
        finding = _diagnose(tmp_path, self._bridge(_text_wedge_hold("20:05:00.000")))["text_backend_wedged"]

        assert finding.headline == "The text backend refused every job as busy while generating nothing, once."

    def test_fires_on_the_legacy_run_of_busy_faults(self, tmp_path: Path) -> None:
        """An older worker left only busy refusals and fault reports, with no submit, for hours."""
        lines: list[str] = []
        for minute in range(0, 60, 5):
            lines.extend(self._refused_and_faulted(minute, f"{minute:08x}", legacy_warning=True))

        finding = _diagnose(tmp_path, self._bridge(*lines))["text_backend_wedged"]

        assert finding.severity is Severity.CRITICAL
        assert "12 text jobs in a row" in finding.headline
        assert "55 minutes" in finding.headline

    def test_the_legacy_run_is_read_from_debug_refusals_too(self, tmp_path: Path) -> None:
        """At debug level the re-offer lines alone show which faulted jobs were refused as busy."""
        lines: list[str] = []
        for minute in range(0, 30, 5):
            lines.extend(self._refused_and_faulted(minute, f"{minute:08x}", legacy_warning=False))

        assert "text_backend_wedged" in _diagnose(tmp_path, self._bridge(*lines))

    def test_silent_on_a_busy_backend_that_then_submits(self, tmp_path: Path) -> None:
        """Busy refusals that end in submitted jobs are a full backend doing its work."""
        lines: list[str] = []
        for minute in range(0, 60, 5):
            job = f"{minute:08x}"
            lines.extend(
                [_text_busy_reoffer(f"20:{minute:02d}:10.000", job), _text_submitted(f"20:{minute:02d}:40.000", job)],
            )

        assert "text_backend_wedged" not in _diagnose(tmp_path, self._bridge(*lines))

    def test_a_submit_inside_the_run_breaks_it(self, tmp_path: Path) -> None:
        """Faults on either side of one delivered job are two short runs, not one stuck backend."""
        lines: list[str] = []
        for minute in range(0, 20, 5):
            lines.extend(self._refused_and_faulted(minute, f"{minute:08x}", legacy_warning=True))
        lines.append(_text_submitted("20:22:00.000", "aaaaaaaa"))
        for minute in range(25, 45, 5):
            lines.extend(self._refused_and_faulted(minute, f"{minute:08x}", legacy_warning=True))

        assert "text_backend_wedged" not in _diagnose(tmp_path, self._bridge(*lines))

    def test_silent_on_faults_the_backend_never_refused(self, tmp_path: Path) -> None:
        """Text jobs faulted for another reason are not this finding's business."""
        lines = [_text_fault_reported(f"20:{minute:02d}:12.000", f"{minute:08x}") for minute in range(0, 60, 5)]

        assert "text_backend_wedged" not in _diagnose(tmp_path, self._bridge(*lines))


_PROCESS_LIFECYCLE = "horde_worker_regen.process_management.lifecycle.process_lifecycle"
_INFERENCE_SCHEDULER = "horde_worker_regen.process_management.scheduling.inference_scheduler"


def _inference_start_retired(ts: str, *, device: int = 0, structural: bool = False) -> str:
    """The lifecycle retiring a deferred inference start: a stalled wait, or a structural shortfall."""
    cause = (
        "has a structural shortfall (it needs 3044MB free and the card can give back at most 677MB beside its "
        "standing tenants, 552MB free now, waited 2s)"
        if structural
        else "has waited 604s with no headroom progress (552MB free, governor pressure; the start needs at least "
        "3044MB and a healthy governor)"
    )
    return (
        f"2026-06-25 {ts} | WARNING  | {_PROCESS_LIFECYCLE}:_retire_stalled_inference_start:1424 - Deferred "
        f"INFERENCE process 2 start on device {device} {cause}. Retiring the slot: device {device} now plans 1 "
        "inference process(es) and the worker plans 1. It is planned again once the card has held room for a "
        "start for 300s."
    )


def _inference_slot_restored(ts: str, *, device: int = 0) -> str:
    """The lifecycle planning a retired inference slot again once its card held room through the dwell."""
    return (
        f"2026-06-25 {ts} | INFO     | {_PROCESS_LIFECYCLE}:_restore_retired_inference_slot:1518 - Restoring a "
        f"retired INFERENCE slot on device {device} as process 3: the card has held room for a start for 301s "
        f"(8120MB free, the start needs 3044MB). Device {device} now plans 2 inference process(es) and the worker "
        "plans 2."
    )


def _safety_start_escalated(ts: str, *, device: int = 0, structural: bool = False) -> str:
    """The lifecycle starting a deferred safety process on the CPU: a stalled wait, or a structural shortfall."""
    cause = (
        "has a structural shortfall. It needs 1631MB free and the card can give back at most 677MB beside its "
        "standing tenants (650MB free now, waited 3s)."
        if structural
        else "has waited 612s with no headroom progress (650MB free, governor pressure; the start needs at least "
        "1631MB and a healthy governor)."
    )
    return (
        f"2026-06-25 {ts} | WARNING  | {_PROCESS_LIFECYCLE}:_escalate_safety_start_off_gpu:1338 - Deferred SAFETY "
        f"process start on device {device} {cause} Starting the safety process on the CPU so finished images can "
        "be checked; runtime safety placement returns it to a GPU once a permitted card shows durable room."
    )


def _managed_text_backend_charged(ts: str, *, device: int = 0) -> str:
    """The scheduler charging the text backend it launched against its card."""
    return (
        f"2026-06-25 {ts} | INFO     | {_INFERENCE_SCHEDULER}:_note_managed_tenant_charge:5097 - VRAM: the managed "
        f"text backend holds 5120 MB on device {device}; it is charged as a standing floor there and the most one "
        f"load on device {device} can now be offered is 17800 MB."
    )


def _managed_text_backend_released(ts: str, *, device: int = 0) -> str:
    """The scheduler releasing the text backend's charge when it stops serving."""
    return (
        f"2026-06-25 {ts} | INFO     | {_INFERENCE_SCHEDULER}:_note_managed_tenant_charge:5077 - VRAM: the managed "
        f"text backend no longer serves on device {device}; its 5120 MB standing floor there is released."
    )


def _session_line(ts: str) -> str:
    """An unrelated line that extends the session to ``ts``."""
    return f"2026-06-25 {ts} | INFO     | x:y:1 - working"


class TestInferenceSlotRetired:
    """A card serving with fewer image processes than planned, which otherwise reads as idle capacity."""

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 01:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_a_structural_retirement_never_restored_reads_as_the_cards_configuration(self, tmp_path: Path) -> None:
        """The card cannot hold its planned processes, so the numbers lead and the advice changes the plan."""
        bridge = self._bridge(_inference_start_retired("01:17:51.000", structural=True), _session_line("04:08:00.000"))

        finding = _diagnose(tmp_path, bridge)["inference_slot_retired"]

        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "Card 0 ran 1 image process fewer for the session's last 2.8 hours, because it can free 677MB and a "
            "start needs 3044MB."
        )
        assert "cannot hold every image process" in finding.action
        assert "`max_threads`" in finding.action
        assert "`text_gpu_device_index`" not in finding.action
        assert any("to the session end" in line for line in finding.evidence)

    def test_the_text_backend_on_the_card_is_named_as_what_to_move(self, tmp_path: Path) -> None:
        """A structural shortfall beside the backend the worker launched is fixed by moving the backend."""
        bridge = self._bridge(
            _managed_text_backend_charged("01:05:00.000"),
            _inference_start_retired("01:17:51.000", structural=True),
        )

        finding = _diagnose(tmp_path, bridge)["inference_slot_retired"]

        assert "`text_gpu_device_index`" in finding.action

    def test_a_released_text_backend_is_not_named(self, tmp_path: Path) -> None:
        """The charge is replayed in order, so a backend that stopped serving before the retirement is not blamed."""
        bridge = self._bridge(
            _managed_text_backend_charged("01:05:00.000"),
            _managed_text_backend_released("01:10:00.000"),
            _inference_start_retired("01:17:51.000", structural=True),
        )

        finding = _diagnose(tmp_path, bridge)["inference_slot_retired"]

        assert "`text_gpu_device_index`" not in finding.action

    def test_a_stalled_retirement_never_restored_names_the_free_memory_it_waited_for(self, tmp_path: Path) -> None:
        """A drainable wait that never recovered is a warning about what holds the card."""
        bridge = self._bridge(_inference_start_retired("01:17:51.000"), _session_line("01:47:51.000"))

        finding = _diagnose(tmp_path, bridge)["inference_slot_retired"]

        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "Card 0 ran 1 image process fewer for the session's last 30 minutes, because free memory stayed below "
            "the 3044MB a start needs."
        )
        assert "another program" in finding.action

    def test_a_restored_retirement_is_context(self, tmp_path: Path) -> None:
        """The worker got the process back, so the finding is a note with how long the card ran short."""
        bridge = self._bridge(
            _inference_start_retired("01:17:51.000"),
            _inference_slot_restored("01:42:51.000"),
            _session_line("04:00:00.000"),
        )

        finding = _diagnose(tmp_path, bridge)["inference_slot_retired"]

        assert finding.severity is Severity.INFO
        assert finding.headline == (
            "Card 0 ran one image process fewer once, for 25 minutes in total, and the worker started it again "
            "each time."
        )
        assert finding.action.startswith("No action needed.")
        assert any("from 01:17:51 to 01:42:51" in line for line in finding.evidence)

    def test_a_restore_on_another_card_does_not_close_the_retirement(self, tmp_path: Path) -> None:
        """Retirements pair with restores on their own card only."""
        bridge = self._bridge(
            _inference_start_retired("01:17:51.000", device=0),
            _inference_slot_restored("01:42:51.000", device=1),
            _session_line("02:17:51.000"),
        )

        finding = _diagnose(tmp_path, bridge)["inference_slot_retired"]

        assert finding.severity is Severity.WARNING
        assert "for the session's last 1.0 hours" in finding.headline

    def test_silent_without_a_retirement(self, tmp_path: Path) -> None:
        """A restore line alone, or no lifecycle line at all, is no finding."""
        assert "inference_slot_retired" not in _diagnose(tmp_path, self._bridge(_session_line("01:10:00.000")))


class TestSafetyStartEscalatedToCpu:
    """A safety start that could not get room on its card, started on the CPU instead."""

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 01:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_a_stalled_wait_states_how_long_the_card_failed_to_free_room(self, tmp_path: Path) -> None:
        """The headline includes the wait and the requirement. The evidence shows safety stayed on the CPU."""
        bridge = self._bridge(_safety_start_escalated("01:26:33.000"), _session_line("04:00:00.000"))

        finding = _diagnose(tmp_path, bridge)["safety_start_escalated_to_cpu"]

        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "The safety check started on the CPU after card 0 spent 10 minutes failing to free the 1631MB it needs."
        )
        assert "slower on the CPU" in finding.action
        assert (
            finding.evidence[0]
            == "After the last move to the CPU, the safety check stayed on the CPU until the session ended."
        )
        assert finding.see_also is FindingKind.SAFETY_STAGE_STALL

    def test_a_structural_shortfall_states_the_cards_room(self, tmp_path: Path) -> None:
        """The card can never free what the check needs, so the advice changes what shares it."""
        bridge = self._bridge(
            _managed_text_backend_charged("01:05:00.000"),
            _safety_start_escalated("01:16:33.000", structural=True),
        )

        finding = _diagnose(tmp_path, bridge)["safety_start_escalated_to_cpu"]

        assert finding.headline == (
            "The safety check started on the CPU because card 0 can free 677MB and the check needs 1631MB."
        )
        assert "`text_gpu_device_index`" in finding.action

    def test_the_evidence_says_when_safety_went_back_to_a_card(self, tmp_path: Path) -> None:
        """Runtime safety placement restoring the process ends the CPU checks, and the evidence dates it."""
        bridge = self._bridge(
            _safety_start_escalated("01:26:33.000"),
            _safety_placement_cycle("02:10:00.000", owner="Runtime safety placement", restoring=True),
        )

        finding = _diagnose(tmp_path, bridge)["safety_start_escalated_to_cpu"]

        assert (
            finding.evidence[0] == "After the last move to the CPU, the safety check returned to a card at 02:10:00."
        )

    def test_a_restore_before_the_escalation_is_not_a_return(self, tmp_path: Path) -> None:
        """Only a restore after the escalation counts."""
        bridge = self._bridge(
            _safety_placement_cycle("01:10:00.000", owner="Runtime safety placement", restoring=True),
            _safety_start_escalated("01:26:33.000"),
        )

        finding = _diagnose(tmp_path, bridge)["safety_start_escalated_to_cpu"]

        assert "stayed on the CPU" in finding.evidence[0]

    def test_silent_without_an_escalation(self, tmp_path: Path) -> None:
        """A session whose safety process started where it was planned has no such finding."""
        assert "safety_start_escalated_to_cpu" not in _diagnose(tmp_path, self._bridge(_session_line("01:10:00.000")))


def _oom_coresident(ts: str, *, slot: int = 4, model: str = "Z-Image-Turbo") -> str:
    """A faulted-inference OOM carrying the allocator's co-residency accounting (the over-admission case).

    Mirrors the real emit: the generic wrapper, the faulting model, the free-VRAM figure, and two sibling
    'Process N has X GiB memory in use' lines (so total co-residency is 3 with the faulting process).
    """
    return (
        f"2026-06-24 {ts} | ERROR    | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_faulted_inference_result:912 - "
        f"Job 9cbb045c faulted on process {slot}: RuntimeError: Pipeline failed to run - declared output "
        f"node(s) ['output_image'] produced no results. Model: {model}. Error: sampler (KSampler): "
        f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 30.00 MiB. GPU 0 has a total "
        f"capacity of 23.51 GiB of which 193.56 MiB is free. Process 2733578 has 3.97 GiB memory in use. "
        f"Process 2733829 has 3.43 GiB memory in use. Including non-PyTorch memory, this process has 12.85 "
        f"GiB memory in use."
    )


def _fd_fault(
    ts: str,
    *,
    slot: int = 3,
    model: str = "WAI-NSFW-illustrious-SDXL",
    node: str = "sampler",
    resource: str = "/proc/meminfo",
) -> str:
    """A faulted-inference result whose underlying error is EMFILE (errno 24, 'Too many open files')."""
    return (
        f"2026-06-24 {ts} | WARNING  | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_faulted_inference_result:892 - "
        f"Job 597d4471 faulted on process {slot} (RuntimeError: Pipeline failed to run - declared output "
        f"node(s) ['output_image'] produced no results. Model: {model}. Error: {node} (HordeCheckpointLoader): "
        f"OSError: [Errno 24] Too many open files: '{resource}'"
    )


class TestResourceFindings:
    """OOM and the swallowed-OOM classification gap."""

    def test_oom_detected(self, tmp_path: Path) -> None:
        """An explicit CUDA OOM is surfaced as a critical finding."""
        bridge = "\n".join(
            [
                f"2026-06-24 18:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                "2026-06-24 18:00:10.000 | ERROR | x:y:1 - CUDA out of memory. Tried to allocate 2.00 GiB",
            ],
        )
        assert "oom" in _diagnose(tmp_path, bridge)

    def test_swallowed_oom_detected(self, tmp_path: Path) -> None:
        """A generic 'no images produced' fault is flagged as a possible swallowed OOM."""
        bridge = "\n".join(
            [
                f"2026-06-24 18:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                "2026-06-24 18:00:10.000 | WARNING | x:y:1 - Job faulted: no images were produced",
            ],
        )
        assert "swallowed_oom" in _diagnose(tmp_path, bridge)

    def test_oom_names_model_and_coresidency(self, tmp_path: Path) -> None:
        """The OOM finding names the faulting model and the card's over-admission fingerprint.

        A bare count ("8 OOM faults") does not tell a maintainer whether one model was too large or many
        were over-admitted. The allocator message carries both; the finding must lift them.
        """
        bridge = "\n".join([f"2026-06-24 18:00:00.000 | DEBUG | x:y:1 - {_STARTUP}", _oom_coresident("18:00:10.000")])
        findings = _diagnose(tmp_path, bridge)
        assert "oom" in findings
        verdict = findings["oom"].headline
        assert "Z-Image-Turbo" in verdict
        assert "process 4" in verdict
        # Two sibling "Process N has ..." lines + the faulting process itself == 3 co-resident.
        assert "3 processes sharing the card" in verdict
        assert "194 MiB free" in verdict

    def test_fd_exhaustion_detected(self, tmp_path: Path) -> None:
        """An EMFILE (errno 24) run of faults is surfaced as its own critical finding.

        This must not be swallowed by the OOM detector: it shares the generic 'produced no results'
        wrapper but is a descriptor leak, needing a different fix. The finding names the slot, the model
        that was running when the ceiling was hit, the refused open, and the slot replacement.
        """
        bridge = "\n".join(
            [
                f"2026-06-24 20:00:00.000 | DEBUG | x:y:1 - {_STARTUP}",
                _fd_fault("20:09:24.000", node="sampler", resource="/proc/meminfo"),
                _fd_fault("20:13:46.000", node="model_loader", resource="/proc/meminfo"),
                _fd_fault("20:16:00.000", node="model_loader", resource="/proc/2733826/stat"),
                _recovery(
                    "20:16:16.000",
                    3,
                    reason="inference process replaced (failed to load model WAI-NSFW-illustrious-SDXL)",
                    last_state="PRELOADING_MODEL",
                ),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "file_descriptor_exhaustion" in findings
        fd = findings["file_descriptor_exhaustion"]
        assert fd.severity is Severity.CRITICAL
        assert "WAI-NSFW-illustrious-SDXL" in fd.headline
        assert "process 3" in fd.headline
        assert any("/proc/meminfo" in line for line in fd.evidence)
        assert "replaced" in fd.action
        # The mechanism note that keeps a maintainer from mistaking it for an OOM.
        assert "file handles" in fd.headline

    def test_fd_exhaustion_and_oom_are_distinct(self, tmp_path: Path) -> None:
        """A descriptor-exhaustion session raises no OOM finding, and vice versa (no cross-contamination)."""
        fd_bridge = "\n".join(
            [f"2026-06-24 20:00:00.000 | DEBUG | x:y:1 - {_STARTUP}", _fd_fault("20:09:24.000")],
        )
        fd_findings = _diagnose(tmp_path, fd_bridge)
        assert "file_descriptor_exhaustion" in fd_findings
        assert "oom" not in fd_findings

        oom_bridge = "\n".join(
            [f"2026-06-24 20:00:00.000 | DEBUG | x:y:1 - {_STARTUP}", _oom_coresident("20:20:26.000")],
        )
        oom_findings = _diagnose(tmp_path, oom_bridge)
        assert "oom" in oom_findings
        assert "file_descriptor_exhaustion" not in oom_findings


def _safety_lost_result(ts: str, *, job_id: str = "ab3164c9") -> str:
    """The dispatcher line emitted when a safety verdict arrives for no tracked job (a lost result)."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_safety_result:766 - "
        f"Expected to find a completed job with ID {job_id} but none was found. This should only happen when "
        "certain process crashes occur."
    )


def _safety_requeue(ts: str, *, job_id: str = "ab3164c9", aged: int = 46, attempt: int = 1) -> str:
    """The safety-orphan watchdog requeuing a stranded job for a fresh check (recoverable case)."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.process_manager:_reconcile_orphaned_safety_jobs:0 - "
        f"Job {job_id} awaited a safety verdict for {aged}s with none returned; requeued it for a fresh safety "
        f"check (attempt {attempt}/3). Its images are re-checked, never submitted unchecked."
    )


def _safety_unrecoverable(ts: str, *, job_id: str = "ab3164c9") -> str:
    """The watchdog faulting a job with no image because safety could not check it (escalation)."""
    return (
        f"2026-06-25 {ts} | CRITICAL | horde_worker_regen.process_management.process_manager:_reconcile_orphaned_safety_jobs:0 - "
        f"Job {job_id} could not be safety-checked (requeued 3 times without a verdict); dropping its images and "
        "faulting it so the horde reissues it (an image the safety check never cleared is never submitted). "
        "Soft-pausing pops until safety recovers."
    )


def _safety_soft_pause(ts: str) -> str:
    """The worker soft-pausing pops because safety could not be relied on to check a result."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.process_manager:_engage_safety_soft_pause:0 - "
        "Soft-pausing job pops for 60s: safety could not check a result (requeued 3 times without a verdict). "
        "In-flight checked jobs still submit; pops resume automatically once safety recovers, so the worker does "
        "not keep taking on work it cannot safety-check."
    )


def _safety_backpressure(ts: str, *, backlog: int = 6, cap: int = 2, oldest: int = 145) -> str:
    """The popper withholding pops because the post-inference safety backlog is too deep."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.jobs.job_popper:api_job_pop:638 - "
        f"Withholding job pops: post-inference safety backlog {backlog} >= cap {cap} (oldest waiting safety job "
        f"{oldest}s). The safety stage is slower than inference; if this persists, enable safety_on_gpu or speed "
        "safety up."
    )


def _dispatch_stall(ts: str, *, reason: str, model: str = "AlbedoBase XL (SDXL)", parked: int = 30) -> str:
    """The scheduler explaining why a head-of-queue job is not dispatching."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.scheduling.inference_scheduler:_log_dispatch_stall_if_needed:0 - "
        f"Inference dispatch stalled: head 4006e936 ({model}) has been parked {parked}s: {reason}."
    )


def _whole_card_reserve(
    ts: str,
    *,
    model: str = "AlbedoBase XL (SDXL)",
    current: int = 4,
    after: int = 3,
    total: int = 4,
    target: int = 3,
    free_mb: int = 9443,
) -> str:
    """inference_scheduler._establish_whole_card_residency: the worker reserving the device for a model.

    The process-count figures and the residency snapshot's ``device_free_vram`` are what say whether the
    claim reduced anything, so they are parameterized rather than baked into the fixture.
    """
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.scheduling.inference_scheduler:_establish_whole_card_residency:1043 - "
        f"Whole-card residency: reserving the device for {model} (inference processes {current} -> {after} of "
        f"{total}, target {target}) and moving safety off-GPU. Its weights + activations need the whole ~24GB "
        "card; co-resident siblings/safety would force the driver to stream activations to host RAM and run "
        f"several times slower. slots=[#1:{model}[WAITING_FOR_JOB]] device_free_vram={free_mb}MB"
    )


def _stream_forecast(
    ts: str,
    *,
    model: str = "AlbedoBase XL (SDXL)",
    marginal_mb: int = 276,
    source: str = "probe",
    unreclaimable_mb: int = 1450,
    needs_reduction: bool = True,
) -> str:
    """inference_scheduler._log_stream_forecast: the establishment-time arithmetic behind a claim."""
    return (
        f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.scheduling.inference_scheduler:_log_stream_forecast:1345 - "
        f"Stream forecast for {model}: weights ~9158 MB + 1519 MB reserve do not fit 8679 MB free: exclusive "
        f"[free_now=8679.0, after_model_evict=10129.0, alone=16100.0, unreclaimable={unreclaimable_mb}MB, "
        f"live_procs=2, overhead/proc=275MB, marginal/ctx={marginal_mb}MB(src={source},probe=276,"
        f"idle_floor=143)] -> coresident=False, needs_exclusive=True, "
        f"needs_process_count_reduction={needs_reduction}(max_resident=2), streams_unavoidably=False"
    )


def _fault_report(ts: str, *, job_id: str, popped: float = 419.31) -> str:
    """job_submitter.submit_single_generation: the terminal per-job fault reported to the horde."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.jobs.job_submitter:submit_single_generation:449 - "
        f"{job_id} faulted. Reported fault to the horde. Job popped {popped} seconds ago and took 0.00 to generate."
    )


def _popped_job(ts: str, *, job_id: str, model: str = "AlbedoBase XL (SDXL)") -> str:
    """job_popper.api_job_pop: the pop line that binds a job id to the model it was popped for."""
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.jobs.job_popper:api_job_pop:2122 - "
        f"Popped job {job_id} (38 eMPS) (model: {model}, batch: 2, loras: False, post_processing: False)"
    )


def _faulted_on_process(
    ts: str,
    *,
    job_id: str,
    slot: int = 3,
    model: str = "AlbedoBase XL (SDXL)",
    error: str = "sampler (KSampler): RuntimeError: boom",
    requeued: bool = False,
) -> str:
    """message_dispatcher._handle_faulted_inference_result: a job faulted on the slot that ran it.

    ``requeued`` produces the bounded-retry wording, which is the same line for an attempt the tracker
    handed back rather than a job the worker lost.
    """
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_faulted_inference_result:892 - "
        f"Job {job_id} faulted on process {slot} (RuntimeError: Pipeline failed to run - declared output "
        f"node(s) ['output_image'] produced no results. Model: {model}. Error: {error}"
        + ("); requeued for another attempt." if requeued else "")
    )


def _sample_stage_fault(
    ts: str,
    *,
    job_id: str,
    error: str = "Model reference for category image_generation not found or could not be parsed.",
) -> str:
    """inference_process._run_sample_stage: the disaggregated sample stage faulting a job (child log)."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.workers.inference_process:_run_sample_stage:1206 - "
        f"Sample stage faulted for job {job_id}: {error}"
    )


def _model_reference_stale(ts: str, *, filename: str = "stable_diffusion.json") -> str:
    """horde_model_reference replica backend: a cached category file going stale under an in-flight job."""
    return (
        f"2026-06-25 {ts} | DEBUG    | horde_model_reference.backends.replica_backend_base:needs_refresh:332 - "
        f"File {filename} mtime changed, needs refresh; the cache is stale"
    )


def _residency_governor_enter(ts: str, *, model: str = "WAI-NSFW-illustrious-SDXL") -> str:
    """PopGovernorRegistry: the whole-card residency spell opening (the hold's ENTER boundary)."""
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.scheduling.pop_governor_registry:_default_log:200 - "
        f"Pop governor ENTER: whole_card_residency ({model} holds the card (establishing)); expected ~45s"
    )


def _residency_governor_exit(ts: str) -> str:
    """PopGovernorRegistry: the whole-card residency spell closing (the hold's EXIT boundary)."""
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.scheduling.pop_governor_registry:_default_log:200 - "
        "Pop governor EXIT: whole_card_residency after 04m00s (1x this session, 04m00s total)"
    )


def _full_queue_frozen(
    ts: str,
    *,
    frozen_seconds: int = 120,
    waiting: int = 4,
    model: str = "Nova Anime XL",
    blocker: str | None = None,
) -> str:
    """process_manager._full_queue_frozen_line: the local queue full and motionless (the total-stall signal)."""
    blocker_text = f" The scheduler names the block as: {blocker}." if blocker else ""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.process_manager:_check_full_queue_liveness:5181 - "
        f"Pop liveness: the local job queue has been full and not draining for {frozen_seconds}s "
        f"({waiting} accepted job(s) waiting, head model '{model}'), with nothing dispatched and nothing "
        "completed in that time. A full queue holds pops back legitimately only while it moves, so the worker "
        f"is serving nothing.{blocker_text}"
    )


_FLUX = "Flux.1-Schnell fp8 (Compact)"
"""The heavy model used as the whole-card residency's claimant in the pop-claim fixtures."""


def _pop_claim_engaged(ts: str, *, model: str = _FLUX, max_hold: int = 180) -> str:
    """inference_scheduler._disclose_pop_claim_edge: a residency taking the worker's pop offer."""
    return (
        f"2026-06-25 {ts} | INFO | horde_worker_regen.process_management.scheduling.inference_scheduler:_disclose_pop_claim_edge:3012 - "
        f"Whole-card pop claim engaged for {model}: advertising that model alone while it holds the card, for "
        f"at most {max_hold}s."
    )


def _pop_claim_released(ts: str, *, model: str = _FLUX, release: str = "the maximum hold elapsed") -> str:
    """inference_scheduler._disclose_pop_claim_edge: the claim ending, naming which of its ends fired."""
    return (
        f"2026-06-25 {ts} | INFO | horde_worker_regen.process_management.scheduling.inference_scheduler:_disclose_pop_claim_edge:3027 - "
        f"Whole-card pop claim released for {model}: {release}; advertising the full pool again."
    )


_DISPATCH_GATE_REASON = (
    "its model is resident and idle on process 1, but the concurrency cap is reached (in_progress=1, cap=1)"
)
_DISPATCH_BUG_REASON = (
    "its model is resident and idle on process 1 but dispatch was withheld with no matching gate; this is a "
    "scheduler stall worth reporting"
)
# The dispatch residency-reconciliation attribution (inference_scheduler._classify_dispatch_stall): the head
# is resident and idle but the dispatch gate is holding it while it evicts idle VRAM so the head's on-device
# materialisation fits. A benign, self-clearing swap-churn wait, not the gate-less scheduler-bug stall.
_DISPATCH_RECONCILE_REASON = (
    "its model is resident and idle on process 1, but dispatch is held to reconcile residency (evicting idle "
    "VRAM): its materialisation would over-commit the card until an idle resident is evicted, and it "
    "dispatches once that eviction frees room"
)
# The same attribution for a hold whose latest pass left no remedy on its card, as the classifier words it from
# the hold ledger's remedy (HoldRemedy.NONE): nothing is being freed there.
_DISPATCH_RECONCILE_NO_REMEDY_REASON = (
    "its model is resident and idle on process 1, but dispatch is held to reconcile residency: its "
    "materialisation would over-commit the card, and the residency gate is holding the head with no remedy left "
    "on this card"
)
_DISPATCH_REROUTE_LINE = (
    "Rerouting Flux.1-Schnell fp8 (Compact) job ac53cbde off device 1: candidate exceeds this card's achievable "
    "ceiling; no reclaim on this card can seat it (candidate 14573 MB against an achievable ceiling of 14061 MB "
    "(total 16275 - noise 814 - foreign floor 1400); candidate 14573 MB vs available (device-free 13521 - "
    "reservations 0 - noise 814) = 12707 MB: does NOT fit). Another card can seat it, so process 1's copy is "
    "unloaded from RAM and the job is placed again by preload."
)
# The post-processing co-residency defer attribution (inference_scheduler._classify_dispatch_stall): the head
# is resident and idle but an in-flight post-processing chain's committed VRAM and this job's sampling peak
# cannot share the card, so dispatch is held until the chain finishes. A real named head-park (worth seeing as
# a warning), not the gate-less scheduler-bug stall.
_DISPATCH_POST_PROCESSING_REASON = (
    "its model is resident and idle on process 1, but dispatch is held while an in-flight post-processing "
    "chain finishes: the chain's committed VRAM and this job's sampling peak cannot share the card, and it "
    "dispatches once the chain releases the device"
)
# The whole-card residency convergence attribution (inference_scheduler._diagnose_dispatch_stall): the head is
# resident and idle, but an idle sibling holding a still-queued model was not torn down by the convergence.
_DISPATCH_WHOLE_CARD_REASON = (
    "its model is resident and idle on process 4, but the whole-card residency stuck: cannot reach sole "
    "residency because process 3 holds queued model 'CyberRealistic Pony'; the convergence teardown should "
    "have stopped that idle sibling (only the head's holder is spared), so the shrink has not collapsed the "
    "pool and the head never dispatches"
)
# The non-head whole-card residency attribution (inference_scheduler._diagnose_dispatch_stall): the head's
# model is not resident because a residency is held for a different, deeper-queue model that reserved the card.
_DISPATCH_NONHEAD_REASON = (
    "its model is not resident because a whole-card residency is held for non-head model "
    "'Flux.1-Schnell fp8 (Compact)'; the card is reserved for that model and its siblings were torn down, so "
    "this head cannot load until that residency restores"
)


class TestSafetyStageStall:
    """The downstream safety stall that strands jobs and (escalated) drives forced maintenance."""

    def test_lost_result_then_requeue_is_warning(self, tmp_path: Path) -> None:
        """A lost verdict that the watchdog re-checks (no drop) is a warning about the safety bottleneck."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _safety_lost_result("13:01:00.000"),
                _safety_requeue("13:01:46.000"),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "safety_stage_stall" in findings
        assert findings["safety_stage_stall"].severity is Severity.WARNING

    def test_unrecoverable_and_soft_pause_is_critical(self, tmp_path: Path) -> None:
        """A no-image fault plus a soft-pause is the safety pipeline failing and dropping jobs (critical)."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _safety_lost_result("13:01:00.000"),
                _safety_unrecoverable("13:02:30.000"),
                _safety_soft_pause("13:02:30.500"),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "safety_stage_stall" in findings
        assert findings["safety_stage_stall"].severity is Severity.CRITICAL
        assert findings["safety_stage_stall"].see_also is FindingKind.FORCED_MAINTENANCE

    def test_pure_backpressure_is_warning(self, tmp_path: Path) -> None:
        """Throttling intake to a slow safety stage (no orphan recovery) is the benign, lower-severity case."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _safety_backpressure("13:01:00.000"),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "safety_stage_stall" in findings
        assert findings["safety_stage_stall"].severity is Severity.WARNING

    def test_silent_without_safety_signals(self, tmp_path: Path) -> None:
        """A healthy session emits none of the safety-stall signals."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                "2026-06-25 13:00:10.000 | INFO | x:y:1 - Submitted generation abcd1234 for 50.00 kudos.",
            ],
        )
        assert "safety_stage_stall" not in _diagnose(tmp_path, bridge)


def _safety_job_id(index: int) -> str:
    """A stable synthetic job UUID for the nth safety check of a fixture."""
    return f"{index:08x}-0000-4000-8000-000000000000"


def _safety_checked_job(ts: str, *, job_id: str, seconds: float) -> str:
    """message_dispatcher._handle_safety_result: the parent's per-job safety line, with the check's duration."""
    return (
        f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.ipc.message_dispatcher:"
        f"_handle_safety_result:801 - Job {job_id} had 0 images censored and took {seconds} seconds to check safety"
    )


def _safety_cpu_fallback(
    ts: str,
    *,
    job_id: str,
    seconds: float = 5.73,
    stage: SafetyEvaluationStage = SafetyEvaluationStage.NSFW_CHECK,
    free_figure: str | None = "0 bytes",
) -> str:
    """safety_process._evaluate_images_on_cpu: a check that found the card full, in the safety process's log."""
    free = f"{free_figure} free" if free_figure else "free figure not stated"
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.workers.safety_process:"
        f"_evaluate_images_on_cpu:1020 - Safety job {job_id} ran out of device memory during {stage} ({free}). "
        f"The check was rerun on the CPU in {seconds:.2f} seconds and the process stays up."
    )


def _safety_weights_release_out_of_memory(ts: str) -> str:
    """safety_process.demote_safety_weights: the release after a demotion running out of device memory."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.workers.safety_process:"
        "demote_safety_weights:540 - Releasing the demoted safety weights ran out of device memory. CLIP is "
        "held in host RAM and the process stays up."
    )


def _safety_weights_promotion_out_of_memory(ts: str) -> str:
    """safety_process.promote_safety_weights: a promotion running out of device memory."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.workers.safety_process:"
        "promote_safety_weights:567 - Promoting the safety weights ran out of device memory. They stay demoted "
        "in host RAM and the process stays up."
    )


_SAFETY_GPU_CHECK_SECONDS = 0.11
"""What a fixture's safety check takes when it runs on the GPU."""


class TestSafetyCheckCpuFallback:
    """Safety checks on the GPU that found the card full and were rerun on the CPU in the same process."""

    @staticmethod
    def _bundle(
        reruns: list[tuple[SafetyEvaluationStage, float]],
        *,
        other_checks: int,
        parent_logs_checks: bool = True,
        extra_child_lines: tuple[str, ...] = (),
    ) -> tuple[str, dict[str, str]]:
        """Return the bridge log and the safety process's log of a session with these reruns.

        The reruns are a minute apart from 13:01:00 and the parent logs each rerun job a second later. The
        other checks all land in the session's first minute.
        """
        child = [
            _safety_cpu_fallback(
                f"13:{1 + index:02d}:00.000",
                job_id=_safety_job_id(1000 + index),
                seconds=seconds,
                stage=stage,
            )
            for index, (stage, seconds) in enumerate(reruns)
        ]
        checks: list[str] = []
        if parent_logs_checks:
            checks += [
                _safety_checked_job(
                    f"13:00:{10 + index % 50:02d}.{index // 50:03d}",
                    job_id=_safety_job_id(index),
                    seconds=_SAFETY_GPU_CHECK_SECONDS,
                )
                for index in range(other_checks)
            ]
            checks += [
                _safety_checked_job(
                    f"13:{1 + index:02d}:01.000",
                    job_id=_safety_job_id(1000 + index),
                    seconds=round(seconds + 0.2, 2),
                )
                for index, (_stage, seconds) in enumerate(reruns)
            ]
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                *sorted(checks),
                _session_line("13:59:30.000"),
            ],
        )
        return bridge, {"bridge_0.log": "\n".join([*child, *extra_child_lines])}

    def test_silent_without_a_rerun(self, tmp_path: Path) -> None:
        """A session whose safety checks all ran on the GPU has no such finding."""
        bridge, child_logs = self._bundle([], other_checks=20)
        child_logs["bridge_0.log"] = _session_line("13:05:00.000")

        assert "safety_check_cpu_fallback" not in _diagnose(tmp_path, bridge, child_logs)

    def test_a_few_reruns_are_a_note(self, tmp_path: Path) -> None:
        """Two reruns among hundreds of checks are the containment working, so nothing is asked of the reader."""
        reruns = [(SafetyEvaluationStage.NSFW_CHECK, 5.73), (SafetyEvaluationStage.NSFW_CHECK, 6.10)]
        bridge, child_logs = self._bundle(reruns, other_checks=200)

        finding = _diagnose(tmp_path, bridge, child_logs)["safety_check_cpu_fallback"]

        assert finding.severity is Severity.INFO
        assert finding.headline == (
            "2 of 202 safety checks found the card full and reran on the CPU, taking a median 5.9 seconds where "
            "others took 0.11."
        )
        assert finding.action == "No action needed."
        assert finding.evidence[0] == "reruns: 2 of 202 safety checks (1.0%), over 1 minute from 13:01:00 to 13:02:00"

    def test_many_reruns_are_reported_with_their_counts_and_split(self, tmp_path: Path) -> None:
        """Reruns that outweigh the session's other checks are worth a bundle, with the split by stage."""
        reruns = [
            (SafetyEvaluationStage.CLIP_STAGING, 5.0),
            *[(SafetyEvaluationStage.NSFW_CHECK, 6.0)] * 9,
            (SafetyEvaluationStage.CLIP_STAGING, 5.0),
            (SafetyEvaluationStage.AESTHETIC_SCORE, 9.1),
        ]
        bridge, child_logs = self._bundle(reruns, other_checks=288)

        finding = _diagnose(tmp_path, bridge, child_logs)["safety_check_cpu_fallback"]

        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "12 of 300 safety checks found the card full and reran on the CPU, taking a median 6.0 seconds where "
            "others took 0.11."
        )
        assert "`horde-log bundle`" in finding.action
        assert finding.see_also is FindingKind.SAFETY_STAGE_STALL
        assert finding.evidence[:4] == [
            "reruns: 12 of 300 safety checks (4.0%), over 11 minutes from 13:01:00 to 13:12:00",
            f"by stage: 2 during {SafetyEvaluationStage.CLIP_STAGING}, 9 during {SafetyEvaluationStage.NSFW_CHECK}, "
            f"1 during {SafetyEvaluationStage.AESTHETIC_SCORE}",
            "rerun time: median 6.00s, longest 9.10s, 73.1s in total against 31.7s for the other 288 checks",
            "safety weight moves that ran out of card memory: 0 releasing after a demotion, 0 promoting",
        ]
        first, longest = finding.evidence[4], finding.evidence[5]
        assert first.startswith("first: 13:01:00  bridge_0.log:")
        assert first.endswith(
            f"job 000003e8 during {SafetyEvaluationStage.CLIP_STAGING}, 0 bytes free, rerun in 5.00s"
        )
        assert longest.startswith("longest: 13:12:00  bridge_0.log:")
        assert longest.endswith("rerun in 9.10s")

    def test_many_cheap_reruns_stay_a_note(self, tmp_path: Path) -> None:
        """Reruns that cost less than the session's other checks are a note, however many there were."""
        reruns = [(SafetyEvaluationStage.NSFW_CHECK, 0.5)] * 4
        bridge, child_logs = self._bundle(reruns, other_checks=400)

        finding = _diagnose(tmp_path, bridge, child_logs)["safety_check_cpu_fallback"]

        assert finding.severity is Severity.INFO
        assert "2.0s in total against 44.0s for the other 400 checks" in finding.evidence[2]

    def test_two_costly_reruns_stay_a_note(self, tmp_path: Path) -> None:
        """Fewer reruns than the floor are not a pattern, however long they took."""
        reruns = [(SafetyEvaluationStage.NSFW_CHECK, 30.0)] * 2
        bridge, child_logs = self._bundle(reruns, other_checks=10)

        assert _diagnose(tmp_path, bridge, child_logs)["safety_check_cpu_fallback"].severity is Severity.INFO

    def test_a_capture_without_the_parents_check_lines_stays_a_note(self, tmp_path: Path) -> None:
        """With no check count to compare against, the headline gives the count alone and asks nothing."""
        reruns = [(SafetyEvaluationStage.NSFW_CHECK, 5.73)] * 4
        bridge, child_logs = self._bundle(reruns, other_checks=0, parent_logs_checks=False)

        finding = _diagnose(tmp_path, bridge, child_logs)["safety_check_cpu_fallback"]

        assert finding.severity is Severity.INFO
        assert finding.headline == (
            "Safety checks found the card full and reran on the CPU 4 times, taking a median 5.7 seconds."
        )
        assert finding.evidence[0].startswith("reruns: 4, over 3 minutes from 13:01:00 to 13:04:00.")

    def test_failed_weight_moves_are_counted_and_quoted(self, tmp_path: Path) -> None:
        """A release or a promotion that ran out of device memory is counted beside the reruns."""
        bridge, child_logs = self._bundle(
            [(SafetyEvaluationStage.NSFW_CHECK, 5.73)],
            other_checks=50,
            extra_child_lines=(
                _safety_weights_release_out_of_memory("13:20:00.000"),
                _safety_weights_promotion_out_of_memory("13:21:00.000"),
                _safety_weights_promotion_out_of_memory("13:22:00.000"),
            ),
        )

        finding = _diagnose(tmp_path, bridge, child_logs)["safety_check_cpu_fallback"]

        assert finding.headline == (
            "1 of 51 safety checks found the card full and reran on the CPU, taking 5.7 seconds where others took "
            "0.11."
        )
        assert finding.evidence[0] == "reruns: 1 of 51 safety checks (2.0%), at 13:01:00"
        assert (
            finding.evidence[3]
            == "safety weight moves that ran out of card memory: 1 releasing after a demotion, 2 promoting"
        )
        assert "Releasing the demoted safety weights ran out of device memory." in finding.evidence[5]
        assert "Promoting the safety weights ran out of device memory." in finding.evidence[6]

    def test_a_rerun_without_a_free_figure_is_read(self, tmp_path: Path) -> None:
        """The allocator does not always state what was free, and the line still counts."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _session_line("13:59:30.000"),
            ],
        )
        child = _safety_cpu_fallback("13:01:00.000", job_id=_safety_job_id(1), free_figure=None)

        finding = _diagnose(tmp_path, bridge, {"bridge_0.log": child})["safety_check_cpu_fallback"]

        assert finding.evidence[4].endswith("free figure not stated, rerun in 5.73s")


class TestWholeCardConvergenceWedge:
    """The whole-card residency that cannot collapse to sole residency because a queued-model sibling is pinned."""

    def test_queued_model_sibling_pins_teardown_is_critical(self, tmp_path: Path) -> None:
        """A pre-staged head parked by a queued-model sibling is the convergence deadlock (critical)."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall(
                    "13:01:00.000", reason=_DISPATCH_WHOLE_CARD_REASON, model="Flux.1-Schnell fp8 (Compact)"
                ),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "whole_card_convergence_wedge" in findings
        assert findings["whole_card_convergence_wedge"].severity is Severity.CRITICAL
        assert findings["whole_card_convergence_wedge"].see_also is FindingKind.HEAD_DISPATCH_STALL

    def test_wedge_line_does_not_also_fire_generic_dispatch_warning(self, tmp_path: Path) -> None:
        """The wedge owns its line: head_dispatch_stall must not double-report it as a generic warning."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall(
                    "13:01:00.000", reason=_DISPATCH_WHOLE_CARD_REASON, model="Flux.1-Schnell fp8 (Compact)"
                ),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "whole_card_convergence_wedge" in findings
        assert "head_dispatch_stall" not in findings


class TestWholeCardNonHeadResidencyStarvation:
    """A whole-card residency held for a non-head model that starves the actual head of the queue."""

    def test_starvation_with_soft_reset_is_critical(self, tmp_path: Path) -> None:
        """A head parked behind a non-head residency that escalates to a soft reset is the wedge (critical)."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _queue_deadlock("13:00:50.000"),
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _soft_reset("13:01:30.000"),
                _give_up("13:01:35.000", jobs=3),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "whole_card_nonhead_residency_starvation" in findings
        finding = findings["whole_card_nonhead_residency_starvation"]
        assert finding.severity is Severity.CRITICAL
        assert finding.see_also is FindingKind.SCHEDULER_STARVATION_WEDGE
        assert "processes were rebuilt and 3 jobs dropped" in finding.headline

    def test_a_soft_reset_after_a_stall_that_cleared_is_not_claimed(self, tmp_path: Path) -> None:
        """A rebuild that ended a stall without a non-head hold in it is not this finding's consequence.

        The hold clears and the queue moves on. Minutes later a different stall opens with a deadlock and ends
        in a soft reset, with no non-head hold inside it.
        """
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _dispatch_line("13:01:20.000", job_id="4006e936"),
                _queue_deadlock("13:05:00.000"),
                _soft_reset("13:06:30.000"),
                _give_up("13:06:35.000", jobs=2),
                _dispatch_stall("13:10:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
            ],
        )
        finding = _diagnose(tmp_path, bridge)["whole_card_nonhead_residency_starvation"]
        assert finding.severity is Severity.WARNING
        assert "rebuilt" not in finding.headline
        assert "dropped" not in finding.headline
        assert any(
            "these holds did not fall inside any stall that a rebuild ended" in line for line in finding.evidence
        )
        assert all("Save-our-ship soft reset" not in line for line in finding.evidence)

    def test_a_soft_reset_with_no_stall_opening_is_not_claimed(self, tmp_path: Path) -> None:
        """A rebuild with no deadlock or wedge line since the queue last moved did not end a stall."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _soft_reset("13:01:30.000"),
            ],
        )
        finding = _diagnose(tmp_path, bridge)["whole_card_nonhead_residency_starvation"]
        assert finding.severity is Severity.WARNING
        assert "rebuilt" not in finding.headline

    def test_starvation_without_escalation_is_warning(self, tmp_path: Path) -> None:
        """A non-head residency stall that did not escalate to a soft reset or drops is the lower-severity case."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "whole_card_nonhead_residency_starvation" in findings
        assert findings["whole_card_nonhead_residency_starvation"].severity is Severity.WARNING

    def test_line_does_not_also_fire_generic_dispatch_warning(self, tmp_path: Path) -> None:
        """The non-head residency owns its line: head_dispatch_stall must not double-report it as a warning."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "whole_card_nonhead_residency_starvation" in findings
        assert "head_dispatch_stall" not in findings


class TestWholeCardResidencyChurn:
    """Repeated whole-card reservations in a session: the over-eager-reservation signature."""

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_repeated_reservations_are_flagged_as_churn(self, tmp_path: Path) -> None:
        """Three reservations in a session is churn, surfaced as a warning when it did not escalate."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _whole_card_reserve("07:54:50.000"),
                _whole_card_reserve("07:55:45.000", model="CyberRealistic Pony"),
                _whole_card_reserve("07:57:46.000"),
            ),
        )
        assert "whole_card_residency_churn" in findings
        assert findings["whole_card_residency_churn"].severity is Severity.WARNING

    def test_churn_with_soft_reset_is_critical(self, tmp_path: Path) -> None:
        """Reservation churn that escalated to a soft reset is the wedge-feeding case (critical)."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _whole_card_reserve("07:54:50.000"),
                _whole_card_reserve("07:55:45.000"),
                _whole_card_reserve("07:57:46.000"),
                _soft_reset("07:59:45.000"),
            ),
        )
        assert findings["whole_card_residency_churn"].severity is Severity.CRITICAL

    def test_a_single_reservation_is_not_churn(self, tmp_path: Path) -> None:
        """One deliberate reservation is normal and must not fire (only sustained cycling does)."""
        findings = _diagnose(tmp_path, self._bridge(_whole_card_reserve("07:54:50.000")))
        assert "whole_card_residency_churn" not in findings

    def test_the_claims_own_figures_are_reported(self, tmp_path: Path) -> None:
        """The finding quotes the process-count arithmetic and free-VRAM the reservation line carries."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _whole_card_reserve("07:54:50.000", current=4, after=3, target=3, free_mb=9443),
                _whole_card_reserve("07:55:45.000", current=4, after=3, target=3, free_mb=10500),
                _whole_card_reserve("07:57:46.000", current=4, after=3, target=3, free_mb=11000),
            ),
        )
        verdict = " ".join(findings["whole_card_residency_churn"].evidence)
        assert "4 -> 3" in verdict, "the live/after process counts must be reported"
        assert "9443" in verdict and "11000" in verdict, "the device_free_vram range must be reported"

    def test_a_target_at_or_above_the_live_count_is_the_headline(self, tmp_path: Path) -> None:
        """A claim whose target never reduced the pool is structurally incoherent, and leads the verdict."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _whole_card_reserve("07:54:50.000", current=2, after=2, total=2, target=21),
                _whole_card_reserve("07:55:45.000", current=2, after=2, total=2, target=21),
                _whole_card_reserve("07:57:46.000", current=2, after=2, total=2, target=21),
            ),
        )
        finding = findings["whole_card_residency_churn"]
        figures = " ".join(finding.evidence)
        assert "so it stopped none" in figures, figures
        assert "target 21" in figures
        assert "unmeasured marginal" not in finding.action, (
            "an incoherent claim must not be blamed on an unmeasured per-context marginal"
        )
        assert "already met" in finding.action

    def test_a_measured_marginal_suppresses_the_unmeasured_remediation(self, tmp_path: Path) -> None:
        """With ``src=probe`` in the forecast, the per-context marginal is measured, so that fix is wrong."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _stream_forecast("07:54:49.000", source="probe", marginal_mb=276),
                _whole_card_reserve("07:54:50.000"),
                _whole_card_reserve("07:55:45.000"),
                _whole_card_reserve("07:57:46.000"),
            ),
        )
        finding = findings["whole_card_residency_churn"]
        assert "unmeasured marginal" not in finding.headline
        assert "need it on this card" in finding.action
        assert "276MB" in " ".join(finding.evidence), "the measured marginal must be quoted"
        assert "1450" in " ".join(finding.evidence), "the unreclaimable charge behind the reduction must be quoted"

    def test_a_seeded_marginal_keeps_the_unmeasured_remediation(self, tmp_path: Path) -> None:
        """Only a seeded source means nothing was measured, which is when that remediation is true."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _stream_forecast("07:54:49.000", source="seeded"),
                _whole_card_reserve("07:54:50.000"),
                _whole_card_reserve("07:55:45.000"),
                _whole_card_reserve("07:57:46.000"),
            ),
        )
        assert "guessed figure" in findings["whole_card_residency_churn"].action


_GIVEN_UP_JOB = "34ce8495-7820-4af5-9723-b411698ff27f"
_SLOT_FAULT_JOB = "597d4471-b223-4383-b874-86c6a1549594"
_SAFETY_FAULT_JOB = "ebc711be-20b4-4dac-bdab-5b005fdf6c11"
_STAGE_FAULT_JOB = "3217e6c9-30f3-4520-a810-672132a362cc"
_POST_PROCESSING_AGED_OUT_JOB = "7d09b462-b6d4-4431-b003-4bd84c8a4c82"


def _post_processing_aged_out(ts: str, *, job_id: str, waited: int = 90) -> str:
    """post_process_orchestrator._age_out_unfittable: a finished job's post-processing never fitted its card."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.workers.post_process_orchestrator:"
        f"_age_out_unfittable:873 - Post-processing for job {job_id} could not be admitted within {waited}s; "
        "faulting it."
    )


class TestFaultedJobCensus:
    """Every job the worker reported faulted, with the cause read off the lines around it."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_no_faults_produces_no_finding(self, tmp_path: Path) -> None:
        """A clean session must not have a census."""
        assert "faulted_job_census" not in _diagnose(tmp_path, self._bridge())

    def test_every_faulted_job_is_enumerated_with_its_model(self, tmp_path: Path) -> None:
        """Each fault is one census entry, named by job id and the model it was popped for."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _popped_job("07:51:00.000", job_id=_GIVEN_UP_JOB, model="WAI-NSFW-illustrious-SDXL"),
                _give_up("07:58:00.000", jobs=3),
                _fault_report("07:58:00.500", job_id=_GIVEN_UP_JOB),
            ),
        )
        finding = findings["faulted_job_census"]
        assert "1 job failed" in finding.headline
        assert any(_GIVEN_UP_JOB[:8] in line for line in finding.evidence)
        assert any("WAI-NSFW-illustrious-SDXL" in line for line in finding.evidence)

    def test_causes_are_classified_and_counted(self, tmp_path: Path) -> None:
        """The distinct causes and their counts are the census's headline breakdown."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _give_up("07:58:00.000", jobs=3),
                _fault_report("07:58:00.500", job_id=_GIVEN_UP_JOB),
                _safety_unrecoverable("07:59:00.000", job_id=_SAFETY_FAULT_JOB),
                _fault_report("07:59:01.000", job_id=_SAFETY_FAULT_JOB),
                _faulted_on_process("08:00:00.000", job_id=_SLOT_FAULT_JOB),
                _fault_report("08:01:01.000", job_id=_STAGE_FAULT_JOB),
            ),
            {"bridge_5.log": _sample_stage_fault("08:01:00.000", job_id=_STAGE_FAULT_JOB)},
        )
        finding = findings["faulted_job_census"]
        assert "4 jobs failed" in finding.headline
        for cause in (
            "dropped when the worker gave up on its queue",
            "the safety check could not be completed",
            "a stage of the split pipeline failed (disaggregation)",
            "fault in the image process",
        ):
            assert cause in finding.evidence[0], f"{cause} missing from {finding.evidence[0]}"

    def test_a_malformed_pop_is_attributed_not_left_unexplained(self, tmp_path: Path) -> None:
        """A job popped with no model name is unservable at the boundary, so it is named, not bucketed."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _empty_model_pop("07:51:00.000", job_id=_GIVEN_UP_JOB),
                _fault_report("07:51:05.000", job_id=_GIVEN_UP_JOB),
            ),
        )
        finding = findings["faulted_job_census"]
        assert "job offer with no model name" in finding.evidence[0]
        assert "other" not in finding.evidence[0]

    def test_a_requeued_attempt_is_not_a_faulted_job(self, tmp_path: Path) -> None:
        """A slot fault handed back for a retry did not cost the horde a job, so it is not in the census."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _faulted_on_process("08:00:00.000", job_id=_SLOT_FAULT_JOB, requeued=True),
                _fault_report("08:01:00.000", job_id=_GIVEN_UP_JOB),
            ),
        )
        finding = findings["faulted_job_census"]
        assert "1 job failed" in finding.headline
        assert all(_SLOT_FAULT_JOB[:8] not in line for line in finding.evidence)

    def test_a_job_is_counted_once_across_both_fault_surfaces(self, tmp_path: Path) -> None:
        """A slot fault that is later reported to the horde is one faulted job, not two."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _faulted_on_process("08:00:00.000", job_id=_SLOT_FAULT_JOB),
                _fault_report("08:00:02.000", job_id=_SLOT_FAULT_JOB),
            ),
        )
        assert "1 job failed" in findings["faulted_job_census"].headline

    @pytest.mark.parametrize("waited", [90, 91, 247])
    def test_a_post_processing_age_out_has_its_own_cause(self, tmp_path: Path, waited: int) -> None:
        """A job failed because post-processing never fitted its card gets its own cause, whatever the wait was."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _post_processing_aged_out("07:49:51.370", job_id=_POST_PROCESSING_AGED_OUT_JOB, waited=waited),
                _fault_report("07:49:52.414", job_id=_POST_PROCESSING_AGED_OUT_JOB),
            ),
        )
        finding = findings["faulted_job_census"]
        assert "post-processing had no room on its card for the whole wait" in finding.evidence[0]
        assert "other" not in finding.evidence[0]


class TestPopLivenessFullQueue:
    """The worker's most complete stall: a full local queue that stopped moving entirely."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_a_frozen_full_queue_is_high_severity(self, tmp_path: Path) -> None:
        """One frozen-queue disclosure is enough: nothing was dispatched and nothing completed."""
        findings = _diagnose(tmp_path, self._bridge(_full_queue_frozen("07:52:00.000")))
        finding = findings["pop_liveness_full_queue"]
        assert finding.severity is Severity.CRITICAL
        assert "Nova Anime XL" in finding.headline
        assert "120 seconds" in finding.headline

    def test_a_concurrent_residency_hold_is_named(self, tmp_path: Path) -> None:
        """A whole-card residency governor spell open across the freeze is the correlation that explains it."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _residency_governor_enter("07:51:00.000"),
                _full_queue_frozen("07:52:00.000", blocker=_DISPATCH_NONHEAD_REASON),
                _residency_governor_exit("07:55:00.000"),
            ),
        )
        verdict = " ".join(findings["pop_liveness_full_queue"].evidence)
        assert "reserved for" in verdict, "the residency holding the card over the freeze must be named"

    def test_no_open_residency_spell_is_not_correlated(self, tmp_path: Path) -> None:
        """A spell that closed before the freeze is not what is holding the queue, so it is not claimed to be."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _residency_governor_enter("07:50:10.000"),
                _residency_governor_exit("07:50:40.000"),
                _full_queue_frozen("07:52:00.000"),
            ),
        )
        assert "whole-card residency" not in findings["pop_liveness_full_queue"].headline

    def test_a_healthy_session_does_not_fire(self, tmp_path: Path) -> None:
        """No frozen-queue disclosure, no finding."""
        assert "pop_liveness_full_queue" not in _diagnose(tmp_path, self._bridge())


class TestModelReferenceSampleFault:
    """A model-reference cache refresh landing under an in-flight sample stage."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_the_child_fault_signature_fires(self, tmp_path: Path) -> None:
        """The fault is in a slot log, so the detector must read the child records, not just the parent."""
        findings = _diagnose(
            tmp_path,
            self._bridge("2026-06-25 07:59:00.000 | INFO | x:y:1 - working"),
            {"bridge_5.log": _sample_stage_fault("07:55:00.000", job_id=_STAGE_FAULT_JOB)},
        )
        finding = findings["model_reference_sample_fault"]
        assert finding.severity is Severity.WARNING
        assert _STAGE_FAULT_JOB[:8] in finding.headline or any(
            _STAGE_FAULT_JOB[:8] in line for line in finding.evidence
        )
        assert "refreshed while the job ran" in finding.action

    def test_a_concurrent_stale_cache_is_reported(self, tmp_path: Path) -> None:
        """The staleness lines around the fault are what attribute it to a refresh, so they are counted."""
        findings = _diagnose(
            tmp_path,
            self._bridge("2026-06-25 07:59:00.000 | INFO | x:y:1 - working"),
            {
                "bridge_5.log": "\n".join(
                    [
                        _model_reference_stale("07:54:59.000"),
                        _sample_stage_fault("07:55:00.000", job_id=_STAGE_FAULT_JOB),
                    ],
                ),
            },
        )
        assert "stale" in " ".join(findings["model_reference_sample_fault"].evidence)

    def test_an_unrelated_stage_fault_does_not_fire(self, tmp_path: Path) -> None:
        """Only the model-reference signature counts; other sample-stage faults have their own causes."""
        findings = _diagnose(
            tmp_path,
            self._bridge("2026-06-25 07:59:00.000 | INFO | x:y:1 - working"),
            {
                "bridge_5.log": _sample_stage_fault(
                    "07:55:00.000",
                    job_id=_STAGE_FAULT_JOB,
                    error="model_loader (HordeCheckpointLoader): ValueError: too many values to unpack",
                ),
            },
        )
        assert "model_reference_sample_fault" not in findings


class TestWholeCardPopClaim:
    """The claim's engage/release edges: the episodes, and a cap-ended claim squeezing a mixed queue."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        """A single-session bridge log opened by the startup boundary."""
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_episodes_are_summarised_with_their_ends(self, tmp_path: Path) -> None:
        """The informational rollup names the claimed model, how long it held, and how the claim ended."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _pop_claim_engaged("07:51:00.000"),
                _pop_claim_released("07:53:00.000", release="the horde had no further work for it"),
            ),
        )
        finding = findings["whole_card_pop_claim_episodes"]
        assert finding.severity is Severity.INFO
        assert _FLUX in " ".join(finding.evidence)
        assert "no further work" in " ".join(finding.evidence)
        assert "120s" in " ".join(finding.evidence)

    def test_a_claim_still_standing_at_the_end_is_reported(self, tmp_path: Path) -> None:
        """A session that ended inside a claim still says the offer was narrowed and by what."""
        findings = _diagnose(tmp_path, self._bridge(_pop_claim_engaged("07:51:00.000")))
        assert "still in force at the session end" in " ".join(findings["whole_card_pop_claim_episodes"].evidence)

    def test_no_claim_lines_report_nothing(self, tmp_path: Path) -> None:
        """A worker whose residencies never claim the offer produces no episode finding at all."""
        findings = _diagnose(tmp_path, self._bridge(_whole_card_reserve("07:54:50.000")))
        assert "whole_card_pop_claim_episodes" not in findings

    def test_repeated_cap_ends_with_foreign_heads_parked_is_a_warning(self, tmp_path: Path) -> None:
        """Claims run to their cap while another model's head waits: the monopoly squeezing a mixed queue."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _pop_claim_engaged("07:51:00.000"),
                _dispatch_stall("07:52:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _pop_claim_released("07:54:00.000", release="the maximum hold elapsed"),
                _pop_claim_engaged("07:55:00.000"),
                _dispatch_stall("07:56:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _pop_claim_released("07:58:00.000", release="the maximum hold elapsed"),
            ),
        )
        finding = findings["whole_card_pop_claim_monopoly"]
        assert finding.severity is Severity.WARNING
        assert "Juggernaut XL" in " ".join(finding.evidence)
        assert finding.see_also is FindingKind.WHOLE_CARD_POP_CLAIM_EPISODES

    def test_cap_ends_with_nothing_else_queued_are_not_a_monopoly(self, tmp_path: Path) -> None:
        """A worker serving only the claimed model rides its cap without squeezing anything."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _pop_claim_engaged("07:51:00.000"),
                _pop_claim_released("07:54:00.000", release="the maximum hold elapsed"),
                _pop_claim_engaged("07:55:00.000"),
                _pop_claim_released("07:58:00.000", release="the maximum hold elapsed"),
            ),
        )
        assert "whole_card_pop_claim_monopoly" not in findings

    def test_claims_that_release_themselves_are_not_a_monopoly(self, tmp_path: Path) -> None:
        """Ending on the empty-pop evidence is the claim giving the intake back on its own."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _pop_claim_engaged("07:51:00.000"),
                _dispatch_stall("07:52:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _pop_claim_released("07:54:00.000", release="the horde had no further work for it"),
                _pop_claim_engaged("07:55:00.000"),
                _dispatch_stall("07:56:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
                _pop_claim_released("07:58:00.000", release="the residency released"),
            ),
        )
        assert "whole_card_pop_claim_monopoly" not in findings


class TestHeadDispatchStall:
    """The scheduler naming why a head-of-queue job is parked, and flagging the gate-less anomaly."""

    def test_no_matching_gate_is_critical(self, tmp_path: Path) -> None:
        """A resident, idle-process head with no blocking gate that still does not dispatch is critical."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_BUG_REASON),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "head_dispatch_stall" in findings
        assert findings["head_dispatch_stall"].severity is Severity.CRITICAL
        assert findings["head_dispatch_stall"].see_also is FindingKind.SCHEDULER_STARVATION_WEDGE

    def test_known_gate_is_warning(self, tmp_path: Path) -> None:
        """A head parked by a named gate (concurrency cap) is a throughput warning, not a wedge."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_GATE_REASON),
                _dispatch_stall("13:01:40.000", reason=_DISPATCH_GATE_REASON),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "head_dispatch_stall" in findings
        assert findings["head_dispatch_stall"].severity is Severity.WARNING

    def test_ram_pressure_is_named_inside_the_stall_window(self, tmp_path: Path) -> None:
        """RAM-backed waits point at host memory instead of suggesting a wider concurrency cap."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | x:y:1 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_GATE_REASON),
                "2026-06-25 13:01:20.000 | INFO | x:y:1 - Host RAM pop hold engaged: available 8000 MB "
                "above danger floor 6343 MB, soft hold 8500 MB, preload 14500 MB, restore 32500 MB",
                _dispatch_stall("13:01:40.000", reason=_DISPATCH_GATE_REASON),
            ],
        )
        finding = _diagnose(tmp_path, bridge)["head_dispatch_stall"]
        assert "System RAM pressure" in finding.action
        assert "`max_threads`" not in finding.action

    def test_silent_without_stall(self, tmp_path: Path) -> None:
        """No dispatch-stall line means no finding."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                "2026-06-25 13:00:10.000 | INFO | x:y:1 - Starting inference for job 4006e936 on process 1",
            ],
        )
        assert "head_dispatch_stall" not in _diagnose(tmp_path, bridge)

    def test_post_processing_defer_is_a_warning_not_critical(self, tmp_path: Path) -> None:
        """A post-processing co-residency defer is a named gate: a parked-head warning, never the bug-critical.

        The PP-defer line names its gate, so it must not match the gate-less ``no matching gate`` bug phrase.
        It is kept as a named-gate warning (real head-parked time worth seeing), not excluded like the benign
        reconcile hold.
        """
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_POST_PROCESSING_REASON),
                _dispatch_stall("13:01:40.000", reason=_DISPATCH_POST_PROCESSING_REASON),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "head_dispatch_stall" in findings
        assert findings["head_dispatch_stall"].severity is Severity.WARNING

    def test_reconcile_hold_is_not_a_head_dispatch_stall(self, tmp_path: Path) -> None:
        """A residency-reconciliation hold must not masquerade as the gate-less scheduler-bug stall.

        The reconcile-hold line includes the wait reason. It is a benign swap-churn wait, so it must
        neither trip the CRITICAL ``no matching gate`` finding nor the generic parked-head warning.
        """
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_RECONCILE_REASON, parked=11),
                _dispatch_stall("13:01:40.000", reason=_DISPATCH_RECONCILE_REASON, parked=11),
            ],
        )
        assert "head_dispatch_stall" not in _diagnose(tmp_path, bridge)


class TestResidencyReconciliationHolds:
    """The dispatch residency-reconciliation gate holding a resident head while it evicts idle VRAM.

    This is a real GPU-uptime signal (swap-churn duty cost), not a scheduler bug: benign at low volume,
    worth a warning when the holds pile up (by rate or by the share of the session spent parked).
    """

    def _reconcile(self, ts: str, *, model: str = "AlbedoBase XL (SDXL)", parked: int = 11) -> str:
        return _dispatch_stall(ts, reason=_DISPATCH_RECONCILE_REASON, model=model, parked=parked)

    def test_low_volume_reconcile_holds_are_info(self, tmp_path: Path) -> None:
        """A handful of reconcile holds across a long session is a benign, informational swap-churn note."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                self._reconcile("13:10:00.000"),
                self._reconcile("13:30:00.000", model="CyberRealistic Pony"),
                self._reconcile("13:50:00.000"),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "residency_reconciliation_holds" in findings
        assert findings["residency_reconciliation_holds"].severity is Severity.INFO
        verdict = " ".join(findings["residency_reconciliation_holds"].evidence)
        assert "AlbedoBase XL (SDXL)" in verdict
        assert "CyberRealistic Pony" in verdict

    def test_high_rate_reconcile_holds_are_warning(self, tmp_path: Path) -> None:
        """Many reconcile holds per hour is a throughput-shaping swap-churn cost worth a warning."""
        lines = [f"2026-06-25 14:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}"]
        # 40 holds inside a ~20 minute window is ~120/hour, well past the rate threshold.
        for i in range(40):
            minute, second = divmod(i * 30, 60)
            lines.append(self._reconcile(f"14:{minute:02d}:{second:02d}.000"))
        findings = _diagnose(tmp_path, "\n".join(lines))
        assert "residency_reconciliation_holds" in findings
        assert findings["residency_reconciliation_holds"].severity is Severity.WARNING

    def test_high_parked_share_reconcile_holds_are_warning(self, tmp_path: Path) -> None:
        """Few holds, but each parked long enough that they dominate a share of the session, is a warning."""
        bridge = "\n".join(
            [
                f"2026-06-25 15:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                self._reconcile("15:02:00.000", parked=90),
                self._reconcile("15:04:00.000", parked=90),
                self._reconcile("15:06:00.000", parked=90),
                self._reconcile("15:08:00.000", parked=90),
                self._reconcile("15:10:00.000", parked=90),
            ],
        )
        findings = _diagnose(tmp_path, bridge)
        assert "residency_reconciliation_holds" in findings
        assert findings["residency_reconciliation_holds"].severity is Severity.WARNING

    def test_silent_without_reconcile_holds(self, tmp_path: Path) -> None:
        """A session with no reconcile-hold stall lines produces no finding."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _dispatch_stall("13:01:00.000", reason=_DISPATCH_GATE_REASON),
            ],
        )
        assert "residency_reconciliation_holds" not in _diagnose(tmp_path, bridge)

    def test_a_hold_with_no_remedy_is_a_warning_and_not_read_as_unloading(self, tmp_path: Path) -> None:
        """A hold that frees nothing on its card is not swap churn, so even one is a warning with its own headline."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                self._reconcile("13:10:00.000"),
                _dispatch_stall(
                    "13:20:00.000",
                    reason=_DISPATCH_RECONCILE_NO_REMEDY_REASON,
                    model="Flux.1-Schnell fp8 (Compact)",
                ),
                "2026-06-25 13:50:00.000 | INFO | x:y:1 - Submitted generation abcd1234 for 50.00 kudos.",
            ],
        )
        finding = _diagnose(tmp_path, bridge)["residency_reconciliation_holds"]
        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "The worker paused 2 times before the next job, and in 1 pause it had nothing left to free on the card."
        )
        assert "report it" in finding.action
        quoted = [line for line in finding.evidence if "Inference dispatch stalled" in line]
        assert [line.split()[0] for line in quoted] == ["13:20:00"], "the evidence quotes the hold that frees nothing"

    def test_reroutes_are_counted_in_the_evidence(self, tmp_path: Path) -> None:
        """A held job moved to another card is counted, so the reader sees the hold ended by a reroute."""
        bridge = "\n".join(
            [
                f"2026-06-25 13:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                self._reconcile("13:10:00.000"),
                f"2026-06-25 13:10:05.000 | WARNING | x:y:1 - {_DISPATCH_REROUTE_LINE}",
                "2026-06-25 13:50:00.000 | INFO | x:y:1 - Submitted generation abcd1234 for 50.00 kudos.",
            ],
        )
        finding = _diagnose(tmp_path, bridge)["residency_reconciliation_holds"]
        assert "A held job was moved to another card once." in finding.evidence


class TestPostProcessingVramStall:
    """A slot reaped silent in post-processing, plus the breaker advisory that escalates the session.

    The watchdog reap line is the base signal (a single one is an actionable warning); the breaker-trip
    advisory and any forced maintenance escalate it to critical. The detector must also fire on a
    breaker-only session, since the planner's unhostable-peak faults can trip the breaker with no watchdog
    stall line of their own.

    Bare co-occurrence of dedicated post-processing activity and child low-free-VRAM readings is no longer
    a warning on its own: the scheduler now admits sampling/post-processing co-residency when measured
    device truth affords it, so a tight-but-healthy overlap is an admitted operating mode. Such a case
    downgrades to an informational, audit-only finding unless a corroborating signal is present: a
    post-processing watchdog reap, WDDM demand-paging in the window, or a reading below the inference
    reserve (not merely low). Any of those keeps the warning semantics and text.
    """

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-06-28 16:53:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    @staticmethod
    def _stall(ts: str, *, slot: int = 3) -> str:
        """process_lifecycle._check_and_replace_process: the post-processing-stage watchdog reaping a slot."""
        return (
            f"2026-06-28 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:_check_and_replace_process:1618 - "
            f"HordeProcessInfo(process_id={slot}, last_process_state=HordeProcessState.INFERENCE_POST_PROCESSING, "
            f"loaded_horde_model_name=AAM XL AnimeMix) seems to be stuck post processing, replacing it"
        )

    @staticmethod
    def _breaker(ts: str) -> str:
        """process_manager._apply_post_processing_fault_breaker: the breaker tripping (operator advisory)."""
        return (
            f"2026-06-28 {ts} | WARNING | horde_worker_regen.process_management.process_manager:_apply_post_processing_fault_breaker:1090 - "
            "Post-processing fault breaker tripped: 5 post-processing over-commit fault(s) in the last 1800s "
            "(threshold 4). Disabling post-processing on this worker for the rest of the session."
        )

    def test_lone_stall_is_warning(self, tmp_path: Path) -> None:
        """A single watchdog reap with no escalation is an actionable warning."""
        findings = _diagnose(tmp_path, self._bridge(self._stall("16:53:42.000")))
        assert "post_processing_vram_stall" in findings
        assert findings["post_processing_vram_stall"].severity is Severity.WARNING

    def test_breaker_trip_escalates_to_critical(self, tmp_path: Path) -> None:
        """The breaker advisory escalates the stall finding to critical and is named in the verdict."""
        findings = _diagnose(tmp_path, self._bridge(self._stall("16:53:42.000"), self._breaker("16:55:00.000")))
        finding = findings["post_processing_vram_stall"]
        assert finding.severity is Severity.CRITICAL
        assert "comes back on its own" in finding.action

    def test_breaker_only_still_fires(self, tmp_path: Path) -> None:
        """The detector fires on a breaker-only session (the planner-fault path leaves no stall line)."""
        findings = _diagnose(tmp_path, self._bridge(self._breaker("16:55:00.000")))
        assert "post_processing_vram_stall" in findings
        assert findings["post_processing_vram_stall"].severity is Severity.CRITICAL

    def test_uncorroborated_co_residency_is_info(self, tmp_path: Path) -> None:
        """Dedicated post-processing plus a low readout, with nothing corroborating, is admitted co-residency.

        This is the live false-positive: post-processing active, a low child free-VRAM reading, but no
        watchdog reap, no WDDM paging, and nothing below the inference reserve. The scheduler admits this
        overlap deliberately, so the finding must downgrade to an informational, audit-only note rather than
        a warning, and its text must name it as admitted co-residency.
        """
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | INFO | horde_worker_regen.process_management.workers.post_process_process:_run_post_processing:190 - Post-processing job 9bccbf84",
                "2026-06-28 16:53:14.000 | WARNING | comfy.model_management:free_memory:1110 - Free VRAM: 316 MB (+5272 MB reclaimable torch cache; comfy sees 5588)",
            ],
        )
        bridge = self._bridge("2026-06-28 16:54:00.000 | INFO | x:y:1 - Session still active")
        findings = _diagnose(tmp_path, bridge, {"bridge_1.log": child})
        finding = findings["post_processing_vram_stall"]
        assert finding.severity is Severity.INFO
        assert "nothing stalled" in finding.headline
        assert "free VRAM was low" in finding.headline

    def test_owner_set_maintenance_does_not_escalate_co_residency(self, tmp_path: Path) -> None:
        """Maintenance the owner set is not a consequence of post-processing, so it adds nothing to the finding.

        The horde refuses a pop with the same line whoever set maintenance. Only a reason that cites dropped
        jobs makes maintenance an outcome of the worker's faults.
        """
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | INFO | horde_worker_regen.process_management.workers.post_process_process:_run_post_processing:190 - Post-processing job 9bccbf84",
                "2026-06-28 16:53:14.000 | WARNING | comfy.model_management:free_memory:1110 - Free VRAM: 316 MB (+5272 MB reclaimable torch cache; comfy sees 5588)",
            ],
        )
        bridge = self._bridge(
            "2026-06-28 16:53:30.000 | WARNING  | horde_worker_regen.process_management.jobs.job_popper:_handle_pop_error_response:475 - "
            "Failed to pop job (Maintenance Mode): message='This worker has been put into maintenance mode by its owner' "
            "object_data=None rc='WorkerMaintenance'",
        )
        finding = _diagnose(tmp_path, bridge, {"bridge_1.log": child})["post_processing_vram_stall"]
        assert finding.severity is Severity.INFO
        assert "maintenance" not in finding.headline

    def test_wddm_paging_corroborates_warning(self, tmp_path: Path) -> None:
        """A WDDM demand-paging verdict in the window corroborates the overlap and keeps the warning."""
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | INFO | horde_worker_regen.process_management.workers.post_process_process:_run_post_processing:190 - Post-processing job 9bccbf84",
                "2026-06-28 16:53:14.000 | WARNING | comfy.model_management:free_memory:1110 - Free VRAM: 316 MB (+5272 MB reclaimable torch cache; comfy sees 5588)",
            ],
        )
        bridge = self._bridge(self._wddm_paging("16:53:20.000"))
        finding = _diagnose(tmp_path, bridge, {"bridge_1.log": child})["post_processing_vram_stall"]
        assert finding.severity is Severity.WARNING

    def test_no_finding_without_post_processing_activity(self, tmp_path: Path) -> None:
        """Low child free-VRAM readings without any dedicated post-processing activity produce no finding."""
        child = "\n".join(
            [
                self._free_vram_readout("16:53:13.000", free_mb=316),
                self._free_vram_readout("16:53:14.000", free_mb=800),
            ],
        )
        bridge = self._bridge("2026-06-28 16:54:00.000 | INFO | x:y:1 - Session still active")
        assert "post_processing_vram_stall" not in _diagnose(tmp_path, bridge, {"bridge_1.log": child})

    def test_empty_generation_field_is_not_dedicated_post_processing_activity(self, tmp_path: Path) -> None:
        """An inference request with an empty post-processing list does not prove downstream activity."""
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | DEBUG | inference_process:start_inference:1048 - "
                "{'width': 1024, 'height': 1024, 'post_processing': []}",
                self._reserve_warning("16:53:15.000"),
            ],
        )
        bridge = self._bridge(
            "2026-06-28 16:53:10.000 | INFO | x:y:1 - allow_post_processing: False | dedicated_post_processing: off",
            "2026-06-28 16:54:00.000 | INFO | x:y:1 - Session still active",
        )

        assert "post_processing_vram_stall" not in _diagnose(tmp_path, bridge, {"bridge_1.log": child})

    @staticmethod
    def _free_vram_readout(ts: str, *, free_mb: int) -> str:
        """The routine device-wide free-VRAM readout hordelib emits on every log_free_ram call (DEBUG)."""
        return (
            f"2026-06-28 {ts} | DEBUG | hordelib.comfy_horde:log_free_ram:600 - "
            f"Free VRAM: {free_mb} MB (+5272 MB reclaimable torch cache; comfy sees {free_mb + 5272}), "
            "Free RAM: 40000 MB"
        )

    @staticmethod
    def _wddm_paging(ts: str, *, pid: int = 1234, shared_mb: int = 640) -> str:
        """inference_scheduler.note_wddm_paging: the parent's WDDM demand-paging verdict (bridge WARNING)."""
        return (
            f"2026-06-28 {ts} | WARNING | horde_worker_regen.process_management.scheduling.inference_scheduler:note_wddm_paging:6964 - "
            f"WDDM demand-paging detected on worker processes (pid {pid}: {shared_mb}MB shared); the driver "
            "demoted their VRAM allocations to system memory. Denying model retention and reclaiming idle "
            "resident VRAM (newest idle resident first)."
        )

    @staticmethod
    def _reserve_warning(ts: str, *, free_mb: int = 316, reserve_mb: int = 2048) -> str:
        """The throttled, genuinely-alarming below-inference-reserve streaming warning (WARNING)."""
        return (
            f"2026-06-28 {ts} | WARNING | hordelib.comfy_horde:log_free_ram:624 - "
            f"Free VRAM {free_mb} MB is below the {reserve_mb} MB inference reserve: sampling activations will "
            "stream from host RAM and run several times slower (ComfyUI reports no offload, so the GPU driver's "
            "system-memory fallback is the likely cause)."
        )

    def test_benign_high_vram_readouts_do_not_count(self, tmp_path: Path) -> None:
        """Routine ~9.8GB-free readouts must not be counted as low-VRAM warnings (the miscount bug).

        Every log_free_ram readout includes the ``reclaimable torch cache`` note, so counting readouts flagged
        the whole session; only readings that are genuinely low should count. With dedicated activity but no
        genuinely-low reading, the overlap detector must stay silent.
        """
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | INFO | horde_worker_regen.process_management.workers.post_process_process:_run_post_processing:190 - Post-processing job 9bccbf84",
                self._free_vram_readout("16:53:13.000", free_mb=9800),
                self._free_vram_readout("16:53:14.000", free_mb=9820),
                self._free_vram_readout("16:53:15.000", free_mb=9790),
                self._free_vram_readout("16:53:16.000", free_mb=9805),
            ],
        )
        bridge = self._bridge("2026-06-28 16:54:00.000 | INFO | x:y:1 - Session still active")
        assert "post_processing_vram_stall" not in _diagnose(tmp_path, bridge, {"bridge_1.log": child})

    def test_low_vram_dips_counted_not_readouts(self, tmp_path: Path) -> None:
        """The summary reports the count of genuinely-low readings, not the flood of routine readouts.

        The low readings here are merely-low readouts (above the inference reserve), so nothing corroborates
        a stall and the finding is the audit-only informational note; the count must still be surfaced.
        """
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | INFO | horde_worker_regen.process_management.workers.post_process_process:_run_post_processing:190 - Post-processing job 9bccbf84",
                self._free_vram_readout("16:53:13.000", free_mb=9800),
                self._free_vram_readout("16:53:14.000", free_mb=9820),
                self._free_vram_readout("16:53:15.000", free_mb=9790),
                self._free_vram_readout("16:53:16.000", free_mb=316),
                self._free_vram_readout("16:53:17.000", free_mb=800),
            ],
        )
        bridge = self._bridge("2026-06-28 16:54:00.000 | INFO | x:y:1 - Session still active")
        finding = _diagnose(tmp_path, bridge, {"bridge_1.log": child})["post_processing_vram_stall"]
        assert finding.severity is Severity.INFO
        assert "low 2 times" in finding.headline

    def test_reserve_warning_is_alarming_and_counts(self, tmp_path: Path) -> None:
        """The below-inference-reserve streaming warning corroborates the overlap and keeps the warning."""
        child = "\n".join(
            [
                "2026-06-28 16:53:12.000 | INFO | horde_worker_regen.process_management.workers.post_process_process:_run_post_processing:190 - Post-processing job 9bccbf84",
                self._free_vram_readout("16:53:13.000", free_mb=9800),
                self._free_vram_readout("16:53:14.000", free_mb=9820),
                self._reserve_warning("16:53:15.000"),
            ],
        )
        bridge = self._bridge("2026-06-28 16:54:00.000 | INFO | x:y:1 - Session still active")
        finding = _diagnose(tmp_path, bridge, {"bridge_1.log": child})["post_processing_vram_stall"]
        assert finding.severity is Severity.WARNING
        assert "low once" in finding.headline

    def test_silent_without_signals(self, tmp_path: Path) -> None:
        """A crash-on-start recovery is not a post-processing stall, so the detector stays silent."""
        bridge = self._bridge(_recovery("16:53:31.000", 1, reason="inference process replaced (crashed or hung)"))
        assert "post_processing_vram_stall" not in _diagnose(tmp_path, bridge)


_ARBITER_WITHHELD_REASON = job_popper.POST_PROCESSING_OFFER_REASON_ARBITER


def _post_processing_offer(ts: str, before: str, *, withheld_reason: str | None = None) -> str:
    """job_popper._note_post_processing_offer: the pop offer's post-processing value changing."""
    after = "offered" if withheld_reason is None else f"withheld ({withheld_reason})"
    return (
        f"2026-06-28 {ts} | INFO     | horde_worker_regen.process_management.jobs.job_popper:_note_post_processing_offer:1663 - "
        f"Post-processing offer changed: {before} -> {after}"
    )


def _legacy_advertising(ts: str, *, withheld: bool) -> str:
    """process_manager._apply_post_processing_headroom_gate as worker 18.8.1 wrote it."""
    message = (
        "Withholding post-processing advertising: a driven card's measured free VRAM (3054MB) is below the ~3.5GB "
        "post-processing peak requirement, so a post-processing job would only fault at the lane."
        if withheld
        else "Re-advertising post-processing: a driven card's measured free VRAM (21242MB) held above the ~8.5GB "
        "open requirement (peak plus resident-shift margin) for the sustain window."
    )
    return (
        f"2026-06-28 {ts} | INFO     | horde_worker_regen.process_management.process_manager:"
        f"_apply_post_processing_headroom_gate:2769 - {message}"
    )


class TestPostProcessingOfferWithheld:
    """The pop offer's post-processing value rebuilt from its edge lines, current and legacy.

    Every session here starts at 16:53 and ends at 17:35, with a status line each minute as a live parent
    writes one, so the 41 minutes from a first edge at 16:54 are the observed span unless a test silences part.
    """

    _FINDING = "post_processing_offer_withheld"

    @staticmethod
    def _bridge(*lines: str, silent_minutes: range = range(0)) -> str:
        """The session's lines in time order, with a status line at half past each minute outside ``silent_minutes``.

        Minutes count from 16:53, so ``range(7, 27)`` silences 17:00 through 17:19.
        """
        session_start = datetime(2026, 6, 28, 16, 53)
        status = [
            f"{(session_start + timedelta(minutes=minute, seconds=30)):%Y-%m-%d %H:%M:%S}.000 | INFO | x:y:1 - Status"
            for minute in range(42)
            if minute not in silent_minutes
        ]
        body = sorted([*status, *lines, "2026-06-28 17:35:00.000 | INFO | x:y:1 - Session still active"])
        return "\n".join(
            [f"2026-06-28 16:53:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *body]
        )

    def test_current_lines_give_the_fraction_longest_stretch_and_reason(self, tmp_path: Path) -> None:
        """Thirty of 41 observed minutes off for the arbiter's reason is a warning naming that reason."""
        bridge = self._bridge(
            _post_processing_offer("16:54:00.000", "unset"),
            _post_processing_offer("16:55:00.000", "offered", withheld_reason=_ARBITER_WITHHELD_REASON),
            _post_processing_offer("17:25:00.000", "withheld"),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "Post-processing was off for 73 percent of the session, the longest stretch 30 minutes."
        )
        assert "Serve fewer models" in finding.action
        assert any(
            line.startswith("longest stretch began") and "16:55:00  bridge.log:" in line for line in finding.evidence
        )
        assert any(
            line.startswith("longest stretch ended") and "17:25:00  bridge.log:" in line for line in finding.evidence
        )
        assert "no card with room for the post-processing peak: turned off once, 30 min in total" in finding.evidence

    def test_legacy_lines_name_the_old_gate_and_advise_an_update(self, tmp_path: Path) -> None:
        """A worker up to 18.8.1 logged only its headroom gate, which reads as the same state change."""
        bridge = self._bridge(
            _legacy_advertising("16:54:00.000", withheld=False),
            _legacy_advertising("16:55:00.000", withheld=True),
            _legacy_advertising("17:25:00.000", withheld=False),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert finding.severity is Severity.WARNING
        assert "73 percent" in finding.headline
        assert "30 minutes" in finding.headline
        assert finding.action.startswith("Update the worker.")
        assert (
            "a dip in free VRAM, on a worker at 18.8.1 or older: turned off once, 30 min in total" in finding.evidence
        )

    def test_time_before_the_first_edge_is_not_counted(self, tmp_path: Path) -> None:
        """Twenty of 21 observed minutes off is 95 percent. Counting the 21 minutes before it would change that."""
        bridge = self._bridge(
            _post_processing_offer("17:14:00.000", "unset", withheld_reason=_ARBITER_WITHHELD_REASON),
            _post_processing_offer("17:34:00.000", "withheld"),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert "off for 95 percent" in finding.headline
        assert finding.evidence[0].endswith(
            "21 min were left out, because they came before the first logged change or while the log was silent."
        )

    def test_a_first_edge_that_states_the_offer_was_on_counts_the_time_before_it(self, tmp_path: Path) -> None:
        """Twenty minutes off after 21 on and before 1 on is 48 percent, with nothing left out."""
        bridge = self._bridge(
            _post_processing_offer("17:14:00.000", "offered", withheld_reason=_ARBITER_WITHHELD_REASON),
            _post_processing_offer("17:34:00.000", "withheld"),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert "off for 48 percent" in finding.headline
        assert finding.evidence[0].startswith("Off for 20 min and on for 22 min. 0 min were left out")

    def test_a_log_silence_before_a_first_edge_that_dates_the_start_is_left_out_once(self, tmp_path: Path) -> None:
        """Twenty silent minutes before the first edge count toward neither side, so 9 of 22 recorded minutes are off."""
        bridge = self._bridge(
            "2026-06-28 17:00:00.000 | INFO | x:y:1 - Last line before the silence",
            "2026-06-28 17:20:00.000 | INFO | x:y:1 - First line after the silence",
            _post_processing_offer("17:25:00.000", "offered", withheld_reason=_ARBITER_WITHHELD_REASON),
            _post_processing_offer("17:34:00.000", "withheld"),
            silent_minutes=range(7, 27),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert "off for 41 percent" in finding.headline
        assert finding.evidence[0].startswith("Off for 9 min and on for 13 min. 20 min were left out")

    def test_a_brief_withhold_at_the_start_of_a_capture_that_began_mid_run_does_not_fire(
        self,
        tmp_path: Path,
    ) -> None:
        """A rotated log opens on an offer that was on, so 20 seconds off is weighed against its minutes."""
        bridge = self._bridge(
            _post_processing_offer("16:57:00.000", "offered", withheld_reason=_ARBITER_WITHHELD_REASON),
            _post_processing_offer("16:57:20.000", "withheld"),
            "2026-06-28 16:57:25.000 | INFO | x:y:1 - Last line of the capture",
        )
        truncated = bridge[: bridge.index("Last line of the capture") + len("Last line of the capture")]
        assert self._FINDING not in _diagnose(tmp_path, truncated)

    def test_a_log_silence_inside_a_stretch_is_not_counted(self, tmp_path: Path) -> None:
        """Twenty silent minutes inside a stretch count toward neither side, so 10 of 21 recorded minutes are off.

        The stretch still opens and closes on its own edge lines.
        """
        bridge = self._bridge(
            _post_processing_offer("16:54:00.000", "unset"),
            _post_processing_offer("16:55:00.000", "offered", withheld_reason=_ARBITER_WITHHELD_REASON),
            "2026-06-28 17:00:00.000 | INFO | x:y:1 - Last line before the silence",
            "2026-06-28 17:20:00.000 | INFO | x:y:1 - First line after the silence",
            _post_processing_offer("17:25:00.000", "withheld"),
            silent_minutes=range(7, 27),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert finding.headline == (
            "Post-processing was off for 48 percent of the session, the longest stretch 10 minutes."
        )
        assert finding.evidence[0].startswith("Off for 10 min and on for 11 min. 21 min were left out")
        assert any(
            line.startswith("longest stretch began") and "16:55:00  bridge.log:" in line for line in finding.evidence
        )
        assert any(
            line.startswith("longest stretch ended") and "17:25:00  bridge.log:" in line for line in finding.evidence
        )

    def test_every_reason_fragment_tracks_one_popper_reason(self) -> None:
        """The detector's fragments and the popper's reason texts cannot drift apart unnoticed."""
        reasons = [
            job_popper.POST_PROCESSING_OFFER_REASON_CONFIG_OFF,
            job_popper.POST_PROCESSING_OFFER_REASON_CARD_OFF,
            job_popper.POST_PROCESSING_OFFER_REASON_BREAKER_PREFIX,
            job_popper.POST_PROCESSING_OFFER_REASON_ARBITER,
            job_popper.POST_PROCESSING_OFFER_REASON_LANE_PAUSED,
            job_popper.POST_PROCESSING_OFFER_REASON_MODELS_NOT_ON_DISK,
            job_popper.POST_PROCESSING_OFFER_REASON_JOBS_IN_HAND_SUFFIX,
        ]
        fragments = [fragment for fragment, _ in _OFFER_REASON_FRAGMENTS]
        for fragment in fragments:
            assert sum(fragment in reason for reason in reasons) == 1, fragment
        for reason in reasons:
            assert any(fragment in reason for fragment in fragments), reason

    def test_short_stretches_under_both_thresholds_emit_nothing(self, tmp_path: Path) -> None:
        """Two minutes off in 41 is under the share and the stretch thresholds."""
        bridge = self._bridge(
            _post_processing_offer("16:54:00.000", "unset"),
            _post_processing_offer(
                "16:55:00.000",
                "offered",
                withheld_reason=f"2{job_popper.POST_PROCESSING_OFFER_REASON_JOBS_IN_HAND_SUFFIX}",
            ),
            _post_processing_offer("16:57:00.000", "withheld"),
        )
        assert self._FINDING not in _diagnose(tmp_path, bridge)

    def test_a_session_with_no_edge_emits_nothing(self, tmp_path: Path) -> None:
        """With no edge the offer's state is unknown throughout, so nothing is claimed."""
        assert self._FINDING not in _diagnose(tmp_path, self._bridge())

    def test_off_for_most_of_the_session_is_critical(self, tmp_path: Path) -> None:
        """Forty of 41 observed minutes off, never restored, is critical and runs to the session end."""
        bridge = self._bridge(
            _post_processing_offer("16:54:00.000", "unset"),
            _post_processing_offer(
                "16:55:00.000", "offered", withheld_reason=job_popper.POST_PROCESSING_OFFER_REASON_LANE_PAUSED
            ),
        )
        finding = _diagnose(tmp_path, bridge)[self._FINDING]
        assert finding.severity is Severity.CRITICAL
        assert "98 percent" in finding.headline
        assert "paused post-processing to make room" in finding.action
        assert "longest stretch ran to the session end at 17:35:00" in finding.evidence


class TestPostProcessingDeferralStarvation:
    """The admission gate deferring the same job in a loop, with and without lane completions."""

    _JOB = "4e17ddbd-a9cc-494d-b668-8f6fcb6d08aa"

    def _defer(self, ts: str, job_id: str) -> str:
        return (
            f"2026-06-28 {ts} | WARNING | horde_worker_regen.process_management.workers."
            f"post_process_orchestrator:_has_post_processing_headroom:102 - Deferring post-processing for "
            f"job {job_id}: estimated peak 8533 MB plus reserve 2048 MB exceeds free VRAM after commitments "
            "(6675 MB available on card 0). No idle VRAM reclaim was available."
        )

    def _finished(self, ts: str, job_id: str) -> str:
        return (
            f"2026-06-28 {ts} | INFO | horde_worker_regen.process_management.ipc."
            f"message_dispatcher:_handle_post_process_result:803 - Post-processing finished for job "
            f"{job_id[:8]} in 2.12 seconds on process 1."
        )

    def _bridge(self, *lines: str) -> str:
        return "\n".join(
            [f"2026-06-28 16:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def _defer_storm(self, count: int, *, start_minute: int = 53) -> list[str]:
        return [self._defer(f"16:{start_minute + i // 60:02d}:{i % 60:02d}.000", self._JOB) for i in range(count)]

    def test_starved_lane_is_critical(self, tmp_path: Path) -> None:
        """A long same-job deferral storm with zero completions afterwards is the critical starvation."""
        findings = _diagnose(tmp_path, self._bridge(*self._defer_storm(40)))
        finding = findings["post_processing_deferral_starvation"]
        assert finding.severity is Severity.CRITICAL
        assert self._JOB in finding.headline
        assert "no post-processing finished" in finding.headline

    def test_storm_with_completions_is_a_warning(self, tmp_path: Path) -> None:
        """A deferral storm while other jobs still complete is head starvation, reported as a warning."""
        lines = self._defer_storm(40) + [self._finished("16:56:30.000", "1bef2bda-0000-0000-0000-000000000000")]
        findings = _diagnose(tmp_path, self._bridge(*lines))
        finding = findings["post_processing_deferral_starvation"]
        assert finding.severity is Severity.WARNING

    def test_transient_deferral_does_not_fire(self, tmp_path: Path) -> None:
        """A handful of deferrals (healthy backpressure across a VRAM spike) produces no finding."""
        lines = self._defer_storm(4) + [self._finished("16:53:30.000", self._JOB)]
        findings = _diagnose(tmp_path, self._bridge(*lines))
        assert "post_processing_deferral_starvation" not in findings


class TestSessionWindowBisect:
    """The binary-search session-window slice must equal the naive per-record filter for the same input."""

    @staticmethod
    def _record(timestamp: datetime | None) -> LogRecord:
        return LogRecord(
            timestamp=timestamp,
            level="INFO",
            name="child",
            function="loop",
            lineno=1,
            message="m",
            source_path=Path("bridge_0.log"),
            raw_lineno=1,
        )

    @staticmethod
    def _naive(records: list[LogRecord], start: datetime | None, end: datetime | None) -> list[LogRecord]:
        """The pre-bisect filter: exclude timestamp-less records and clamp inclusively to the open-ended window."""
        kept: list[LogRecord] = []
        for record in records:
            if record.timestamp is None:
                continue
            if start is not None and record.timestamp < start:
                continue
            if end is not None and record.timestamp > end:
                continue
            kept.append(record)
        return kept

    def test_bisect_matches_naive_across_windows(self) -> None:
        """Over a multi-session set with None-timestamp and on-boundary records, both slices agree exactly."""
        base = datetime(2026, 6, 24, 18, 0, 0)
        later = datetime(2026, 6, 24, 19, 0, 0)  # a second session an hour on
        offsets = [0, 5, 10, 10, 15, 20]  # a duplicate exactly on a boundary candidate
        # Ordered as read_records yields: timestamp-less records first, then ascending timestamps.
        records = [self._record(None), self._record(None)]
        records += [self._record(base + timedelta(seconds=s)) for s in offsets]
        records += [self._record(later + timedelta(seconds=s)) for s in (0, 5, 10)]

        windows: list[tuple[datetime | None, datetime | None]] = [
            (None, None),
            (base + timedelta(seconds=5), base + timedelta(seconds=15)),  # inclusive both ends, spans the dup
            (None, base + timedelta(seconds=10)),  # open start
            (later, None),  # open end into the second session
            (base + timedelta(seconds=7), base + timedelta(seconds=12)),  # straddles the duplicate boundary
            (base, base),  # a single instant, exactly on a record
            (base - timedelta(seconds=1), base - timedelta(seconds=1)),  # empty window before any record
        ]
        for start, end in windows:
            assert _records_in_window(records, start, end) == self._naive(records, start, end), (start, end)


def _empty_model_pop(ts: str, *, job_id: str = "ac0df470-17fd-4916-9ae2-56bb3f998caf") -> str:
    """job_popper.api_job_pop: a pop whose model field arrived empty (the older, uncontained form)."""
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.jobs.job_popper:api_job_pop:2122 - "
        f"Popped job {job_id} (14 eMPS) (model: , batch: 1, loras: False, post_processing: False)"
    )


def _blank_preload(ts: str, *, slot: int = 4) -> str:
    """inference_scheduler._send_preload: the blank identity being sent to a slot as if it were a model."""
    return (
        f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.scheduling.inference_scheduler:_send_preload:5713 - "
        f"Preloading model  on process {slot}"
    )


def _load_failure_recovery(ts: str, *, slot: int = 4, model: str = "") -> str:
    """process_lifecycle: a slot replaced because the model it was told to load ended the process."""
    return _recovery(
        ts,
        slot,
        reason=f"inference process replaced (failed to load model {model})",
        last_state="PROCESS_ENDED",
    ).replace("2026-06-24", "2026-06-25")


def _blank_model_quarantine(ts: str) -> str:
    """process_lifecycle.record_model_incident: the blank identity crossing the quarantine threshold."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:record_model_incident:3318 - "
        "Model  caused 3 load_failure incident(s) within 600s; quarantining it (its jobs will be reissued, it "
        "will not be preloaded, and it will not be advertised in pops) to stop it churning the inference pool."
    )


def _blank_quarantine_skip(ts: str) -> str:
    """inference_scheduler._attempt_preload_for_job: a job refused because the blank identity is quarantined."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.scheduling.inference_scheduler:_attempt_preload_for_job:7981 - "
        "Skipping preload of quarantined model ; faulting its job for reissue."
    )


def _malformed_pop_rejected(ts: str, *, job_id: str = "ac0df470-17fd-4916-9ae2-56bb3f998caf") -> str:
    """job_popper._reject_malformed_pop: the contained form, handing a model-less pop straight back."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.jobs.job_popper:_reject_malformed_pop:1693 - "
        f"Popped job {job_id} carries no model name (got ''); returning it to the horde for reissue without "
        "queueing it. This is a malformed pop response, not a model failure."
    )


def _blank_preload_refused(ts: str, *, job_id: str = "ac0df470-17fd-4916-9ae2-56bb3f998caf") -> str:
    """inference_process._preload_model: the child refusing a blank name instead of ending itself."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.workers.inference_process:_preload_model:705 - "
        f"Refusing to preload a blank model name (got '') for job {job_id}; reporting a load failure and "
        "staying available."
    )


_ACCOUNT_LIMIT_POP_ERROR = "To avoid abuse, untrusted users can only have up to 3 distinct workers."


def _pop_api_error(ts: str, *, message: str = _ACCOUNT_LIMIT_POP_ERROR, code: str = "TooManyWorkers") -> str:
    """job_popper._handle_pop_error_response: the horde rejecting a pop, quoting its own message."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.jobs.job_popper:_handle_pop_error_response:1593 - "
        f"Failed to pop job (API Error): message='{message}' object_data=None rc='{code}'"
    )


def _safety_placement_cycle(ts: str, *, owner: str = "Reclaim ladder", restoring: bool = False) -> str:
    """process_lifecycle.pause_safety_on_gpu / restore_safety_on_gpu: the parent moving safety off/on the GPU."""
    action = (
        "restoring the safety process to the GPU."
        if restoring
        else "moving the safety process off-GPU to free its VRAM context."
    )
    function = "restore_safety_on_gpu:2913" if restoring else "pause_safety_on_gpu:2878"
    return (
        f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.lifecycle.process_lifecycle:{function} - "
        f"{owner}: {action}"
    )


def _retired_safety_result(ts: str, *, slot: int = 0, launch: int = 13) -> str:
    """message_dispatcher._classify_retired_launch_message: a verdict dropped because its launch was retired."""
    return (
        f"2026-06-25 {ts} | WARNING  | horde_worker_regen.process_management.ipc.message_dispatcher:_classify_retired_launch_message:813 - "
        f"Ignoring result message from retired safety process {slot} launch {launch} "
        "(safety process replacement): HordeSafetyResultMessage"
    )


_GIT_ENV_TRACEBACK = (
    "2026-06-25 18:29:26.000 | CRITICAL | inference_5:startup - worker child crashed before its log was ready:\n"
    "Traceback (most recent call last):\n"
    '  File "installer.py", line 46, in _run_git\n'
    "    raise GitCommandError(message)\n"
    "hordelib.installation.installer.GitCommandError: git clone https://example.invalid/ComfyQR ComfyQR "
    "failed in /data/comfyui_env/ComfyUI/custom_nodes: Cloning into 'ComfyQR'...\n"
    "error: Untracked working tree file '.github/workflows/publish.yml' would be overwritten by merge.\n"
    "fatal: unable to checkout working tree\n"
    "warning: Clone succeeded, but checkout failed.\n"
)
"""A startup crash whose cause is a contended shared environment directory, not a broken torch install."""


class TestEmptyModelPopCascade:
    """A pop carrying no model name, and what each worker generation does with it."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_the_uncontained_cascade_is_reported(self, tmp_path: Path) -> None:
        """On an older capture the blank identity reaches preload, kills slots, and poisons the quarantine."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _empty_model_pop("07:51:00.000"),
                _empty_model_pop("07:51:10.000"),
                _blank_preload("07:51:20.000"),
                _load_failure_recovery("07:51:25.000", slot=4),
                _blank_preload("07:51:30.000", slot=5),
                _load_failure_recovery("07:51:35.000", slot=5),
                _blank_model_quarantine("07:51:40.000"),
                _blank_quarantine_skip("07:52:00.000"),
            ),
        )
        finding = findings["empty_model_pop_cascade"]
        assert finding.severity is Severity.CRITICAL
        assert "2 blank job offers" in finding.headline
        assert "crash 2 image processes" in finding.headline
        assert "block the blank name" in finding.headline
        assert "update the worker" in finding.action.lower()

    def test_the_contained_form_is_reported_with_its_rate(self, tmp_path: Path) -> None:
        """On a newer capture the same input is rejected at the boundary, and only the rate matters."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _malformed_pop_rejected("07:51:00.000"),
                _malformed_pop_rejected("07:51:10.000"),
                _blank_preload_refused("07:51:20.000"),
            ),
        )
        finding = findings["empty_model_pop_cascade"]
        assert finding.severity is Severity.WARNING
        assert "handed each one back" in finding.headline
        assert "2 job offers" in finding.headline
        assert "upgrade" not in finding.action.lower()

    def test_a_clean_session_does_not_fire(self, tmp_path: Path) -> None:
        """No blank identity anywhere means no finding."""
        assert "empty_model_pop_cascade" not in _diagnose(tmp_path, self._bridge())


class TestPreloadKillsChildLoop:
    """A named model that ends the slot it is preloaded onto, over and over."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_repeated_deaths_on_one_model_fire(self, tmp_path: Path) -> None:
        """Three slot replacements attributed to loading the same model is a loop, whatever the model is."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _load_failure_recovery("07:51:00.000", slot=3, model="AlbedoBase XL (SDXL)"),
                _load_failure_recovery("07:52:00.000", slot=4, model="AlbedoBase XL (SDXL)"),
                _load_failure_recovery("07:53:00.000", slot=5, model="AlbedoBase XL (SDXL)"),
            ),
        )
        finding = findings["preload_kills_child_loop"]
        assert "AlbedoBase XL (SDXL)" in finding.headline
        assert "3" in finding.headline

    def test_deaths_spread_across_models_do_not_fire(self, tmp_path: Path) -> None:
        """One death each for three models is pool churn, not a poisoned checkpoint."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _load_failure_recovery("07:51:00.000", slot=3, model="A"),
                _load_failure_recovery("07:52:00.000", slot=4, model="B"),
                _load_failure_recovery("07:53:00.000", slot=5, model="C"),
            ),
        )
        assert "preload_kills_child_loop" not in findings

    def test_the_blank_identity_is_left_to_its_own_detector(self, tmp_path: Path) -> None:
        """A blank name is the malformed-pop cascade, which says more; it must not be reported twice."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _empty_model_pop("07:50:30.000"),
                _load_failure_recovery("07:51:00.000", slot=3),
                _load_failure_recovery("07:52:00.000", slot=4),
                _load_failure_recovery("07:53:00.000", slot=5),
            ),
        )
        assert "preload_kills_child_loop" not in findings
        assert "empty_model_pop_cascade" in findings


class TestPopApiErrorDominance:
    """One pop rejection repeating for a long stretch: the horde's own words are the diagnosis."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    @staticmethod
    def _storm(message: str | None = None, *, code: str = "TooManyWorkers", count: int = 12) -> list[str]:
        """A run of identical pop rejections spread over several minutes."""
        kwargs = {"code": code} if message is None else {"message": message, "code": code}
        return [_pop_api_error(f"07:5{1 + i // 6}:{(i * 10) % 60:02d}.000", **kwargs) for i in range(count)]

    def test_a_dominant_message_is_quoted_verbatim(self, tmp_path: Path) -> None:
        """The finding names the message the horde sent, its count, and how long it persisted."""
        findings = _diagnose(tmp_path, self._bridge(*self._storm()))
        finding = findings["pop_api_error_dominance"]
        assert _ACCOUNT_LIMIT_POP_ERROR in finding.evidence[0]
        assert "12" in finding.headline

    def test_an_operator_fixable_message_says_so(self, tmp_path: Path) -> None:
        """An account-limit rejection will not clear on its own, so the remediation must not say to wait."""
        findings = _diagnose(tmp_path, self._bridge(*self._storm()))
        assert "will not clear on its own" in findings["pop_api_error_dominance"].action

    def test_a_transient_message_is_keyed_differently(self, tmp_path: Path) -> None:
        """A server-side error is expected to clear, so it gets the transient remediation."""
        findings = _diagnose(
            tmp_path,
            self._bridge(*self._storm("Internal Server Error", code="ServerError")),
        )
        remediation = findings["pop_api_error_dominance"].action
        assert "will not clear on its own" not in remediation
        assert "transient" in remediation

    def test_a_handful_of_errors_does_not_fire(self, tmp_path: Path) -> None:
        """Occasional pop errors are ordinary API noise."""
        assert "pop_api_error_dominance" not in _diagnose(tmp_path, self._bridge(_pop_api_error("07:51:00.000")))


class TestSafetyStallActuatorNarration:
    """When the log says who cycled safety, the finding must say so instead of listing candidates."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def test_a_parent_ordered_cycle_is_asserted(self, tmp_path: Path) -> None:
        """The pause/restore pair plus the dropped verdicts are the chain, so they are stated as the cause."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                _safety_placement_cycle("07:51:00.000"),
                _retired_safety_result("07:51:30.000"),
                _safety_unrecoverable("07:52:00.000"),
                _safety_placement_cycle("07:52:30.000", restoring=True),
            ),
        )
        finding = findings["safety_stage_stall"]
        assert "Reclaim ladder" in " ".join(finding.evidence)
        assert "retired" in " ".join(finding.evidence)
        assert "safety process log" not in finding.action
        assert any("off-GPU" in line for line in finding.evidence)

    def test_without_the_markers_the_candidate_list_remains(self, tmp_path: Path) -> None:
        """With no actuator evidence the finding must not invent one; the candidate causes stay."""
        findings = _diagnose(tmp_path, self._bridge(_safety_unrecoverable("07:52:00.000")))
        finding = findings["safety_stage_stall"]
        assert "Reclaim ladder" not in finding.headline
        assert "safety process log" in finding.action


class TestCrashOnStartGuidance:
    """The remediation must follow the failure text, not offer a fixed environment fix."""

    @staticmethod
    def _bridge() -> str:
        return "\n".join(
            [
                f"2026-06-25 18:29:20.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                "2026-06-25 18:29:31.000 | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:_log_recovery_diagnostics:367 - "
                "Recovery diagnostics for process 5 (os_pid=1005, launch=5): reason='inference process replaced "
                "(crashed or hung)'; last_state=PROCESS_STARTING; exitcode=1; last_heartbeat_type=OTHER; "
                "since_last_heartbeat=8.0s; since_last_message=8.0s; last_job=None; recent_actions=[]",
                "2026-06-25 18:29:40.000 | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:_log_recovery_diagnostics:367 - "
                "Recovery diagnostics for process 5 (os_pid=1005, launch=6): reason='inference process replaced "
                "(crashed or hung)'; last_state=PROCESS_STARTING; exitcode=1; last_heartbeat_type=OTHER; "
                "since_last_heartbeat=8.0s; since_last_message=8.0s; last_job=None; recent_actions=[]",
            ],
        )

    def test_a_git_failure_points_at_the_shared_environment(self, tmp_path: Path) -> None:
        """A clone/checkout failure is a contended shared ComfyUI environment, not a torch problem."""
        findings = _diagnose(tmp_path, self._bridge(), {"bridge_inference_5_startup.log": _GIT_ENV_TRACEBACK})
        remediation = findings["crash_on_start_loop"].action
        assert "environment directory" in remediation
        assert "torch" not in remediation.lower()

    def test_an_import_failure_keeps_the_torch_guidance(self, tmp_path: Path) -> None:
        """A CUDA import failure is exactly what the torch/CUDA reinstall advice is for."""
        bridge = "\n".join(
            [
                f"2026-06-24 18:29:20.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}",
                _recovery("18:29:31.000", 1, reason="inference process replaced (crashed or hung)"),
                _recovery("18:29:40.000", 1, reason="inference process replaced (crashed or hung)"),
            ],
        )
        findings = _diagnose(tmp_path, bridge, {"bridge_inference_1_startup.log": _TRACEBACK})
        assert "torch" in findings["crash_on_start_loop"].action.lower()


class TestDedicatedPostProcessMarkers:
    """The dedicated-lane activity markers, as the parent actually relays them."""

    _JOB = "a8c1023b-2420-4bc2-bd36-2dd0adc45826"

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join(
            [f"2026-06-25 07:50:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}", *lines],
        )

    def _relayed_state_change(self, ts: str) -> str:
        """message_dispatcher: the lane's stage transition, relayed with the dispatcher's own prefix."""
        return (
            f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.ipc.message_dispatcher:_dispatch_buffered_message:590 - "
            f"Received HordeProcessStateChangeMessage from process 1: Post-processing job {self._JOB}"
        )

    @staticmethod
    def _below_reserve(ts: str) -> str:
        """hordelib.comfy_horde.log_free_ram: the throttled below-inference-reserve streaming warning."""
        return (
            f"2026-06-25 {ts} | WARNING  | hordelib.comfy_horde:log_free_ram:655 - "
            "Free VRAM 11 MB is below the 1219 MB inference reserve: sampling activations will stream from "
            "host RAM and run several times slower (ComfyUI reports no offload, so the GPU driver's "
            "system-memory fallback is the likely cause)."
        )

    def test_a_relayed_stage_marker_counts_as_lane_activity(self, tmp_path: Path) -> None:
        """The parent prefixes the relayed message, so anchoring at the start of it saw no lane at all."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                self._relayed_state_change("07:51:00.000"),
                "2026-06-25 07:51:30.000 | INFO | x:y:1 - still working",
            ),
            {"bridge_1.log": self._below_reserve("07:51:05.000")},
            # The child reading has to fall inside the session, which ends at the last parent record.
        )
        assert "post_processing_vram_stall" in findings

    def test_prose_mentioning_post_processing_is_not_lane_activity(self, tmp_path: Path) -> None:
        """RAM accounting and download lines name post-processing without any lane running."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                "2026-06-25 07:51:00.000 | INFO | x:y:1 -   Worker: 6.1 GB total (inference 4.0 GB | "
                "post-processing 1.2 GB | safety 0.6 GB | orchestrator 300 MB)",
                "2026-06-25 07:51:02.000 | INFO | x:y:1 -   Now: GFPGAN [post-processing (GFPGAN)] -> /models/gfpgan",
                "2026-06-25 07:51:30.000 | INFO | x:y:1 - still working",
            ),
            {"bridge_1.log": self._below_reserve("07:51:05.000")},
            # The child reading has to fall inside the session, which ends at the last parent record.
        )
        assert "post_processing_vram_stall" not in findings


class TestUtilitiesLaneBringupTimeout:
    """The image-utilities lane's health wait expiring before its capability service answered."""

    @staticmethod
    def _bridge(*lines: str) -> str:
        return "\n".join([f"2026-06-25 07:50:00.000 | INFO | x:y:1 - {_STARTUP}", *lines]) + "\n"

    @staticmethod
    def _started(ts: str) -> str:
        return (
            f"2026-06-25 {ts} | INFO     | horde_worker_regen.process_management.lifecycle.process_lifecycle:"
            "start_utilities_processes:1781 - Started image utilities process (id: 2, device_index: 0)"
        )

    @staticmethod
    def _timed_out(ts: str) -> str:
        return (
            f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.utilities_adapter:"
            "_bringup_loop:316 - Image utilities service failed to become healthy: TimeoutError Capability "
            "service did not become healthy within 60.0s."
        )

    @staticmethod
    def _healthy(ts: str) -> str:
        return (
            f"2026-06-25 {ts} | DEBUG    | horde_worker_regen.process_management.ipc.message_dispatcher:"
            "_dispatch_buffered_message:640 - Received HordeProcessStateChangeMessage from process 2: "
            "Image utilities service healthy"
        )

    def test_a_lane_that_never_times_out_reports_nothing(self, tmp_path: Path) -> None:
        """A lane that answers its health check on the first attempt is not worth a finding."""
        findings = _diagnose(
            tmp_path,
            self._bridge(self._started("07:50:16.000"), self._healthy("07:50:25.000")),
        )
        assert "utilities_lane_bringup_timeout" not in findings

    def test_timeouts_before_a_healthy_lane_report_that_it_came_up(self, tmp_path: Path) -> None:
        """Two expired waits followed by a healthy lane: the retries won, and the headline says so."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                self._started("07:50:16.000"),
                self._timed_out("07:51:17.000"),
                self._started("07:51:18.000"),
                self._timed_out("07:52:19.000"),
                self._started("07:52:20.000"),
                self._healthy("07:52:59.000"),
            ),
        )
        finding = findings["utilities_lane_bringup_timeout"]
        assert finding.severity is Severity.WARNING
        assert "2 times before it came up" in finding.headline
        # The span is the first expiry to the recovery, not the whole stretch of restarts.
        assert "over 2 minutes" in finding.headline

    def test_a_lane_that_never_answers_says_so(self, tmp_path: Path) -> None:
        """With no healthy report after the last timeout the features stay unavailable, and the copy says it."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                self._started("07:50:16.000"),
                self._timed_out("07:51:17.000"),
                self._started("07:51:18.000"),
                "2026-06-25 07:52:30.000 | INFO | x:y:1 - still working",
            ),
        )
        finding = findings["utilities_lane_bringup_timeout"]
        assert "never came up" in finding.headline
        assert any("unavailable for the rest of the session" in line for line in finding.evidence)

    def test_a_healthy_lane_before_the_last_timeout_does_not_count_as_recovery(self, tmp_path: Path) -> None:
        """A lane that came up and then timed out on a later restart has not recovered from that timeout."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                self._started("07:50:16.000"),
                self._healthy("07:50:25.000"),
                self._started("07:51:18.000"),
                self._timed_out("07:52:19.000"),
                "2026-06-25 07:52:30.000 | INFO | x:y:1 - still working",
            ),
        )
        assert "never came up" in findings["utilities_lane_bringup_timeout"].headline

    @staticmethod
    def _exited_early(ts: str) -> str:
        return (
            f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.utilities_adapter:"
            "_bringup_loop:328 - Image utilities service failed to become healthy: RuntimeError Capability "
            "service exited early with code 1."
        )

    def test_a_service_that_exits_while_starting_is_not_called_slow(self, tmp_path: Path) -> None:
        """An exit before the health wait expires is a broken environment, and the remedy says to rebuild it."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                self._started("07:50:16.000"),
                self._exited_early("07:50:16.100"),
                self._started("07:50:19.000"),
                self._exited_early("07:50:19.100"),
                "2026-06-25 07:52:30.000 | INFO | x:y:1 - still working",
            ),
        )
        finding = findings["utilities_lane_bringup_timeout"]
        assert "exited while starting 2 times and never came up" in finding.headline
        assert "ran out of time" not in finding.headline
        assert any("Exited while starting: 2" in line for line in finding.evidence)
        assert "update-runtime" in (finding.action_addendum or "")

    def test_timeouts_keep_the_retry_advice(self, tmp_path: Path) -> None:
        """A wait that expired is the slow-load case, so the remedy stays the warm-cache retry."""
        findings = _diagnose(
            tmp_path,
            self._bridge(
                self._started("07:50:16.000"),
                self._timed_out("07:51:17.000"),
                "2026-06-25 07:52:30.000 | INFO | x:y:1 - still working",
            ),
        )
        finding = findings["utilities_lane_bringup_timeout"]
        assert "ran out of time starting once" in finding.headline
        assert "cached" in (finding.action_addendum or "")
        assert "update-runtime" not in (finding.action_addendum or "")


class TestHostRamStarvation:
    """A host-RAM finding relates repeated holds and loads to one threshold model."""

    def test_bundle_metadata_and_reclaim_counts_are_reported(self, tmp_path: Path) -> None:
        """The captured host/config thresholds accompany rates and both expensive reclaim paths."""
        config = tmp_path / "config"
        config.mkdir()
        (config / "bridgeData.redacted.yaml").write_text(
            "ram_reserve_mb: 8192\nram_pressure_pause_percent: 90\n", encoding="utf-8"
        )
        (tmp_path / "system_info.json").write_text(
            json.dumps({"ram": {"total_bytes": 63434 * 1024 * 1024, "available_bytes": 14649 * 1024 * 1024}}),
            encoding="utf-8",
        )
        lines = [f"2026-06-25 13:00:00.000 | DEBUG | x:y:1 - {_STARTUP}"]
        for hour in (13, 14):
            lines.append(
                f"2026-06-25 {hour}:01:00.000 | INFO | x:y:1 - Host RAM pop hold engaged: available 8000 MB "
                "above danger floor 6343 MB, hold margin 8192 MB above the floor while work is in flight"
            )
            lines.append(
                f"2026-06-25 {hour}:01:01.000 | INFO | x:y:1 - RAM budget deferring preload of SDXL: "
                "job needs ~6500 MB + 8192 MB reserve vs 14000 MB available"
            )
        lines.append(
            "2026-06-25 15:00:00.000 | INFO | x:y:1 - Inference process 3 holds 20000 MB RAM "
            "(>= the 18432 MB per-process ceiling); recycling it to return the retained RAM to the OS."
        )
        finding = _diagnose(tmp_path, "\n".join(lines))["host_ram_starvation"]
        evidence = " ".join(finding.evidence)
        assert "below 6343 MB (danger floor)" in evidence
        assert "14692 MB to load a model (preload)" in evidence
        assert "New jobs were held 2 times, 1.0 an hour." in evidence
        assert "1 process was restarted (recycling or cycling)" in evidence
        assert "The bundle recorded 14649 MB available." in evidence

    def test_one_refused_load_is_not_host_starvation(self, tmp_path: Path) -> None:
        """An isolated admission refusal gives no evidence of a throughput-shaping RAM problem."""
        lines = [
            f"2026-06-25 13:00:00.000 | DEBUG | x:y:1 - {_STARTUP}",
            "2026-06-25 13:01:00.000 | INFO | x:y:1 - RAM budget deferring preload of SDXL: "
            "job needs ~6500 MB + 8192 MB reserve vs 14000 MB available",
        ]
        assert "host_ram_starvation" not in _diagnose(tmp_path, "\n".join(lines))


def _o2_log(*lines: str) -> str:
    """A single-session bridge log: the startup boundary, then ``(clock, message)`` lines on one day."""
    return "\n".join(
        [f"2026-06-25 13:00:00.000 | DEBUG | x:y:1 - {_STARTUP}", *(f"2026-06-25 {line}" for line in lines)]
    )


_ARMED = "13:01:00.000 | INFO | x:y:1 - Idle-fill armed: head job model m waited 6s for dispatch"
_OFFER = "13:01:05.000 | INFO | x:y:1 - Idle-fill offer: rung 2 of 4, 3 model(s) at max_power 32"


class TestIdleFillOfferStuck:
    """An arm that outlives minutes fires; one disarmed within seconds does not."""

    def test_an_arm_open_for_minutes_fires(self, tmp_path: Path) -> None:
        """Armed at 13:01 and never disarmed before 13:06 is a five-minute narrowed offer."""
        log = _o2_log(_ARMED, _OFFER, "13:06:00.000 | INFO | x:y:1 - Status")
        finding = _diagnose(tmp_path, log)["idle_fill_offer_stuck"]
        assert finding.severity is Severity.CRITICAL
        assert finding.headline == "The worker asked for fewer models for 5 minutes with 3 models offered."

    def test_an_arm_disarmed_within_seconds_does_not_fire(self, tmp_path: Path) -> None:
        """A healthy arm closes within seconds of opening."""
        disarmed = (
            "13:01:08.000 | INFO | x:y:1 - Idle-fill disarmed: the head is no longer starved or no inference "
            "sibling is free"
        )
        log = _o2_log(_ARMED, _OFFER, disarmed, "13:30:00.000 | INFO | x:y:1 - Status")
        assert "idle_fill_offer_stuck" not in _diagnose(tmp_path, log)


def _advertised(clock: str, count: int) -> str:
    return f"{clock} | DEBUG | x:y:1 - Advertising models in pop request: {count} (sha256:62b2abe2b0c9) sample=[]"


def _empty_pop(clock: str, models_skipped: int) -> str:
    return (
        f"{clock} | INFO | x:y:1 - No job available. (Skipped reasons: {{'models': {models_skipped}, "
        "'worker_id': 1, 'max_pixels': 46}})"
    )


class TestIdleFillOfferStuckFromAdvertisedOffer:
    """A log without arm lines is read from the advertised offer and the horde's `models` skips."""

    def test_a_narrowed_offer_with_models_skips_fires(self, tmp_path: Path) -> None:
        """One of 109 models offered from 13:02 to the session end at 13:10, while the horde skipped jobs."""
        log = _o2_log(
            _advertised("13:01:00.000", 109),
            _advertised("13:02:00.000", 1),
            _empty_pop("13:05:00.000", 154),
            "13:10:00.000 | INFO | x:y:1 - Status",
        )
        finding = _diagnose(tmp_path, log)["idle_fill_offer_stuck"]
        assert finding.severity is Severity.CRITICAL
        assert finding.headline == "The worker asked for 1 of 109 models for 8 minutes."
        assert "still asking for fewer models at the session end" in finding.evidence
        assert any("skipped 154 jobs because of the models asked for" in line for line in finding.evidence)

    def test_a_narrowed_offer_that_widens_within_seconds_does_not_fire(self, tmp_path: Path) -> None:
        """The ladder's rungs narrow the offer for seconds at a time; that is the breaker working."""
        log = _o2_log(
            _advertised("13:01:00.000", 109),
            _advertised("13:02:00.000", 2),
            _empty_pop("13:02:03.000", 20),
            _advertised("13:02:10.000", 108),
            "13:30:00.000 | INFO | x:y:1 - Status",
        )
        assert "idle_fill_offer_stuck" not in _diagnose(tmp_path, log)

    def test_a_narrowed_offer_the_horde_had_no_work_for_does_not_fire(self, tmp_path: Path) -> None:
        """Without `models` skips the narrowed offer turned nothing away."""
        log = _o2_log(
            _advertised("13:01:00.000", 109),
            _advertised("13:02:00.000", 1),
            _empty_pop("13:05:00.000", 0),
            "13:10:00.000 | INFO | x:y:1 - Status",
        )
        assert "idle_fill_offer_stuck" not in _diagnose(tmp_path, log)

    def test_the_arm_finding_carries_the_advertised_offer(self, tmp_path: Path) -> None:
        """When both line kinds exist the arm is the finding and the offer is its evidence."""
        log = _o2_log(
            _advertised("13:00:30.000", 109),
            _ARMED,
            _advertised("13:01:01.000", 3),
            _OFFER,
            "13:06:00.000 | INFO | x:y:1 - Status",
        )
        finding = _diagnose(tmp_path, log)["idle_fill_offer_stuck"]
        assert finding.headline == "The worker asked for fewer models for 5 minutes with 3 models offered."
        assert any("the worker asked for 3 of 109 models" in line for line in finding.evidence)


def _lane_pair(minute: int, restart_seconds: int) -> tuple[str, str]:
    """A reclaim-ladder stop of the post-processing lane at ``minute`` and its restart ``restart_seconds`` later."""
    return (
        f"13:{minute:02d}:00.000 | INFO | x:y:1 - Reclaim ladder: stopping the post-processing lane to free its "
        "VRAM context.",
        f"13:{minute:02d}:{restart_seconds:02d}.000 | INFO | x:y:1 - Reclaim ladder: restarting the "
        "post-processing lane after releasing the card.",
    )


class TestServiceLaneRestartChurn:
    """Three quick stop and restart pairs on one lane fire; two do not."""

    def test_three_quick_pairs_fire(self, tmp_path: Path) -> None:
        """Each pair restarts two seconds after its stop."""
        log = _o2_log(*_lane_pair(1, 2), *_lane_pair(2, 2), *_lane_pair(3, 2))
        finding = _diagnose(tmp_path, log)["service_lane_restart_churn"]
        assert finding.severity is Severity.WARNING
        assert finding.headline == "The post-processing process was stopped and restarted within 5 seconds 3 times."
        assert finding.evidence[0] == (
            "post-processing: stopped and restarted 3 times, 3 of them within 5 s, median 2.0 s from stop to restart, "
            "0 kept down until a job finished sampling"
        )

    def test_slow_or_few_pairs_do_not_fire(self, tmp_path: Path) -> None:
        """Two quick pairs and one that stayed down for 40 seconds are below the threshold."""
        log = _o2_log(*_lane_pair(1, 2), *_lane_pair(2, 2), *_lane_pair(3, 40))
        assert "service_lane_restart_churn" not in _diagnose(tmp_path, log)


class TestLaneDoubleDispatchSignature:
    """Any lost-while-held, untracked-result or ungranted-sampling line fires; a plain release does not."""

    _RELEASED = (
        "13:01:00.000 | INFO | x:y:1 - Released process 3's ownership of job 0b1c2d3e: the job ended without a "
        "result from that lane."
    )

    def test_a_lost_result_fires_with_counts(self, tmp_path: Path) -> None:
        """One lost result and one release are counted separately."""
        lost = (
            "13:02:00.000 | ERROR | x:y:1 - Process 2 returned to idle while job 0b1c2d3e was still in progress; "
            "its inference result was lost. Releasing the job so it can be retried."
        )
        finding = _diagnose(tmp_path, _o2_log(self._RELEASED, lost))["lane_double_dispatch_signature"]
        assert finding.severity is Severity.CRITICAL
        assert finding.headline == "The worker lost track of which process owned a job once."
        assert (
            'results lost while their job was still in progress ("its inference result was lost"): 1'
            in finding.evidence
        )
        assert (
            'jobs released after ending with no result, which is normal cleanup ("Released process"): 1'
            in finding.evidence
        )

    def test_a_release_alone_does_not_fire(self, tmp_path: Path) -> None:
        """The release is the designed cleanup, so on its own it is not a finding."""
        assert "lane_double_dispatch_signature" not in _diagnose(tmp_path, _o2_log(self._RELEASED))

    def test_an_unpriced_sampling_window_alone_does_not_fire(self, tmp_path: Path) -> None:
        """Sampling without a recorded grant is a pricing or ledger gap, not lost job ownership."""
        log = _o2_log(_inference_started("13:01:00.000", process=3), _unpriced_window("13:01:01.000", process=3))
        assert "lane_double_dispatch_signature" not in _diagnose(tmp_path, log)


def _inference_started(clock: str, *, process: int, job_id: str = "0b1c2d3e") -> str:
    """The scheduler handing a job to an inference process at ``clock``."""
    return f"{clock} | INFO | x:y:1 - Starting inference for job {job_id} on process {process}"


def _unpriced_window(clock: str, *, process: int) -> str:
    """The clearance controller seeing ``process`` sample without a recorded grant at ``clock``."""
    return (
        f"{clock} | WARNING | x:y:1 - Clearance lease on device 0: process {process} entered its denoise loop "
        "without a recorded grant (unpriced sampling window); liveness preserved."
    )


_SHORT_WINDOWS = (
    _inference_started("13:01:00.000", process=1),
    _unpriced_window("13:01:01.000", process=1),
    _inference_started("13:02:00.000", process=2),
    _unpriced_window("13:02:02.000", process=2),
)
_LONG_WINDOWS = tuple(
    line
    for minute, process in ((3, 1), (5, 2), (7, 3))
    for line in (
        _inference_started(f"13:{minute:02d}:00.000", process=process),
        _unpriced_window(f"13:{minute + 1:02d}:00.000", process=process),
    )
)


class TestUnpricedSamplingWindows:
    """Each window is paired with its process's last start and banded by the wait between them."""

    def test_three_lease_timeouts_warn(self, tmp_path: Path) -> None:
        """Two short windows and three 60 second ones: the long band decides the severity."""
        finding = _diagnose(tmp_path, _o2_log(*_SHORT_WINDOWS, *_LONG_WINDOWS))["unpriced_sampling_windows"]
        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "Image generation started without a recorded memory grant 5 times, 3 of them after waiting "
            "30 seconds or more."
        )
        assert "waits: 2 under 3 s, 0 from 3 s to under 30 s, 3 at 30 s or more" in finding.evidence
        assert "median wait: 60.0 s" in finding.evidence
        assert any(line.startswith("first at 30 s or more: 13:04:00") for line in finding.evidence)
        assert finding.see_also is FindingKind.SCHEDULER_STARVATION_WEDGE

    def test_short_windows_alone_are_a_note(self, tmp_path: Path) -> None:
        """Grants issued but missing from the ledger cost nothing, so the finding is context only."""
        finding = _diagnose(tmp_path, _o2_log(*_SHORT_WINDOWS))["unpriced_sampling_windows"]
        assert finding.severity is Severity.INFO
        assert finding.headline == (
            "Image generation started without a recorded memory grant 2 times, each after a wait under 30 seconds."
        )
        assert "waits: 2 under 3 s, 0 from 3 s to under 30 s, 0 at 30 s or more" in finding.evidence
        assert "median wait: 1.5 s" in finding.evidence
        assert any(line.startswith("first under 3 s: 13:01:01") for line in finding.evidence)

    def test_a_window_pairs_with_its_own_process(self, tmp_path: Path) -> None:
        """A later start on another process does not shorten the wait."""
        log = _o2_log(
            *_SHORT_WINDOWS,
            _inference_started("13:10:00.000", process=1),
            _inference_started("13:10:50.000", process=2),
            _unpriced_window("13:11:00.000", process=1),
        )
        finding = _diagnose(tmp_path, log)["unpriced_sampling_windows"]
        assert "waits: 2 under 3 s, 0 from 3 s to under 30 s, 1 at 30 s or more" in finding.evidence
        assert finding.severity is Severity.INFO


def _submitted_jobs(
    model: str, count: int, *, kudos: float, generate: float, popped_ago: float, start: int
) -> list[str]:
    """``count`` submit lines for ``model``, one second apart from the ``start``-th second after 13:01."""
    lines = []
    for offset in range(count):
        second = start + offset
        lines.append(
            f"13:{1 + second // 60:02d}:{second % 60:02d}.000 | SUCCESS | x:y:1 - Submitted generation "
            f"{second:08x} (model: {model}) for {kudos} kudos. Job popped {popped_ago} seconds ago and took "
            f"{generate} to generate. (1.00 kudos/second for the whole batch. 0.4 or greater is ideal)"
        )
    return lines


def _expensive_models(count: int) -> list[str]:
    """``count`` models with one 100-kudos job each, at 10 kudos per sampling and per wall second."""
    return [
        line
        for index in range(count)
        for line in _submitted_jobs(f"Big{index}", 1, kudos=100.0, generate=10.0, popped_ago=10.0, start=index)
    ]


class TestModelEconomics:
    """Per-model kudos per sampling second and per wall second, summed from the submit lines."""

    def test_three_models_report_their_own_rates(self, tmp_path: Path) -> None:
        """Each row divides the model's kudos by its own sampling and wall seconds."""
        log = _o2_log(
            *_submitted_jobs("Alpha", 2, kudos=30.0, generate=10.0, popped_ago=20.0, start=0),
            *_submitted_jobs("Beta", 1, kudos=20.0, generate=5.0, popped_ago=10.0, start=2),
            *_submitted_jobs("Gamma", 20, kudos=1.0, generate=1.0, popped_ago=2.0, start=3),
        )
        finding = _diagnose(tmp_path, log)["model_economics"]
        assert finding.severity is Severity.INFO
        assert finding.headline == (
            'Jobs earned 100 kudos, 2.22 per sampling second and 1.11 per wall second, and the lowest payer, "Gamma", '
            "took 44.4% of wall time."
        )
        assert finding.evidence == [
            "Alpha: 2 jobs, 60 kudos (60.0%), 3.00 per sampling-second, 1.50 per wall-second, 44.4% of wall time",
            "Beta: 1 job, 20 kudos (20.0%), 4.00 per sampling-second, 2.00 per wall-second, 11.1% of wall time",
            "Gamma: 20 jobs, 20 kudos (20.0%), 1.00 per sampling-second, 0.50 per wall-second, 44.4% of wall time",
        ]
        assert finding.see_also is FindingKind.WHOLE_CARD_POP_CLAIM_EPISODES

    def test_a_cheap_model_outside_the_top_earners_is_listed_at_twenty_jobs(self, tmp_path: Path) -> None:
        """Ninth by kudos, but under half the session's rate per wall second with enough jobs to rank."""
        log = _o2_log(
            *_expensive_models(8),
            *_submitted_jobs("Cheap", 20, kudos=1.0, generate=1.0, popped_ago=5.0, start=8),
        )
        finding = _diagnose(tmp_path, log)["model_economics"]
        assert len(finding.evidence) == 9
        assert finding.evidence[-1] == (
            "Cheap: 20 jobs, 20 kudos (2.4%), 1.00 per sampling-second, 0.20 per wall-second, 55.6% of wall time"
        )
        assert finding.headline.endswith(', and the lowest payer, "Cheap", took 55.6% of wall time.')

    def test_a_cheap_model_with_too_few_jobs_is_not_listed(self, tmp_path: Path) -> None:
        """Nineteen jobs are too few to rank, so the row and the lowest-payer clause both stay out."""
        log = _o2_log(
            *_expensive_models(8),
            *_submitted_jobs("Cheap", 19, kudos=1.0, generate=1.0, popped_ago=5.0, start=8),
        )
        finding = _diagnose(tmp_path, log)["model_economics"]
        assert len(finding.evidence) == 8
        assert not any(line.startswith("Cheap:") for line in finding.evidence)
        assert finding.headline == "Jobs earned 819 kudos, 8.27 per sampling second and 4.68 per wall second."

    def test_no_submitted_job_emits_nothing(self, tmp_path: Path) -> None:
        """A session that sent nothing back has no table to show."""
        assert "model_economics" not in _diagnose(tmp_path, _o2_log())


_LIFECYCLE_SITE = "horde_worker_regen.process_management.lifecycle.process_lifecycle"
_DISPATCHER_SITE = "horde_worker_regen.process_management.ipc.message_dispatcher"


def _session_start() -> str:
    return f"2026-06-24 18:00:00.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}"


def _lane_context_fault(ts: str, *, process: int = 2, model: str = "Anima-Turbo-v1.1") -> str:
    """process_lifecycle.record_inference_lane_outcome: a CUDA runtime error flagging its process."""
    return (
        f"2026-06-24 {ts} | WARNING  | {_LIFECYCLE_SITE}:record_inference_lane_outcome:4655 - "
        f"Inference process {process} failed a job on {model} with a CUDA runtime error and will be replaced."
    )


def _lane_fault_streak(ts: str, *, process: int = 2, resource_faults: int = 2) -> str:
    """process_lifecycle.record_inference_lane_outcome: a fault streak across several models."""
    return (
        f"2026-06-24 {ts} | WARNING  | {_LIFECYCLE_SITE}:record_inference_lane_outcome:4665 - "
        f"Inference process {process} faulted 3 jobs in a row across 2 models (AbsoluteReality, Flux.1-Schnell fp8 "
        f"(Compact)), {resource_faults} of them resource/OOM faults, and will be replaced."
    )


def _slot_quarantined(ts: str, *, slot: int = 2, reason: str = "crash loop: 4 replacements within 300s") -> str:
    """process_lifecycle._quarantine_inference_slot: an inference slot taken out of the pool."""
    return (
        f"2026-06-24 {ts} | CRITICAL | {_LIFECYCLE_SITE}:_quarantine_inference_slot:4756 - "
        f"Inference slot {slot} quarantined ({reason}); not respawning it."
    )


def _commit_exhausted(ts: str) -> str:
    """executor.execute_governance_actions: the RAM governor pausing intake on a commit-bound host."""
    return (
        f"2026-06-24 {ts} | WARNING  | horde_worker_regen.process_management.scheduling.admission.executor:"
        "execute_governance_actions:231 - System RAM below the danger floor (available 3739 MB (commit-bound; "
        "physical 6097 MB) below danger floor 4582 MB); pausing job pops for 30s and shedding idle footprint so the "
        "host is not driven into an OS OOM kill. In-flight jobs finish; pops resume once RAM recovers."
    )


def _supervisor_dropped(ts: str) -> str:
    """process_manager._drop_closed_supervisor: the parent dropping a closed supervisor channel."""
    return (
        f"2026-06-24 {ts} | WARNING  | horde_worker_regen.process_management.process_manager:"
        "_drop_closed_supervisor:6750 - The supervisor channel closed. The worker keeps running without reporting "
        "liveness or state to its supervisor."
    )


def _oom_fault(ts: str, *, process: int, runtime_error: bool = True, model: str = "Anima-Turbo-v1.1") -> str:
    """message_dispatcher._handle_faulted_inference_result: an out-of-memory fault on a named process."""
    error = (
        "torch.AcceleratorError: CUDA error: out of memory"
        if runtime_error
        else "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 30.00 MiB."
    )
    return (
        f"2026-06-24 {ts} | ERROR    | {_DISPATCHER_SITE}:_handle_faulted_inference_result:1990 - "
        f"Job c0d7c4c8-c1fd-4082-b295-6dbb345f3e45 faulted on process {process}: RuntimeError: Pipeline failed to "
        f"run - declared output node(s) ['output_image'] produced no results. Model: {model}. Error: sampler "
        f"(KSampler): {error}"
    )


def _job_finished(ts: str, *, process: int) -> str:
    """message_dispatcher._handle_inference_result: a process completing a generation."""
    return (
        f"2026-06-24 {ts} | INFO     | {_DISPATCHER_SITE}:_handle_inference_result:1709 - Inference finished for "
        f"job 7c9bb27c (Anima-Turbo-v1.1) on process {process}. It took 13.62 seconds, finishing at 1.21 "
        "iterations per second and reported 1 faults."
    )


def _replaced(ts: str, pid: int, cause: str) -> str:
    """The parent's recovery diagnostic for an inference process replaced for ``cause``."""
    return _recovery(ts, pid, reason=f"inference process replaced ({cause})", last_state="WAITING_FOR_JOB")


def _lane_log(*lines: str) -> str:
    return "\n".join([_session_start(), *lines])


class TestInferenceLaneReplaced:
    """Image processes replaced for a CUDA runtime error or a fault streak."""

    def test_a_context_fault_right_after_commit_ran_out_is_the_host_condition(self, tmp_path: Path) -> None:
        """The worker recovered on its own, so the reader is not sent to report it."""
        findings = _diagnose(
            tmp_path,
            _lane_log(_commit_exhausted("18:10:00.000"), _lane_context_fault("18:10:20.000")),
        )
        finding = findings["inference_lane_replaced"]
        assert finding.severity is Severity.WARNING
        assert finding.headline == "The worker replaced image process 2 once after a CUDA error."
        assert "recovered on its own" in finding.action
        assert "horde-log bundle" not in finding.action
        assert any(line.startswith("Windows ran out of memory to commit 20s before") for line in finding.evidence)

    def test_a_context_fault_without_memory_pressure_is_a_defect(self, tmp_path: Path) -> None:
        """A commit exhaustion more than a minute earlier does not explain the error."""
        findings = _diagnose(
            tmp_path,
            _lane_log(_commit_exhausted("18:10:00.000"), _lane_context_fault("18:12:00.000")),
        )
        finding = findings["inference_lane_replaced"]
        assert "worker or driver defect" in finding.action
        assert "`horde-log bundle`" in finding.action
        assert any(line.startswith("Windows did not run out of memory to commit") for line in finding.evidence)

    def test_repeated_context_faults_are_a_defect_even_after_commit_ran_out(self, tmp_path: Path) -> None:
        """One process breaking twice is not a one-off host condition."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _commit_exhausted("18:10:00.000"),
                _lane_context_fault("18:10:10.000"),
                _commit_exhausted("18:20:00.000"),
                _lane_context_fault("18:20:10.000"),
            ),
        )
        finding = findings["inference_lane_replaced"]
        assert finding.headline == "The worker replaced image process 2 2 times after a CUDA error."
        assert "worker or driver defect" in finding.action

    def test_a_fault_streak_names_the_process_as_the_common_cause(self, tmp_path: Path) -> None:
        """A streak across models points at the process and asks for a bundle."""
        findings = _diagnose(
            tmp_path,
            _lane_log(_lane_fault_streak("18:10:00.000", process=3), _lane_context_fault("18:11:00.000")),
        )
        finding = findings["inference_lane_replaced"]
        assert finding.headline == (
            "The worker replaced image processes 2 and 3 once after a CUDA error and once after failing jobs on "
            "several models."
        )
        assert "common cause" in finding.action
        assert finding.action.endswith("Report it with `horde-log bundle`.")

    def test_silent_without_a_replacement_line(self, tmp_path: Path) -> None:
        """A plain crash recovery is the crash findings' business."""
        findings = _diagnose(tmp_path, _lane_log(_replaced("18:10:00.000", 2, "crashed or hung")))
        assert "inference_lane_replaced" not in findings


class TestInferenceSlotQuarantined:
    """A slot taken out of service, with the replacements that led there."""

    def test_a_crash_loop_driven_by_lane_replacements_asks_for_a_bundle(self, tmp_path: Path) -> None:
        """The replacement reasons in the window name the CUDA errors behind the crash loop."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _lane_context_fault("18:10:00.000"),
                _replaced("18:10:01.000", 2, "CUDA context fault"),
                _lane_fault_streak("18:11:00.000", resource_faults=0),
                _replaced("18:11:01.000", 2, "fault streak: 3 consecutive faults across 2 models"),
                _lane_context_fault("18:12:00.000"),
                _recovery(
                    "18:12:01.000",
                    2,
                    reason="inference slot quarantined (crash loop: 4 replacements within 300s)",
                    last_state="WAITING_FOR_JOB",
                ),
                _slot_quarantined("18:12:01.500"),
            ),
        )
        finding = findings["inference_slot_quarantined"]
        assert finding.severity is Severity.CRITICAL
        assert finding.headline == (
            'Image process 2 was taken out of service for "crash loop: 4 replacements within 300s".'
        )
        assert "replacement of process 2: inference process replaced (CUDA context fault)" in finding.evidence
        assert "`horde-log bundle`" in finding.action
        assert "lane_fault_rule_misfire" not in findings

    def test_a_quarantine_with_only_crash_reasons_fires_without_the_misfire(self, tmp_path: Path) -> None:
        """Plain crashes fill the window, so neither the bundle request nor the trade-off finding follows."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _commit_exhausted("18:09:50.000"),
                _replaced("18:10:00.000", 2, "crashed or hung"),
                _replaced("18:11:00.000", 2, "crashed or hung"),
                _slot_quarantined("18:12:00.000"),
            ),
        )
        finding = findings["inference_slot_quarantined"]
        assert "horde-log bundle" not in finding.action
        assert "lane_fault_rule_misfire" not in findings

    def test_replacements_outside_the_window_are_not_listed(self, tmp_path: Path) -> None:
        """A replacement more than five minutes before the quarantine did not count toward it."""
        findings = _diagnose(
            tmp_path,
            _lane_log(_replaced("18:00:30.000", 2, "CUDA context fault"), _slot_quarantined("18:12:00.000")),
        )
        finding = findings["inference_slot_quarantined"]
        assert not any("CUDA context fault" in line for line in finding.evidence)
        assert "horde-log bundle" not in finding.action


class TestLaneFaultRuleMisfire:
    """The two lane-replacement trade-offs a maintainer wants operator reports to reveal."""

    def test_a_resource_streak_whose_process_faults_again_fires(self, tmp_path: Path) -> None:
        """Mostly out-of-memory faults and a fresh fault after the replacement read as card pressure."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _lane_fault_streak("18:10:00.000", resource_faults=2),
                _replaced("18:10:01.000", 2, "fault streak: 3 consecutive faults across 2 models"),
                _oom_fault("18:14:00.000", process=2, runtime_error=False),
            ),
        )
        finding = findings["lane_fault_rule_misfire"]
        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "Image process 2 was replaced for mostly out-of-memory faults and failed again afterwards."
        )
        assert "`horde-log bundle`" in finding.action
        assert any(line.startswith("failed again afterwards") for line in finding.evidence)

    def test_a_streak_of_other_faults_does_not_fire(self, tmp_path: Path) -> None:
        """A streak with no resource faults is the process's own failure, whatever follows."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _lane_fault_streak("18:10:00.000", resource_faults=0),
                _replaced("18:10:01.000", 2, "fault streak: 3 consecutive faults across 2 models"),
                _oom_fault("18:14:00.000", process=2, runtime_error=False),
            ),
        )
        assert "inference_lane_replaced" in findings
        assert "lane_fault_rule_misfire" not in findings

    def test_a_resource_streak_that_stays_fixed_does_not_fire(self, tmp_path: Path) -> None:
        """The fault that tripped the streak precedes the replacement, and nothing fails within ten minutes."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _lane_fault_streak("18:10:00.000", resource_faults=3),
                _oom_fault("18:10:00.500", process=2, runtime_error=False),
                _replaced("18:10:01.000", 2, "fault streak: 3 consecutive faults across 2 models"),
                _oom_fault("18:25:00.000", process=2, runtime_error=False),
            ),
        )
        assert "lane_fault_rule_misfire" not in findings

    def test_a_quarantine_after_a_host_caused_context_fault_fires(self, tmp_path: Path) -> None:
        """A context fault within a minute of commit running out took a slot out of service."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _replaced("18:10:00.000", 2, "crashed or hung"),
                _replaced("18:11:00.000", 2, "crashed or hung"),
                _commit_exhausted("18:11:40.000"),
                _lane_context_fault("18:12:00.000"),
                _slot_quarantined("18:12:01.000"),
            ),
        )
        finding = findings["lane_fault_rule_misfire"]
        assert finding.headline == (
            "Image process 2 was taken out of service after a CUDA error that followed system memory running out."
        )
        assert any(line.startswith("Windows ran out of memory to commit 20s before") for line in finding.evidence)
        assert "`horde-log bundle`" in findings["inference_slot_quarantined"].action

    def test_a_context_fault_long_after_commit_ran_out_does_not_fire(self, tmp_path: Path) -> None:
        """Two minutes is too long for the host condition to explain the error."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _commit_exhausted("18:10:00.000"),
                _lane_context_fault("18:12:00.000"),
                _slot_quarantined("18:12:01.000"),
            ),
        )
        assert "inference_slot_quarantined" in findings
        assert "lane_fault_rule_misfire" not in findings


class TestSupervisorChannelLost:
    """The worker's link to its supervisor closing."""

    def test_a_drop_right_after_commit_ran_out_says_so(self, tmp_path: Path) -> None:
        """A commit exhaustion within the minute before the drop is named in the headline."""
        findings = _diagnose(
            tmp_path, _lane_log(_commit_exhausted("18:10:00.000"), _supervisor_dropped("18:10:12.000"))
        )
        finding = findings["supervisor_channel_lost"]
        assert finding.severity is Severity.WARNING
        assert finding.headline == (
            "The worker lost its link to its supervisor at 18:10:12, 12 seconds after system memory ran out."
        )

    def test_a_drop_without_memory_pressure_states_the_time(self, tmp_path: Path) -> None:
        """With no memory shortage the headline gives the time alone and the evidence says none was seen."""
        findings = _diagnose(tmp_path, _lane_log(_supervisor_dropped("18:10:12.000")))
        finding = findings["supervisor_channel_lost"]
        assert finding.headline == "The worker lost its link to its supervisor at 18:10:12."
        assert finding.evidence[-1].startswith("Windows did not run out of memory to commit")

    def test_repeated_drops_are_counted(self, tmp_path: Path) -> None:
        """Several drops read as a count and the first time."""
        findings = _diagnose(
            tmp_path, _lane_log(_supervisor_dropped("18:10:12.000"), _supervisor_dropped("18:30:00.000"))
        )
        assert findings["supervisor_channel_lost"].headline == (
            "The worker lost its link to its supervisor 2 times, first at 18:10:12."
        )


class TestOutOfMemoryCause:
    """The out-of-memory finding telling a broken process apart from a full card."""

    def test_faults_on_one_process_beside_a_working_sibling_name_that_process(self, tmp_path: Path) -> None:
        """Three runtime errors on process 2 while process 1 finishes jobs: the process is broken."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _oom_fault("18:10:00.000", process=2),
                _job_finished("18:10:30.000", process=1),
                _oom_fault("18:11:00.000", process=2),
                _job_finished("18:11:30.000", process=1),
                _oom_fault("18:12:00.000", process=2),
            ),
        )
        finding = findings["oom"]
        assert finding.headline == (
            "Process 2 had 3 of 3 out-of-memory faults while process 1 finished 2 jobs in the same time."
        )
        assert "comes from a failed CUDA call" in finding.action
        assert "`horde-log bundle`" in finding.action
        assert "`max_threads`" not in finding.action

    def test_allocator_faults_on_one_process_still_name_it(self, tmp_path: Path) -> None:
        """Without the runtime error the advice names the broken process in plain terms."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                *(_oom_fault(f"18:1{i}:00.000", process=2, runtime_error=False) for i in range(3)),
                _job_finished("18:11:30.000", process=1),
            ),
        )
        finding = findings["oom"]
        assert "one process failed while others worked" in finding.action
        assert "CUDA runtime error" not in finding.action

    def test_faults_spread_across_processes_keep_the_full_card_advice(self, tmp_path: Path) -> None:
        """Two processes failing alike is the card, even with a third finishing jobs."""
        findings = _diagnose(
            tmp_path,
            _lane_log(
                _oom_fault("18:10:00.000", process=2, runtime_error=False),
                _oom_fault("18:11:00.000", process=3, runtime_error=False),
                _job_finished("18:11:30.000", process=1),
                _oom_fault("18:12:00.000", process=2, runtime_error=False),
                _oom_fault("18:13:00.000", process=3, runtime_error=False),
            ),
        )
        finding = findings["oom"]
        assert finding.headline.startswith("4 out-of-memory faults")
        assert "favours too much work on the card" in finding.action
        assert "`max_threads`" in finding.action

    def test_concentrated_faults_with_no_working_sibling_keep_the_full_card_advice(self, tmp_path: Path) -> None:
        """Nothing else finished, so a full card is not ruled out. The runtime error is still named."""
        findings = _diagnose(
            tmp_path,
            _lane_log(*(_oom_fault(f"18:1{i}:00.000", process=2) for i in range(3))),
        )
        finding = findings["oom"]
        assert finding.headline.startswith("3 out-of-memory faults")
        assert "favours a full card" in finding.action
        assert "can also mean a broken process" in finding.action
        assert "`max_threads`" in finding.action

    def test_the_headline_counts_each_fault_once_and_caps_the_model_list(self, tmp_path: Path) -> None:
        """The drained child message and the per-job line are one fault. Five models read as three and a count."""
        drained = (
            f"2026-06-24 18:09:59.000 | DEBUG    | {_DISPATCHER_SITE}:_dispatch_buffered_message:630 - Received "
            "HordeInferenceResultMessage from process 2: RuntimeError: Pipeline failed to run - declared output "
            "node(s) ['output_image'] produced no results. Model: A. Error: sampler (KSampler): "
            "torch.OutOfMemoryError: CUDA out of memory."
        )
        findings = _diagnose(
            tmp_path,
            _lane_log(
                drained,
                *(
                    _oom_fault(f"18:1{i}:00.000", process=2 + i % 2, runtime_error=False, model=model)
                    for i, model in enumerate("ABCDE")
                ),
            ),
        )
        assert findings["oom"].headline == (
            '5 out-of-memory faults on "A", "B", "C" and 2 more models in processes 2 and 3.'
        )


_OOM_FAULT_JOB = "c0d7c4c8-c1fd-4082-b295-6dbb345f3e45"
"""The job :func:`_oom_fault` names."""


def _lane_job_started(ts: str, job_id: str) -> str:
    """inference_process.start_inference: the inference process's own line opening a job."""
    return (
        f"2026-06-24 {ts} | INFO     | horde_worker_regen.process_management.workers.inference_process:"
        f"start_inference:1344 - Starting inference for job(s) [{job_id}]"
    )


_RESIDENT_LINE_ENDINGS = (
    "no forced eviction",
    "load not forced, ComfyUI may still unload residents for room",
)
"""The endings of hordelib's resident-models line, which differ between hordelib versions."""


def _sampling_beside_residents(
    ts: str,
    *,
    resident_mb: int = 9420,
    ending: str = _RESIDENT_LINE_ENDINGS[0],
) -> str:
    """The comfy_patches._log_sampling_beside_resident_models line in hordelib: a load left beside residents."""
    return (
        f"2026-06-24 {ts} | INFO     | hordelib.execution.comfy_patches:_log_sampling_beside_resident_models:620 - "
        f"Sampling beside resident models: reason=overflow Flux loading 11350 MB with {resident_mb} MB of other "
        f"models resident (FluxClipModel_), free 8120 MB; {ending}"
    )


class TestOutOfMemoryBesideResidentModels:
    """The out-of-memory finding attributing a fault to models hordelib left loaded for its job."""

    def _findings(self, tmp_path: Path, *lane_lines: str) -> dict[str, Finding]:
        bridge = _lane_log(_oom_fault("18:10:00.000", process=2, runtime_error=False))
        return _diagnose(tmp_path, bridge, {"bridge_2.log": "\n".join([_session_start(), *lane_lines])})

    def test_a_fault_after_the_line_in_its_own_job_is_counted_and_named(self, tmp_path: Path) -> None:
        """The resident-models line between the job's start and its fault is reported with its resident MB."""
        finding = self._findings(
            tmp_path,
            _lane_job_started("18:09:50.000", _OOM_FAULT_JOB),
            _sampling_beside_residents("18:09:51.000", resident_mb=1630),
            _sampling_beside_residents("18:09:55.000"),
        )["oom"]
        assert finding.evidence[-2] == (
            '1 of 1 fault loaded the model beside other models kept on the card ("Sampling beside resident models")'
        )
        assert finding.evidence[-1].startswith(
            "job c0d7c4c8 on process 2, 9420 MB resident (FluxClipModel_): 18:09:55"
        )
        assert "stayed loaded on the card" in finding.action
        assert "`horde-log bundle`" in finding.action
        assert "favours" not in finding.action

    @pytest.mark.parametrize("ending", _RESIDENT_LINE_ENDINGS)
    def test_each_ending_of_the_line_is_counted(self, tmp_path: Path, ending: str) -> None:
        """The resident-models line is matched with the ending of either hordelib version."""
        finding = self._findings(
            tmp_path,
            _lane_job_started("18:09:50.000", _OOM_FAULT_JOB),
            _sampling_beside_residents("18:09:55.000", ending=ending),
        )["oom"]
        assert finding.evidence[-1].startswith(
            "job c0d7c4c8 on process 2, 9420 MB resident (FluxClipModel_): 18:09:55"
        )

    def test_a_job_without_the_line_keeps_the_full_card_advice(self, tmp_path: Path) -> None:
        """A lane log with the job's start and no resident-models line adds nothing."""
        finding = self._findings(tmp_path, _lane_job_started("18:09:50.000", _OOM_FAULT_JOB))["oom"]
        assert not any("Sampling beside resident models" in line for line in finding.evidence)
        assert "favours too much work on the card" in finding.action

    def test_a_line_from_an_earlier_job_on_the_lane_is_not_attributed(self, tmp_path: Path) -> None:
        """The lookback stops at the faulting job's start, so a previous job's line does not explain this fault."""
        finding = self._findings(
            tmp_path,
            _lane_job_started("18:09:40.000", "7c9bb27c-0000-4000-8000-000000000000"),
            _sampling_beside_residents("18:09:41.000"),
            _lane_job_started("18:09:50.000", _OOM_FAULT_JOB),
        )["oom"]
        assert not any("Sampling beside resident models" in line for line in finding.evidence)

    def test_the_resident_copy_follows_the_guide(self, tmp_path: Path) -> None:
        """The "Do this" line carrying the resident-models sentence stays within the copy guide."""
        from tests.analysis.test_finding_copy_style import _emit_problems

        finding = self._findings(
            tmp_path,
            _lane_job_started("18:09:50.000", _OOM_FAULT_JOB),
            _sampling_beside_residents("18:09:55.000"),
        )["oom"]
        assert _emit_problems(finding) == []


def test_the_lane_finding_copy_follows_the_guide(tmp_path: Path) -> None:
    """Every variant these findings word per emit reads as the copy guide asks, beyond the one golden fixture."""
    from tests.analysis.test_finding_copy_style import _emit_problems

    logs = [
        _lane_log(_commit_exhausted("18:10:00.000"), _lane_context_fault("18:10:20.000")),
        _lane_log(
            _lane_fault_streak("18:10:00.000", process=3),
            _lane_context_fault("18:11:00.000"),
            _lane_context_fault("18:12:00.000"),
        ),
        _lane_log(
            _lane_context_fault("18:10:00.000"),
            _lane_fault_streak("18:11:00.000", resource_faults=2),
            _oom_fault("18:12:00.000", process=2),
            _commit_exhausted("18:12:30.000"),
            _lane_context_fault("18:12:40.000"),
            _slot_quarantined("18:12:41.000"),
            _slot_quarantined("18:13:41.000", slot=3, reason="crash on start: 3 consecutive failures"),
            _supervisor_dropped("18:14:00.000"),
            _supervisor_dropped("18:15:00.000"),
        ),
        _lane_log(
            *(_oom_fault(f"18:1{i}:00.000", process=2) for i in range(3)), _job_finished("18:11:00.000", process=1)
        ),
        _lane_log(
            *(_oom_fault(f"18:1{i}:00.000", process=2, runtime_error=False) for i in range(3)),
            _job_finished("18:11:00.000", process=1),
            _job_finished("18:11:10.000", process=3),
        ),
        _lane_log(*(_oom_fault(f"18:1{i}:00.000", process=2 + i % 2) for i in range(4))),
    ]
    kinds = {
        FindingKind.OOM,
        FindingKind.INFERENCE_LANE_REPLACED,
        FindingKind.INFERENCE_SLOT_QUARANTINED,
        FindingKind.LANE_FAULT_RULE_MISFIRE,
        FindingKind.SUPERVISOR_CHANNEL_LOST,
    }
    problems: list[str] = []
    for index, log in enumerate(logs):
        session_dir = tmp_path / str(index)
        session_dir.mkdir()
        for finding in _diagnose(session_dir, log).values():
            if finding.kind in kinds:
                problems.extend(f"log {index} {finding.id}: {problem}" for problem in _emit_problems(finding))
    assert not problems, "\n".join(problems)
