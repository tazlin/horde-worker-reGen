"""The logging<->detector contract: every detector must fire on a representative real log signature.

The fragile seam in the triage subsystem is between a detector's regex (in ``detectors.py``) and the
f-string the worker actually logs (scattered across ``process_management/``). Nothing links them, so a
reworded log line can silently retire a detector. This test pins that seam: each detector is paired
with a *golden* log line that mirrors the real emit, and the test asserts the detector fires on it.

It also guards against omission. The no-orphan test fails if a detector is added to
:data:`~horde_worker_regen.analysis.detectors.DETECTORS` without a fixture here, so a new incident
class cannot ship without a representative log signature on record. And the id-convention test pins the
``detect_X`` -> finding-id ``X`` mapping the TUI and CLI both rely on.

The golden lines reuse the helpers in :mod:`tests.analysis.test_detectors` wherever one exists (so the
log format lives in one place), and define the few missing ones here, each annotated with the worker
source that emits it. When a detector stops firing because the worker reworded its log, this is the
test that goes red and names which one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from horde_worker_regen.analysis.detectors import DETECTORS, Detector, Severity
from horde_worker_regen.analysis.finding_kinds import FINDING_SPECS, Finding, FindingKind
from tests.analysis.test_detectors import (
    _ARBITER_WITHHELD_REASON,
    _DISPATCH_BUG_REASON,
    _DISPATCH_NONHEAD_REASON,
    _DISPATCH_RECONCILE_REASON,
    _DISPATCH_WHOLE_CARD_REASON,
    _STARTUP,
    _TEXT_WEDGE_COUNTERS,
    _TRACEBACK,
    _blank_model_quarantine,
    _blank_preload,
    _commit_exhausted,
    _consecutive_pause,
    _device_reading_missing_run,
    _diagnose,
    _dispatch_stall,
    _driver_assert_fault,
    _empty_model_pop,
    _fault_report,
    _full_queue_frozen,
    _give_up,
    _inference_start_retired,
    _job_finished,
    _lane_context_fault,
    _lane_fault_streak,
    _load_failure_recovery,
    _maintenance_pop,
    _managed_text_backend_charged,
    _nvml_mismatch,
    _oom_fault,
    _pop_api_error,
    _pop_claim_engaged,
    _pop_claim_released,
    _post_processing_offer,
    _queue_deadlock,
    _recovery,
    _safety_checked_job,
    _safety_cpu_fallback,
    _safety_job_id,
    _safety_lost_result,
    _safety_requeue,
    _safety_start_escalated,
    _sample_stage_fault,
    _server_slow_abort,
    _slot_quarantined,
    _soft_reset,
    _starvation_diagnostic,
    _supervisor_dropped,
    _text_wedge_hold,
    _whole_card_reserve,
)
from tests.analysis.test_dispatch_detectors import (
    _multi_card_session,
    _safety_stage_session,
    _two_card_intake_session,
)
from tests.analysis.test_dispatch_detectors import _stamp as _lifecycle_stamp
from tests.analysis.test_job_lifecycle import (
    driving_cards,
    inference_dispatched,
    inference_finished,
    inference_lane_started,
    ipc_drain,
    model_preloading,
    model_unloaded,
    popped_job,
    post_process_lane_started,
    preload_cleared,
    safety_lane_started,
    startup_line,
    status_block,
    utilities_lane_started,
)

# --- Golden lines for detectors whose trigger is not already a reusable helper in test_detectors. ---
# Each mirrors a specific worker emit; the source is named so a reworded log line is traceable here.


def _quarantine(ts: str, *, slot: int = 1) -> str:
    """process_lifecycle._quarantine_inference_slot: a slot quarantined after crashing on start."""
    return (
        f"2026-06-24 {ts} | CRITICAL | horde_worker_regen.process_management.lifecycle.process_lifecycle:_quarantine_inference_slot:1182 - "
        f"Inference slot {slot} quarantined (crash on start: 3 consecutive failures before reaching readiness); not respawning it."
    )


def _pools_recovered(ts: str) -> str:
    """process_manager._run_recovery_supervisor: save-our-ship recovered the pool and cleared limp-by."""
    return (
        f"2026-06-24 {ts} | INFO | horde_worker_regen.process_management.process_manager:_run_recovery_supervisor:2062 - "
        "Save-our-ship: pools recovered; restored configured concurrency (limp-by cleared)."
    )


def _abandon_ship(ts: str) -> str:
    """process_manager._give_up_on_wedged_jobs: the worker self-terminates an unrecoverable pool."""
    return (
        f"2026-06-24 {ts} | CRITICAL | horde_worker_regen.process_management.process_manager:_give_up_on_wedged_jobs:2123 - "
        "Save-our-ship: the worker cannot restore a working process pool; abandoning ship"
    )


def _orphan_punt(ts: str, *, job_id: str, stuck_seconds: int = 42) -> str:
    """process_manager._reconcile_orphaned_in_progress_jobs: the in-progress orphan watchdog punting a job."""
    return (
        f"2026-06-25 {ts} | ERROR    | horde_worker_regen.process_management.process_manager:_reconcile_orphaned_in_progress_jobs:1992 - "
        f"Job {job_id} has been in progress with no live inference slot for {stuck_seconds}s; punting it so "
        "the queue can drain (orphaned-job watchdog)."
    )


def _stuck_step(ts: str, *, slot: int = 3, repeats: int = 3060) -> str:
    """process_lifecycle.replace_hung_processes: the stuck-step watchdog reaping a wedged sampling slot."""
    return (
        f"2026-06-26 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:replace_hung_processes:1830 - "
        f"Inference slot {slot} is stuck on a non-advancing sampling step (reported step 24/25 without "
        f"advancing {repeats} times); the ComfyUI generation will not return a result, replacing it "
        f"(stuck-step watchdog)."
    )


def _post_processing_stall(ts: str, *, slot: int = 3) -> str:
    """process_lifecycle._check_and_replace_process: the post-processing-stage watchdog reaping a slot."""
    return (
        f"2026-06-28 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.process_lifecycle:_check_and_replace_process:1618 - "
        f"HordeProcessInfo(process_id={slot}, last_process_state=HordeProcessState.INFERENCE_POST_PROCESSING, "
        f"loaded_horde_model_name=AAM XL AnimeMix) seems to be stuck post processing, replacing it"
    )


def _pp_deferral(ts: str, *, job_id: str) -> str:
    """post_process_orchestrator._has_post_processing_headroom: the admission gate deferring a job."""
    return (
        f"2026-06-24 {ts} | WARNING | horde_worker_regen.process_management.workers.post_process_orchestrator:_has_post_processing_headroom:102 - "
        f"Deferring post-processing for job {job_id}: estimated peak 8533 MB plus reserve 2048 MB exceeds "
        "free VRAM after commitments (6675 MB available on card 0). No idle VRAM reclaim was available."
    )


def _oom(ts: str) -> str:
    """An explicit CUDA out-of-memory fault surfaced from an inference slot."""
    return f"2026-06-24 {ts} | ERROR | x:y:1 - CUDA out of memory. Tried to allocate 2.00 GiB"


def _fd_exhaustion(ts: str, *, slot: int = 3, model: str = "WAI-NSFW-illustrious-SDXL") -> str:
    """message_dispatcher._handle_faulted_inference_result: a job faulted by EMFILE (errno 24).

    Mirrors the real emit: the generic 'Pipeline failed to run ... produced no results' wrapper, the
    faulting model, and the underlying 'Too many open files' the process hit once over RLIMIT_NOFILE.
    """
    return (
        f"2026-06-24 {ts} | WARNING  | horde_worker_regen.process_management.ipc.message_dispatcher:_handle_faulted_inference_result:892 - "
        f"Job 597d4471-b223-4383-b874-86c6a1549594 faulted on process {slot} (RuntimeError: Pipeline failed "
        f"to run - declared output node(s) ['output_image'] produced no results. Model: {model}. Error: "
        f"sampler (KSampler): OSError: [Errno 24] Too many open files: '/proc/meminfo'"
    )


def _pagefile_startup_crash(ts: str, *, process_id: int = 0) -> str:
    """child_crash_capture.write_startup_crash: a safety child refused commit charge by Windows.

    Mirrors the real backstop record: the identity-stamped header, then the traceback whose last line is the
    localized OSError that safetensors raises while mapping the CLIP checkpoint.
    """
    return (
        f"2026-06-24 {ts} | CRITICAL | safety_{process_id}:startup - worker child (os_pid=105816, launch=27) "
        "crashed before its log was ready:\n"
        "Traceback (most recent call last):\n"
        '  File "safetensors\\torch.py", line 359, in load_file\n'
        '    with safe_open(filename, framework="pt", device=device, backend=backend) as f:\n'
        "OSError: Die Auslagerungsdatei ist zu klein, um diesen Vorgang durchzuführen. (os error 1455)\n"
    )


def _no_images(ts: str) -> str:
    """A generic 'no images produced' fault (the swallowed-OOM classification gap)."""
    return f"2026-06-24 {ts} | WARNING | x:y:1 - Job faulted: no images were produced"


def _governor_enter(ts: str, *, name: str = "large_model_reentry") -> str:
    """PopGovernorRegistry: a governor spell opening (the ENTER boundary the dominance detector pairs)."""
    return (
        f"2026-06-24 {ts} | INFO | horde_worker_regen.process_management.scheduling.pop_governor_registry:_default_log:200 - "
        f"Pop governor ENTER: {name} (cooling down before serving any very-large model after the last drained); "
        "expected ~600s"
    )


def _governor_exit(ts: str, *, name: str = "large_model_reentry") -> str:
    """PopGovernorRegistry: a governor spell closing (the EXIT boundary carrying the session totals)."""
    return (
        f"2026-06-24 {ts} | INFO | horde_worker_regen.process_management.scheduling.pop_governor_registry:_default_log:200 - "
        f"Pop governor EXIT: {name} after 10m00s (1x this session, 10m00s total)"
    )


def _startup_line() -> str:
    """The main-process logger-setup line that opens a session (the segmentation boundary)."""
    return f"2026-06-24 18:29:20.000 | DEBUG | hordelib.utils.logger:set_sinks:269 - {_STARTUP}"


def _stage_granted(ts: str, *, process: int = 2) -> str:
    """ClearanceController._clear_stage: a waiting process cleared to upload its weights early."""
    return (
        f"2026-06-24 {ts} | DEBUG | x:y:1 - Clearance lease on device 0: cleared process {process} to stage its "
        "weights ahead of its sample window."
    )


def _sample_granted(ts: str, *, process: int = 2) -> str:
    """ClearanceController._clear: a process cleared into its denoise window."""
    return (
        f"2026-06-24 {ts} | DEBUG | x:y:1 - Clearance lease on device 0: cleared process {process} into its "
        "load-and-sample window."
    )


def _stage_refused(ts: str, *, process: int = 2) -> str:
    """ClearanceController._note_stage_refusal: the scheduler's price refused a waiting process's early upload."""
    return (
        f"2026-06-24 {ts} | DEBUG | x:y:1 - Clearance lease on device 0: stage grant for process {process} refused "
        "by admission."
    )


def _alchemy_already_submitted(ts: str, *, form_id: str) -> str:
    """AlchemyCoordinator._submit_single_form: the horde refused a form's submit as already submitted."""
    return (
        f"2026-11-05 {ts} | WARNING  | horde_worker_regen.process_management.jobs.alchemy_popper:"
        f"_submit_single_form:1702 - Alchemy form {form_id} was already submitted on the horde. Recorded as "
        f"delivered with no reward. Horde response: Processing Generation with ID {form_id} already submitted."
    )


def _bridge(*lines: str) -> str:
    """A single-session bridge log: the startup boundary followed by the given lines."""
    return "\n".join([_startup_line(), *lines])


def _lifecycle_bridge(*lines: str) -> str:
    """A single-session bridge log for the lifecycle-model fixtures, in timestamp order.

    Sorted rather than hand-interleaved: these fixtures assemble several independently-timed streams
    (status prints, IPC drains, per-job lines), and the shared ``YYYY-MM-DD HH:MM:SS.mmm`` prefix makes
    a lexicographic sort chronological. The startup boundary from the same builders leads.
    """
    return "\n".join([startup_line(), *sorted(lines)])


def _lifecycle_job_id(index: int) -> str:
    """A stable synthetic job UUID for the nth job of a lifecycle-model fixture."""
    return f"{index:08x}-0000-4000-8000-000000000000"


def _utilities_bringup_timed_out(ts: str) -> str:
    """utilities_adapter._bringup_loop: the capability service's launcher gave up waiting for health."""
    return (
        f"2026-09-09 {ts} | ERROR    | horde_worker_regen.process_management.lifecycle.utilities_adapter:"
        "_bringup_loop:316 - Image utilities service failed to become healthy: TimeoutError Capability "
        "service did not become healthy within 60.0s."
    )


def _utilities_bringup_healthy(ts: str) -> str:
    """message_dispatcher._dispatch_buffered_message: the lane's own healthy state change, relayed."""
    return (
        f"2026-09-09 {ts} | DEBUG    | horde_worker_regen.process_management.ipc.message_dispatcher:"
        "_dispatch_buffered_message:640 - Received HordeProcessStateChangeMessage from process 2: "
        "Image utilities service healthy"
    )


@dataclass
class Contract:
    """A detector paired with a golden log that must make it fire, and the severity it must report."""

    bridge: str
    severity: Severity
    child_logs: dict[str, str] = field(default_factory=dict)


_REPLACED = "inference process replaced (crashed or hung)"

# One contract per detector, keyed by the detector's function name. The no-orphan test asserts this
# mapping covers every entry in DETECTORS, so a new detector forces a fixture to be added here.
CONTRACTS: dict[str, Contract] = {
    "detect_host_ram_starvation": Contract(
        bridge=_bridge(
            "2026-06-24 18:29:31.000 | INFO | executor:execute_governance_actions:175 - "
            "Host RAM pop hold engaged: available 8000 MB above danger floor 6343 MB, "
            "soft hold 8500 MB, preload 14500 MB, restore 32500 MB; in-flight jobs continue.",
        ),
        severity=Severity.WARNING,
    ),
    "detect_crash_on_start_loop": Contract(
        bridge=_bridge(
            _recovery("18:29:31.000", 1, reason=_REPLACED),
            _recovery("18:29:40.000", 1, reason=_REPLACED),
        ),
        child_logs={"bridge_inference_1_startup.log": _TRACEBACK},
        severity=Severity.CRITICAL,
    ),
    "detect_doomed_pool_no_giveup": Contract(
        bridge=_bridge(_quarantine("18:29:47.000"), _pools_recovered("18:31:00.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_gave_up_clean": Contract(
        bridge=_bridge(_abandon_ship("18:31:20.000")),
        severity=Severity.INFO,
    ),
    "detect_forced_maintenance": Contract(
        bridge=_bridge(_give_up("15:19:08.000", jobs=4), _maintenance_pop("15:19:10.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_pop_governor_dominance": Contract(
        # A 10-minute re-entry-cooldown spell over a ~10.5-minute session: well past the dominance share.
        bridge=_bridge(_governor_enter("18:30:00.000"), _governor_exit("18:40:00.000")),
        severity=Severity.INFO,
    ),
    "detect_post_processing_deferral_starvation": Contract(
        # The same job deferred every scheduling tick with no lane completion afterwards: the
        # admission-gate starvation storm.
        bridge=_bridge(
            *[
                _pp_deferral(
                    f"18:{30 + i // 60}:{i % 60:02d}.000",
                    job_id="4e17ddbd-a9cc-494d-b668-8f6fcb6d08aa",
                )
                for i in range(35)
            ],
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_scheduler_starvation_wedge": Contract(
        bridge=_bridge(
            _starvation_diagnostic("15:18:52.000", starved_seconds=110, free_vram_mb=19179),
            _soft_reset("15:18:43.000"),
            _give_up("15:19:08.000", jobs=4),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_unsatisfiable_head_starvation": Contract(
        # The same head model deferred with no verified progress repeatedly over a >120s window, with no
        # give-up or consecutive-failure pause ever clearing it: the silent, unsatisfiable-head wedge.
        bridge=_bridge(
            _starvation_diagnostic("18:30:00.000", starved_seconds=130, free_vram_mb=19000),
            _starvation_diagnostic("18:32:30.000", starved_seconds=205, free_vram_mb=19100),
            _starvation_diagnostic("18:35:00.000", starved_seconds=280, free_vram_mb=19200),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_slow_generation_drop_spiral": Contract(
        bridge=_bridge(
            _server_slow_abort("06:38:37.000"),
            _server_slow_abort("06:42:12.000"),
            _server_slow_abort("07:03:16.000"),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_multi_card_dispatch_serialization": Contract(
        # Two of eight cards carrying every job while the intake budget's worth of work sits queued on
        # idle lanes that already hold the models it asks for.
        bridge=_multi_card_session(),
        severity=Severity.CRITICAL,
    ),
    "detect_card_idle_behind_other_card_work": Contract(
        # A small card that idles two thirds of each minute while only the large card's jobs wait.
        bridge=_two_card_intake_session(),
        severity=Severity.WARNING,
    ),
    "detect_model_churn": Contract(
        # Twenty dispatches against ten preloads and three preloads cleared before they ran.
        bridge=_lifecycle_bridge(
            *[
                line
                for index in range(20)
                for line in (
                    popped_job(_lifecycle_stamp(10 + index), job_id=_lifecycle_job_id(index), model="Deliberate"),
                    inference_dispatched(_lifecycle_stamp(11 + index), job_id=_lifecycle_job_id(index), process=3),
                    inference_finished(
                        _lifecycle_stamp(12 + index),
                        job_id=_lifecycle_job_id(index),
                        model="Deliberate",
                        process=3,
                        seconds=1.0,
                    ),
                )
            ],
            *[model_preloading(_lifecycle_stamp(200 + i), model=f"Model {i}", process=3) for i in range(10)],
            *[model_unloaded(_lifecycle_stamp(250 + i), model=f"Model {i}", process=3) for i in range(10)],
            *[preload_cleared(_lifecycle_stamp(300 + i), model=f"Model {i}", process=3) for i in range(3)],
        ),
        severity=Severity.WARNING,
    ),
    "detect_lane_placement": Contract(
        # The post-processing lane re-spawned onto card 0, where GPU safety already lives.
        bridge=_lifecycle_bridge(
            driving_cards(_lifecycle_stamp(0), cards=4),
            safety_lane_started(_lifecycle_stamp(1)),
            post_process_lane_started(_lifecycle_stamp(2), process=1, device=2),
            inference_lane_started(_lifecycle_stamp(3), process=3, device=1),
            post_process_lane_started(_lifecycle_stamp(600), process=1, device=0),
        ),
        severity=Severity.WARNING,
    ),
    "detect_inference_slot_retired": Contract(
        # A structural retirement beside the text backend the worker launched, never restored.
        bridge=_bridge(
            _managed_text_backend_charged("01:05:00.000"),
            _inference_start_retired("01:17:51.000", structural=True),
        ),
        severity=Severity.WARNING,
    ),
    "detect_safety_start_escalated_to_cpu": Contract(
        bridge=_bridge(_safety_start_escalated("01:26:33.000")),
        severity=Severity.WARNING,
    ),
    "detect_utilities_lane_bringup_timeout": Contract(
        # The image-utilities lane's health wait expiring twice before the third service answered.
        bridge=_lifecycle_bridge(
            utilities_lane_started(_lifecycle_stamp(0), process=2, device=0),
            _utilities_bringup_timed_out(_lifecycle_stamp(61)),
            utilities_lane_started(_lifecycle_stamp(62), process=2, device=0),
            _utilities_bringup_timed_out(_lifecycle_stamp(123)),
            utilities_lane_started(_lifecycle_stamp(124), process=2, device=0),
            _utilities_bringup_healthy(_lifecycle_stamp(158)),
        ),
        severity=Severity.WARNING,
    ),
    "detect_parent_loop_stall": Contract(
        # A two-minute silence in the IPC drain against a 20s status cadence.
        bridge=_lifecycle_bridge(
            *[
                line
                for tick in range(0, 600, 20)
                for line in status_block(
                    _lifecycle_stamp(tick),
                    lanes=[(3, "WAITING_FOR_JOB", None)],
                    pending=[],
                )
            ],
            *[ipc_drain(_lifecycle_stamp(tick), process=3) for tick in range(0, 600, 2) if not 200 <= tick < 320],
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_safety_stage_stall": Contract(
        bridge=_bridge(_safety_lost_result("13:01:00.000"), _safety_requeue("13:01:46.000")),
        severity=Severity.WARNING,
    ),
    "detect_safety_stage_capacity": Contract(
        # An eight-card fleet finishing a job every two seconds against a 1.2s check, with the
        # finished->safety wait growing past the time the same jobs spent generating.
        bridge=_safety_stage_session(waits=[2.0 + index * 1.5 for index in range(40)]),
        severity=Severity.CRITICAL,
    ),
    "detect_safety_check_cpu_fallback": Contract(
        # Three checks rerun on the CPU that together took longer than the session's five checks on the GPU.
        bridge=_bridge(
            *[
                _safety_checked_job(f"13:0{index}:10.000", job_id=_safety_job_id(index), seconds=0.11)
                for index in range(5)
            ],
            *[
                _safety_checked_job(f"13:1{index}:06.000", job_id=_safety_job_id(100 + index), seconds=5.9)
                for index in range(3)
            ],
        ),
        child_logs={
            "bridge_0.log": "\n".join(
                _safety_cpu_fallback(f"13:1{index}:05.000", job_id=_safety_job_id(100 + index)) for index in range(3)
            ),
        },
        severity=Severity.WARNING,
    ),
    "detect_head_dispatch_stall": Contract(
        bridge=_bridge(_dispatch_stall("13:01:00.000", reason=_DISPATCH_BUG_REASON)),
        severity=Severity.CRITICAL,
    ),
    "detect_residency_reconciliation_holds": Contract(
        # A single reconcile hold over a ~10-minute session: low rate, small parked share, so informational.
        bridge=_bridge(
            _dispatch_stall("18:30:00.000", reason=_DISPATCH_RECONCILE_REASON, parked=11),
            "2026-06-24 18:40:00.000 | INFO | x:y:1 - Submitted generation abcd1234 for 50.00 kudos.",
        ),
        severity=Severity.INFO,
    ),
    "detect_whole_card_convergence_wedge": Contract(
        bridge=_bridge(
            _dispatch_stall(
                "13:01:00.000",
                reason=_DISPATCH_WHOLE_CARD_REASON,
                model="Flux.1-Schnell fp8 (Compact)",
            ),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_whole_card_nonhead_residency_starvation": Contract(
        bridge=_bridge(
            _queue_deadlock("13:00:50.000"),
            _dispatch_stall("13:01:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
            _soft_reset("13:01:30.000"),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_whole_card_residency_churn": Contract(
        bridge=_bridge(
            _whole_card_reserve("07:54:50.000"),
            _whole_card_reserve("07:55:45.000", model="CyberRealistic Pony"),
            _whole_card_reserve("07:57:46.000"),
        ),
        severity=Severity.WARNING,
    ),
    "detect_whole_card_pop_claim_episodes": Contract(
        bridge=_bridge(
            _pop_claim_engaged("07:51:00.000"),
            _pop_claim_released("07:53:00.000", release="the horde had no further work for it"),
        ),
        severity=Severity.INFO,
    ),
    "detect_whole_card_pop_claim_monopoly": Contract(
        # Two claims each run to the cap with another model's head parked behind them.
        bridge=_bridge(
            _pop_claim_engaged("07:51:00.000"),
            _dispatch_stall("07:52:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
            _pop_claim_released("07:54:00.000"),
            _pop_claim_engaged("07:55:00.000"),
            _dispatch_stall("07:56:00.000", reason=_DISPATCH_NONHEAD_REASON, model="Juggernaut XL"),
            _pop_claim_released("07:58:00.000"),
        ),
        severity=Severity.WARNING,
    ),
    "detect_consecutive_failure_pause": Contract(
        bridge=_bridge(_consecutive_pause("15:19:11.000")),
        severity=Severity.WARNING,
    ),
    "detect_text_backend_wedged": Contract(
        bridge=_bridge(_text_wedge_hold("20:05:00.000", relaunch_bound=True, counters=_TEXT_WEDGE_COUNTERS)),
        severity=Severity.CRITICAL,
    ),
    "detect_stuck_inference_step": Contract(
        bridge=_bridge(_stuck_step("09:48:02.000")),
        severity=Severity.WARNING,
    ),
    "detect_post_processing_vram_stall": Contract(
        bridge=_bridge(_post_processing_stall("16:53:42.000")),
        severity=Severity.WARNING,
    ),
    "detect_post_processing_offer_withheld": Contract(
        bridge=_bridge(
            _post_processing_offer("16:54:00.000", "unset"),
            _post_processing_offer("16:55:00.000", "offered", withheld_reason=_ARBITER_WITHHELD_REASON),
            _post_processing_offer("16:59:00.000", "withheld"),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_idle_fill_offer_stuck": Contract(
        bridge=_bridge(
            "2026-06-24 18:00:00.000 | INFO | x:y:1 - Idle-fill armed: head job model m waited 6s for dispatch",
            "2026-06-24 18:00:05.000 | INFO | x:y:1 - Idle-fill offer: rung 1 of 4, 3 model(s) at max_power 32",
            "2026-06-24 18:05:00.000 | INFO | x:y:1 - Status",
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_service_lane_restart_churn": Contract(
        bridge=_bridge(
            *(
                line
                for minute in range(3)
                for line in (
                    f"2026-06-24 18:0{minute}:00.000 | INFO | x:y:1 - Reclaim ladder: stopping the post-processing "
                    "lane to free its VRAM context.",
                    f"2026-06-24 18:0{minute}:02.000 | INFO | x:y:1 - Reclaim ladder: restarting the "
                    "post-processing lane after releasing the card.",
                )
            ),
        ),
        severity=Severity.WARNING,
    ),
    "detect_lane_double_dispatch_signature": Contract(
        bridge=_bridge(
            "2026-06-24 18:00:00.000 | ERROR | x:y:1 - Job 0b1c2d3e not found in jobs_in_progress. Did it fault? "
            "(Process 2)",
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_unpriced_sampling_windows": Contract(
        bridge=_bridge(
            *(
                line
                for minute, process in ((0, 1), (2, 2), (4, 3))
                for line in (
                    f"2026-06-24 18:0{minute}:00.000 | INFO | x:y:1 - Starting inference for job 0b1c2d3e on "
                    f"process {process}",
                    f"2026-06-24 18:0{minute + 1}:00.000 | WARNING | x:y:1 - Clearance lease on device 0: process "
                    f"{process} entered its denoise loop without a recorded grant (unpriced sampling window); "
                    "liveness preserved.",
                )
            ),
        ),
        severity=Severity.WARNING,
    ),
    "detect_stage_outlived_sample_grant": Contract(
        bridge=_bridge(
            _stage_granted("18:00:00.000"),
            _sample_granted("18:01:05.000"),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_stage_refusals": Contract(
        bridge=_bridge(
            _stage_refused("18:00:00.000"),
            "2026-06-24 18:00:00.500 | INFO | x:y:1 - Clearance held for process 2 (WAI-NSFW-illustrious-SDXL): "
            "stage defer; candidate 6600MB (child already holds 2100MB) vs device free 9000MB, available 5200MB, "
            "reserve 1024MB, outstanding reservations 3300MB, noise buffer 500MB; reclaim run: none; outstanding by "
            "unit: none. The staged child waits for room (or samples via its lease-acquire timeout); this repeats "
            "at most once per distinct cause.",
            _sample_granted("18:00:20.000"),
        ),
        severity=Severity.INFO,
    ),
    "detect_oom": Contract(
        bridge=_bridge(_oom("18:00:10.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_inference_lane_replaced": Contract(
        bridge=_bridge(_commit_exhausted("18:40:00.000"), _lane_context_fault("18:40:20.000")),
        severity=Severity.WARNING,
    ),
    "detect_inference_slot_quarantined": Contract(
        bridge=_bridge(_lane_context_fault("18:42:00.000"), _slot_quarantined("18:42:01.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_lane_fault_rule_misfire": Contract(
        bridge=_bridge(
            _lane_fault_streak("18:40:00.000", resource_faults=2),
            _oom_fault("18:44:00.000", process=2, runtime_error=False),
            _job_finished("18:44:30.000", process=1),
        ),
        severity=Severity.WARNING,
    ),
    "detect_supervisor_channel_lost": Contract(
        bridge=_bridge(_commit_exhausted("18:40:00.000"), _supervisor_dropped("18:40:12.000")),
        severity=Severity.WARNING,
    ),
    "detect_file_descriptor_exhaustion": Contract(
        bridge=_bridge(_fd_exhaustion("20:09:24.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_pagefile_exhaustion": Contract(
        bridge=_bridge(_recovery("18:40:00.000", 0, reason="seems to be stuck starting")),
        child_logs={"bridge_safety_0_startup.log": _pagefile_startup_crash("18:35:00.000")},
        severity=Severity.CRITICAL,
    ),
    "detect_accelerator_driver_fault": Contract(
        bridge=_bridge(_nvml_mismatch("18:00:01.000"), _driver_assert_fault("18:00:10.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_device_reading_missing": Contract(
        bridge=_bridge(*_device_reading_missing_run(60)),
        severity=Severity.CRITICAL,
    ),
    "detect_swallowed_oom": Contract(
        bridge=_bridge(_no_images("18:00:10.000")),
        severity=Severity.WARNING,
    ),
    "detect_orphan_wedge": Contract(
        bridge=_bridge(*(_orphan_punt(f"12:0{i}:00.000", job_id=f"job{i}") for i in range(6))),
        severity=Severity.WARNING,
    ),
    "detect_empty_model_pop_cascade": Contract(
        bridge=_bridge(
            _empty_model_pop("18:30:00.000"),
            _blank_preload("18:30:05.000"),
            _blank_model_quarantine("18:30:20.000"),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_preload_kills_child_loop": Contract(
        bridge=_bridge(
            _load_failure_recovery("18:30:00.000", slot=3, model="AlbedoBase XL (SDXL)"),
            _load_failure_recovery("18:31:00.000", slot=4, model="AlbedoBase XL (SDXL)"),
            _load_failure_recovery("18:32:00.000", slot=5, model="AlbedoBase XL (SDXL)"),
        ),
        severity=Severity.CRITICAL,
    ),
    "detect_pop_api_error_dominance": Contract(
        bridge=_bridge(*(_pop_api_error(f"18:3{i}:00.000") for i in range(6))),
        severity=Severity.WARNING,
    ),
    "detect_faulted_job_census": Contract(
        bridge=_bridge(_fault_report("18:31:00.000", job_id="34ce8495-7820-4af5-9723-b411698ff27f")),
        severity=Severity.WARNING,
    ),
    "detect_pop_liveness_full_queue": Contract(
        bridge=_bridge(_full_queue_frozen("18:31:00.000")),
        severity=Severity.CRITICAL,
    ),
    "detect_model_reference_sample_fault": Contract(
        # The parent line only widens the session window to cover the child's fault (child records are
        # windowed to the session they belong to).
        bridge=_bridge("2026-06-25 18:35:00.000 | INFO | x:y:1 - working"),
        child_logs={
            "bridge_5.log": _sample_stage_fault(
                "18:31:00.000",
                job_id="3217e6c9-30f3-4520-a810-672132a362cc",
            ),
        },
        severity=Severity.WARNING,
    ),
    "detect_alchemy_already_submitted": Contract(
        bridge=_bridge(_alchemy_already_submitted("18:31:00.000", form_id="5c3e8f1a-2b4d-4f6e-8a0c-1e3f5a7b9d2c")),
        severity=Severity.INFO,
    ),
    "detect_model_economics": Contract(
        bridge=_bridge(
            "2026-06-24 18:01:00.000 | SUCCESS | x:y:1 - Submitted generation 9c46c418 (model: "
            "WAI-NSFW-illustrious-SDXL) for 22.62 kudos. Job popped 12.98 seconds ago and took 6.55 to generate. "
            "(3.46 kudos/second for the whole batch. 0.4 or greater is ideal)",
        ),
        severity=Severity.INFO,
    ),
    "detect_session_summary": Contract(
        bridge=_bridge(),
        severity=Severity.INFO,
    ),
}


def _finding_id(detector: Detector) -> str:
    """The primary finding id a detector emits, derived from its name (``detect_X`` -> ``X``)."""
    return detector.__name__.removeprefix("detect_")


@pytest.mark.parametrize("detector", DETECTORS, ids=lambda d: d.__name__)
def test_detector_fires_on_its_golden_signature(detector: Detector, tmp_path: Path) -> None:
    """Each detector produces its finding (at the expected severity) from a representative log line.

    This is the live half of the logging<->detector contract: if the worker rewords an emit so a
    detector no longer matches it, the detector's golden line stops firing and this test names it.
    """
    contract = CONTRACTS[detector.__name__]
    findings = _diagnose(tmp_path, contract.bridge, contract.child_logs or None)
    finding_id = _finding_id(detector)
    assert finding_id in findings, f"{detector.__name__} did not fire on its golden signature"
    assert findings[finding_id].severity is contract.severity


@pytest.mark.parametrize("detector", DETECTORS, ids=lambda d: d.__name__)
def test_every_emitted_finding_is_declared(detector: Detector, tmp_path: Path) -> None:
    """Nothing reaches a reader under an undeclared kind or with a cross-reference that goes nowhere.

    The golden signatures drive real detector output, so this checks what is actually emitted rather than
    what the table says: a kind with no spec would fail at render time, and a ``see also:`` naming a kind
    no detector can emit is the dead end the typed field exists to prevent.
    """
    contract = CONTRACTS[detector.__name__]
    for finding in _diagnose(tmp_path, contract.bridge, contract.child_logs or None).values():
        assert finding.kind in FINDING_SPECS, f"{finding.kind} has no spec"
        assert finding.see_also is None or finding.see_also in FINDING_SPECS


def test_every_declared_cross_reference_resolves() -> None:
    """A spec's default ``see_also`` names another kind, never itself."""
    for kind, spec in FINDING_SPECS.items():
        if spec.see_also is None:
            continue
        assert spec.see_also in FINDING_SPECS, f"{kind} points at an unknown kind"
        assert spec.see_also is not kind, f"{kind} points at itself"


def test_the_printed_id_survives_the_json_round_trip() -> None:
    """``finding_to_dict`` prints the kind's value, which is the id the JSON output has always carried."""
    from horde_worker_regen.analysis.triage_report import finding_to_dict

    for kind in FindingKind:
        payload = finding_to_dict(Finding(kind=kind, severity=Severity.INFO, headline="v"))
        assert payload["id"] == kind.value
        assert json.loads(json.dumps(payload))["id"] == kind.value


def test_the_remediation_is_the_invariant_advice_plus_the_measured_part() -> None:
    """A kind's declared advice is always present; the detector's addendum follows it."""
    spec = FINDING_SPECS[FindingKind.OOM]
    assert spec.action, "this test needs a kind whose advice is declared, not per-emit"

    without_addendum = Finding(kind=FindingKind.OOM, severity=Severity.CRITICAL, headline="v")
    assert without_addendum.action == spec.action

    with_addendum = Finding(
        kind=FindingKind.OOM,
        severity=Severity.CRITICAL,
        headline="v",
        action_addendum="Card 2 is the one that faulted.",
    )
    assert with_addendum.action == f"{spec.action} Card 2 is the one that faulted."


def test_a_kind_with_no_declared_advice_renders_only_the_addendum() -> None:
    """Where the whole fix depends on the measurement, nothing is prefixed to it."""
    spec = FINDING_SPECS[FindingKind.SAFETY_STAGE_STALL]
    assert spec.action == "", "this test needs a kind whose advice is written per-emit"

    finding = Finding(
        kind=FindingKind.SAFETY_STAGE_STALL,
        severity=Severity.WARNING,
        headline="v",
        action_addendum="Stabilise the safety process.",
    )
    assert finding.action == "Stabilise the safety process."


def test_an_emit_falls_back_to_the_declared_title_and_cross_reference() -> None:
    """The catalogue name and cross-reference are used unless the emit site words its own."""
    spec = FINDING_SPECS[FindingKind.HEAD_DISPATCH_STALL]
    default = Finding(kind=FindingKind.HEAD_DISPATCH_STALL, severity=Severity.WARNING, headline="v")
    assert default.title == spec.title
    assert default.see_also == spec.see_also

    overridden = Finding(
        kind=FindingKind.HEAD_DISPATCH_STALL,
        severity=Severity.CRITICAL,
        headline="v",
        title_override="Head-of-queue job not dispatching (no blocking gate)",
        see_also=FindingKind.SCHEDULER_STARVATION_WEDGE,
    )
    assert overridden.title == "Head-of-queue job not dispatching (no blocking gate)"
    assert overridden.see_also is FindingKind.SCHEDULER_STARVATION_WEDGE


def test_a_stage_whose_sample_grant_follows_in_time_is_not_reported(tmp_path: Path) -> None:
    """A stage grant answered by its sample grant well inside the acquire timeout is the designed handoff."""
    findings = _diagnose(tmp_path, _bridge(_stage_granted("18:00:00.000"), _sample_granted("18:00:05.000")))
    assert "stage_outlived_sample_grant" not in findings


def test_stages_that_were_all_granted_report_no_refusals(tmp_path: Path) -> None:
    """Jobs that each loaded early leave nothing to report about refusals."""
    findings = _diagnose(
        tmp_path,
        _bridge(
            _stage_granted("18:00:00.000"),
            _sample_granted("18:00:05.000"),
            _stage_granted("18:00:30.000", process=3),
            _sample_granted("18:00:40.000", process=3),
        ),
    )
    assert "stage_refusals" not in findings


def test_the_already_submitted_note_counts_every_refusal_in_the_session(tmp_path: Path) -> None:
    """Each alchemy submit refused as already submitted adds one to the count in the headline."""
    findings = _diagnose(
        tmp_path,
        _bridge(
            _alchemy_already_submitted("18:31:00.000", form_id="5c3e8f1a-2b4d-4f6e-8a0c-1e3f5a7b9d2c"),
            _alchemy_already_submitted("18:32:00.000", form_id="7d1b9e2c-4a6f-4c8e-9b0d-2f4a6c8e0b1d"),
        ),
    )
    assert "refused 2 alchemy submits as already submitted" in findings["alchemy_already_submitted"].headline


def test_a_session_without_already_submitted_refusals_has_no_note(tmp_path: Path) -> None:
    """A session where the horde refused no alchemy submit as already submitted gets no note."""
    findings = _diagnose(tmp_path, _bridge())
    assert "alchemy_already_submitted" not in findings


def test_every_detector_has_a_contract_fixture() -> None:
    """No detector ships without a golden-signature fixture (the omission guard).

    Adding a detector to ``DETECTORS`` without a contract here fails this test, forcing the author to
    record the log signature the detector keys off, which is the single manual step the contract requires.
    """
    registered = {detector.__name__ for detector in DETECTORS}
    assert registered == set(CONTRACTS), {
        "detectors_missing_a_fixture": sorted(registered - set(CONTRACTS)),
        "fixtures_for_unknown_detectors": sorted(set(CONTRACTS) - registered),
    }
