"""The registry of worker log lines the analysis package parses, and the contract that keeps it honest.

Every regex in this package that reads a line the worker emits is an invisible contract with an f-string
in ``process_management/``: nothing links the two, so a reworded emit silently retires the parser and the
triage tool goes quiet about a defect it used to name. This module makes that contract a single table.

Each :class:`LogSignature` names the pattern, the ``module:function`` that emits the line, and a literal
sample copied from a real worker log. Two tests drive off the table rather than off scattered constants:
a literal pin (every pattern still matches its recorded sample) and a contract test that runs the worker
through its dry-run flow and asserts the patterns match the log that run actually produced. A signature
whose line a dry run cannot produce says so in ``dry_run_reason`` and is covered by the literal pin alone.

Consumers import the compiled patterns from here (``SIGNATURES["popped_job"].pattern``) rather than
compiling their own, so a new parser cannot be added without a registered sample and an emitter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from horde_worker_regen.process_management.workers.safety_process import SafetyEvaluationStage
from horde_worker_regen.run_root import AbortSentinelKind, abort_sentinel_name


@dataclass(frozen=True)
class LogSignature:
    """Represents one worker log line the analysis package parses, and where the worker emits it."""

    name: str
    pattern: re.Pattern[str]
    emitter: str
    """``module:function`` of the emitting site in ``horde_worker_regen``.

    A line the worker does not emit itself names the program that does in place of the module
    (``hordelib.comfy.model_management:free_memory``, ``koboldcpp.llama.cpp:load_tensors``). The contract
    is the same one either way: the pattern is pinned to a sample from that program's real output, and the
    entry says where to look when a release reworded the line."""
    sample: str
    """A literal message (the part after loguru's ``location - `` prefix) copied from a real worker log."""
    dry_run_reason: str = ""
    """Why the dry-run contract test cannot exercise this line, or an empty string when it can.

    A non-empty value exempts the signature from the dry-run assertion; the literal pin still applies."""
    field_of: str | None = None
    """The signature this one parses a field out of, for patterns that read a fragment rather than a line."""

    @property
    def dry_run_reachable(self) -> bool:
        """Whether a dry-run harness run is expected to emit this line."""
        return not self.dry_run_reason


def _signature(
    name: str,
    pattern: str,
    *,
    emitter: str,
    sample: str,
    dry_run_reason: str = "",
    field_of: str | None = None,
    flags: re.RegexFlag = re.NOFLAG,
) -> LogSignature:
    """Compile and describe one registry entry."""
    return LogSignature(
        name=name,
        pattern=re.compile(pattern, flags),
        emitter=emitter,
        sample=sample,
        dry_run_reason=dry_run_reason,
        field_of=field_of,
    )


_NO_FAULT = "the dry-run contract scenario completes every job, so nothing faults"
_NOT_DETERMINISTIC = (
    "reachable only through a scheduling race a short deterministic run cannot be relied on to produce"
)
_SAFETY_PLACEMENT_NOT_EXERCISED = "the dry-run harness never pauses or restores the safety process's GPU placement"
_UTILITIES_LANE_NOT_EXERCISED = (
    "the image-utilities lane runs an out-of-venv capability service the dry-run harness does not launch"
)
_UTILITIES_LANE_NOT_WANTED = (
    "the image-utilities lane starts only for work it serves, and the dry-run contract scenario does not include a "
    "background strip, ControlNet job or lane-bound alchemy form"
)
_WHOLE_CARD_NOT_EXERCISED = (
    "reachable only with a whole-card-class model (e.g. Flux fp8) and a multi-process pool, which the "
    "dry-run harness's fake models never trigger"
)
_MULTI_CARD_NOT_EXERCISED = (
    "reachable only on a worker with two or more cards where one card's achievable ceiling is below a job another "
    "card can seat, which the dry-run harness's fake models never produce"
)
_MALFORMED_POP_NOT_EXERCISED = "the dry-run harness never synthesizes a malformed pop response with a blank model name"
_OFFER_NEVER_WITHHELD = (
    "the dry-run harness offers post-processing from its first pop and never withholds it, so neither edge occurs"
)
_EARLIER_WORKER_VERSIONS_ONLY = (
    "emitted only by earlier worker versions, whose free-VRAM headroom gate this codebase no longer has"
)
_HORDELIB_READOUT_NOT_EXERCISED = (
    "the dry-run harness's fake inference children never call hordelib's free-VRAM readout"
)
_CHILD_LOG_NOT_READ = "written to an inference process's log, and the dry-run contract reads only the parent's log"
_SAFETY_DEVICE_MEMORY_NOT_EXHAUSTED = (
    "written to the safety process's log when the device runs out of memory under it, and the dry-run "
    "contract reads only the parent's log beside a fake safety process that allocates nothing on a device"
)
_TEXT_BACKEND_NOT_LAUNCHED = (
    "printed once by the text backend into its own `logs/text_backend.log`, which a dry run never launches"
)
_TEXT_FLOW_NOT_EXERCISED = "the dry-run contract scenario serves image jobs only, so the text flow never runs"
_IDLE_FILL_NOT_ARMED = "the dry-run harness never leaves a head job waiting long enough to arm the idle-fill breaker"
_RECLAIM_HOLD_NOT_EXERCISED = "the dry-run harness never pauses a lane for VRAM, so no lane restore is held"
_LANE_MEASUREMENTS_NOT_SENT = (
    "the dry-run post-processing lane runs no chain and sends no measurements, so the finish line is the short form"
)
_RUN_NOT_ABORTED = "a completed dry run ends through a graceful shutdown; only an abort writes the sentinel file"
_CONTROL_LOOP_NOT_FAULTED = "a completed dry run's control loop raises nothing, so the line never follows"
_DEFERRED_GPU_START_NOT_EXERCISED = (
    "the dry-run harness's fake children report no free-VRAM reading that falls short of a GPU start, so no "
    "start is ever deferred"
)

_RAM_NOT_EXERCISED = "the dry-run harness never drives the host below its RAM requirements"
_CLEARANCE_LEASE_NOT_EXERCISED = (
    "the dry-run harness runs with the clearance lease off, so no stage or sample grant is decided or logged"
)

_ABORT_SENTINEL_NAMES_PATTERN = "|".join(re.escape(abort_sentinel_name(kind)) for kind in AbortSentinelKind)
_SAFETY_EVALUATION_STAGES_PATTERN = "|".join(re.escape(stage.value) for stage in SafetyEvaluationStage)

_SIGNATURE_LIST: list[LogSignature] = [
    _signature(
        "host_ram_pop_hold",
        r"Host RAM pop hold (?P<edge>engaged|released): available (?P<available>[\d.]+) MB "
        r"(?:\(commit-bound; physical (?P<physical>[\d.]+) MB\) )?"
        r"(?:above|below) danger floor (?P<floor>[\d.]+) MB, "
        r"(?:(?:hold margin (?P<legacy_margin>[\d.]+) MB above the floor while work is in flight)|"
        r"(?:soft hold (?P<soft>[\d.]+) MB, preload (?P<preload>[\d.]+) MB, restore (?P<restore>[\d.]+) MB))",
        emitter="process_management.scheduling.admission.executor:execute_governance_actions",
        sample="Host RAM pop hold engaged: available 8000 MB (commit-bound; physical 30000 MB) above danger floor "
        "6343 MB, "
        "soft hold 8500 MB, preload 14500 MB, restore 32500 MB; in-flight jobs continue.",
        dry_run_reason=_RAM_NOT_EXERCISED,
    ),
    _signature(
        "ram_preload_defer",
        r"RAM budget deferring preload of (?P<model>.+?): job needs ~(?P<charge>[\d.]+) MB "
        r"\+ (?P<reserve>[\d.]+) MB reserve vs (?P<available>[\d.]+) MB available",
        emitter="process_management.scheduling.inference_scheduler:_apply_ram_verdict",
        sample="RAM budget deferring preload of AlbedoBase XL: job needs ~12600 MB + 8192 MB reserve "
        "vs 14410 MB available: does NOT fit. Reclaiming idle RAM.",
        dry_run_reason=_RAM_NOT_EXERCISED,
    ),
    _signature(
        "ram_ceiling_reclaim",
        r"Inference process (?P<process>\d+) holds (?P<resident>[\d.]+) MB RAM "
        r"\(>= the (?P<ceiling>[\d.]+) MB per-process ceiling\).*?; (?P<action>draining|recycling) it",
        emitter="process_management.scheduling.admission.executor:execute_governance_actions",
        sample="Inference process 3 holds 18662 MB RAM (>= the 18432 MB per-process ceiling); "
        "recycling it to return the retained RAM to the OS.",
        dry_run_reason=_RAM_NOT_EXERCISED,
    ),
    _signature(
        "ram_creep_cycle",
        r"Idle process (?P<process>\d+) holds \d+ bytes \(above the creep-containment ceiling\); cycling it",
        emitter="process_management.scheduling.inference_scheduler:_replace_stale_ram_unload_process",
        sample="Idle process 3 holds 19568697344 bytes (above the creep-containment ceiling); "
        "cycling it to return the crept RAM to the OS.",
        dry_run_reason=_RAM_NOT_EXERCISED,
    ),
    # --- Per-job lifecycle ---
    _signature(
        "popped_job",
        r"Popped job (?P<job>[0-9a-fA-F-]{8,}) \((?P<emps>\d+) eMPS\) "
        r"\(model: (?P<model>.+?), batch: (?P<batch>\d+), loras: (?P<loras>\w+), post_processing: (?P<post>\w+)\)",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample=(
            "Popped job 019546e7-4a4a-4eea-afd6-d41078e14ac7 (35 eMPS) "
            "(model: NatViS, batch: 1, loras: False, post_processing: False)"
        ),
    ),
    _signature(
        "job_queue",
        r"^Job queue: (?P<body>.*)$",
        emitter="process_management.jobs.job_popper:_enqueue_popped_job",
        sample="Job queue: <3ef78e3d: NTR MIX IL-Noob XL>, <a5477739: Z-Image-Turbo>, <019546e7: NatViS>",
    ),
    _signature(
        "inference_dispatched",
        r"Starting inference for job (?P<job>[0-9a-fA-F]{8}) on process (?P<process>\d+)",
        emitter="process_management.scheduling.inference_scheduler:start_inference",
        sample="Starting inference for job f5fd3c31 on process 10",
    ),
    _signature(
        "inference_child_job_started",
        r"Starting inference for job\(s\) \[(?P<jobs>[^\]]*)\]",
        emitter="process_management.workers.inference_process:start_inference",
        sample="Starting inference for job(s) [85dd5d68-02c5-475e-9d28-d8b9deba969e]",
        dry_run_reason=_CHILD_LOG_NOT_READ,
    ),
    _signature(
        "inference_finished",
        r"Inference finished for job (?P<job>[0-9a-fA-F]{8}) \((?P<model>.+?)\) on process (?P<process>\d+)\. "
        r"It took (?P<seconds>[\d.]+) seconds",
        emitter="process_management.ipc.message_dispatcher:_handle_inference_result",
        sample=(
            "Inference finished for job 11cad94a (WAI-NSFW-illustrious-SDXL) on process 7. It took 6.58 "
            "seconds, finishing at 3.42 iterations per second and reported 1 faults."
        ),
    ),
    _signature(
        "safety_checked",
        r"Job (?P<job>[0-9a-fA-F-]{8,}) had (?P<censored>\d+) images censored and took "
        r"(?P<seconds>[\d.]+) seconds to check safety",
        emitter="process_management.ipc.message_dispatcher:_handle_safety_result",
        sample=(
            "Job 9c46c418-81a8-4727-b8c5-495da36f9efd had 0 images censored and took 0.11 seconds to check safety"
        ),
    ),
    _signature(
        "submitted_generation",
        r"Submitted generation (?P<job>[0-9a-fA-F]{8}) \(model: (?P<model>.+?)\) for (?P<kudos>[\d.-]+) kudos\. "
        r"Job popped (?P<popped_ago>[\d.]+) seconds ago and took (?P<generate>[\d.]+) to generate",
        emitter="process_management.jobs.job_submitter:submit_single_generation",
        sample=(
            "Submitted generation 9c46c418 (model: WAI-NSFW-illustrious-SDXL) for 22.62 kudos. Job popped "
            "12.98 seconds ago and took 6.55 to generate. (3.46 kudos/second for the whole batch. 0.4 or "
            "greater is ideal)"
        ),
        dry_run_reason="dry_run_skip_api completes the submit before the success line is reached",
    ),
    _signature(
        "job_faulted_on_process",
        r"Job (?P<job>[0-9a-fA-F-]{8,}) faulted on process (?P<process>\d+)",
        emitter="process_management.ipc.message_dispatcher:_handle_faulted_inference_result",
        sample=(
            "Job 597d4471-b223-4383-b874-86c6a1549594 faulted on process 3 (RuntimeError: Pipeline failed to "
            "run - declared output node(s) ['output_image'] produced no results."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "fault_reported",
        r"(?P<job>[0-9a-fA-F-]{8,}) faulted\. Reported fault to the horde\.",
        emitter="process_management.jobs.job_submitter:submit_single_generation",
        sample=(
            "350f913e-522a-4284-a5bb-0c7feefdfa3f faulted. Reported fault to the horde. Job popped 168.92 "
            "seconds ago and took 0.00 to generate."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "batch_ids",
        r"^All Batch IDs: \[(?P<ids>[^\]]*)\]",
        emitter="process_management.scheduling.inference_scheduler:_log_job_dispatch_details",
        sample=(
            "All Batch IDs: [7c8e526a-f055-420a-945e-e58784b93539, ac2168ef-06e5-495d-919a-7d33fde18d80, "
            "621f784a-480d-4e18-a4a9-43f2b8f815e2]"
        ),
    ),
    _signature(
        "batch_id_entry",
        r"[0-9a-fA-F]{8}-[0-9a-fA-F-]+",
        emitter="process_management.scheduling.inference_scheduler:_log_job_dispatch_details",
        sample="7c8e526a-f055-420a-945e-e58784b93539",
        field_of="batch_ids",
    ),
    _signature(
        "line_skip",
        r"Job (?P<job>[0-9a-fA-F-]{8,}) skipped the line \((?P<reason>[^)]+)\) and will run on process "
        r"(?P<process>\d+) ahead of job (?P<displaced>[0-9a-fA-F-]{8,})",
        emitter="process_management.scheduling.inference_scheduler:start_inference",
        sample=(
            "Job 6cf4693b-7af8-44c0-95b6-faf5a6df4658 skipped the line (diversity) and will run on process 13 "
            "ahead of job 272bdef7-0d3d-4d00-9a57-7de568abd5df: the displaced job's process is busy sampling "
            "its own model."
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    # --- Lane placement ---
    _signature(
        "inference_lane_started",
        r"Starting inference process on PID (?P<process>\d+) \(device (?P<device>\d+)\)",
        emitter="process_management.lifecycle.process_lifecycle:_start_inference_process",
        sample="Starting inference process on PID 3 (device 0)",
    ),
    _signature(
        "post_process_lane_started",
        r"Started post-process process \(id: (?P<process>\d+), device_index: (?P<device>\d+)\)",
        emitter="process_management.lifecycle.process_lifecycle:start_post_process_processes",
        sample="Started post-process process (id: 1, device_index: 1)",
    ),
    _signature(
        "utilities_lane_started",
        r"Started image utilities process \(id: (?P<process>\d+), device_index: (?P<device>\d+)\)",
        emitter="process_management.lifecycle.process_lifecycle:start_utilities_processes",
        sample="Started image utilities process (id: 2, device_index: 1)",
        dry_run_reason=_UTILITIES_LANE_NOT_WANTED,
    ),
    _signature(
        "utilities_bringup_failed",
        r"Image utilities service failed to become healthy: (?P<error>\S+)",
        emitter="process_management.lifecycle.utilities_adapter:_bringup_loop",
        sample=(
            "Image utilities service failed to become healthy: TimeoutError Capability service did not "
            "become healthy within 60.0s."
        ),
        dry_run_reason=_UTILITIES_LANE_NOT_EXERCISED,
    ),
    _signature(
        "utilities_bringup_healthy",
        r"from process (?P<process>\d+): Image utilities service healthy",
        emitter="process_management.lifecycle.utilities_adapter:_bringup_loop",
        sample="Received HordeProcessStateChangeMessage from process 2: Image utilities service healthy",
        dry_run_reason=_UTILITIES_LANE_NOT_EXERCISED,
    ),
    _signature(
        "safety_lane_started",
        r"Started safety process \(id: (?P<process>\d+)\)",
        emitter="process_management.lifecycle.process_lifecycle:start_safety_processes",
        sample="Started safety process (id: 0)",
    ),
    _signature(
        "auxiliary_lane_safety_sharing",
        r"The safety process and the (?P<lanes>.+?) lane\(s\) now share device (?P<device>\d+)",
        emitter="process_management.lifecycle.process_lifecycle:_note_auxiliary_lane_safety_sharing",
        sample=(
            "The safety process and the post-processing lane(s) now share device 1; the lane(s) stay on "
            "the card they were placed on."
        ),
        dry_run_reason=(
            "edge-triggered when safety returns to a card a pinned auxiliary lane already holds, which "
            "needs a pause and restore of the safety process on a multi-card host; the dry-run harness "
            "does neither"
        ),
    ),
    # --- Configuration ---
    _signature(
        "image_models_unconfigured",
        r"No models_to_load in bridgeData\.yaml; loading the default top 2 models\.",
        emitter="bridge_data.load_config:_apply_default_image_models",
        sample="No models_to_load in bridgeData.yaml; loading the default top 2 models.",
        dry_run_reason="the dry-run harness builds its config with a model list, never through the config loader",
    ),
    # --- Worker-wide shape ---
    _signature(
        "driving_cards",
        r"Driving (?P<cards>\d+) cards, .*?Worker-wide intake budget: (?P<intake>\d+) job\(s\) held at once "
        r"\((?P<per_card>.*?)\)\.",
        emitter="process_management.process_manager:_build_card_runtimes",
        sample=(
            "Driving 8 cards, each with its own inference process pool; max_threads/queue_size apply per "
            "card. Worker-wide intake budget: 8 job(s) held at once (card 0: 1 process(es), intake 1, card "
            "1: 1 process(es), intake 1)."
        ),
    ),
    _signature(
        "per_card_intake",
        r"card (?P<device>\d+): (?P<processes>\d+) process\(es\), intake (?P<intake>\d+)",
        emitter="process_management.process_manager:_build_card_runtimes",
        sample="card 0: 1 process(es), intake 1",
        field_of="driving_cards",
    ),
    _signature(
        "per_card_concurrency",
        r"Resolved per-card concurrency: \{(?P<body>.*)\}",
        emitter="process_management.process_manager:_build_card_runtimes",
        sample=(
            "Resolved per-card concurrency: {0: CardConcurrency(target_process_count=1, "
            "max_concurrent_inference=1, inference_semaphore_size=1, vae_decode_semaphore_size=1, "
            "gpu_sampling_lease_slots=1, gpu_sampling_lease_tail_overlap=False)}"
        ),
    ),
    _signature(
        "per_card_concurrency_entry",
        r"(?P<device>\d+): CardConcurrency\(target_process_count=(?P<processes>\d+)",
        emitter="process_management.process_manager:_build_card_runtimes",
        sample="0: CardConcurrency(target_process_count=1",
        field_of="per_card_concurrency",
    ),
    # --- Model movement ---
    _signature(
        "model_preloading",
        r"Preloading model (?P<model>.+?) on process (?P<process>\d+)$",
        emitter="process_management.scheduling.inference_scheduler:_send_preload",
        sample="Preloading model Z-Image-Turbo on process 10",
    ),
    _signature(
        "model_unloaded",
        r"Process (?P<process>\d+) unloaded model (?P<model>.+)$",
        emitter="process_management.ipc.message_dispatcher:_handle_model_state_change",
        sample="Process 10 unloaded model WAI-NSFW-illustrious-SDXL",
    ),
    _signature(
        "preload_cleared",
        r"Clearing preloaded model (?P<model>.+?) from process (?P<process>\d+) as it is no longer needed",
        emitter="process_management.scheduling.inference_scheduler:preload_models",
        sample="Clearing preloaded model WAI-NSFW-illustrious-SDXL from process 3 as it is no longer needed",
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    _signature(
        "displaced_entry_expired",
        r"Expiring displaced entry for (?P<model>.+?) on process (?P<process>\d+): the slot now holds "
        r"(?P<holds>.+?)\.",
        emitter="process_management.scheduling.inference_scheduler:_expire_stale_model_map_entries",
        sample=(
            "Expiring displaced entry for WAI-NSFW-illustrious-SDXL on process 10: the slot now holds Z-Image-Turbo."
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    _signature(
        "model_loading",
        r"Process (?P<process>\d+) is loading model (?P<model>.+)$",
        emitter="process_management.ipc.message_dispatcher:_handle_model_state_change",
        sample="Process 10 is loading model Z-Image-Turbo",
    ),
    _signature(
        "model_moved_to_system_ram",
        r"Process (?P<process>\d+) moved model (?P<model>.+?) to system RAM\.",
        emitter="process_management.ipc.message_dispatcher:_handle_model_state_change",
        sample="Process 5 moved model Nova Anime XL to system RAM. ",
    ),
    # --- Status block. The lane lines are printed by the status reporter but built by the process map,
    # so a reword can come from either: the reporter owns the indent and the print, the map owns the
    # text after it. ---
    _signature(
        "status_header",
        r"^\^{10,}\s*$",
        emitter="reporting.status_reporter:print_status",
        sample="^" * 80,
    ),
    _signature(
        "status_inference_lane",
        r"^\s{2}Process (?P<process>\d+) \((?P<state>[^)]*)\) "
        r"\((?:<u>(?P<model>.*?)</u>[^)]*|(?P<no_model>No model loaded))\)",
        emitter="process_management.lifecycle.process_map:get_process_info_strings",
        sample=(
            "  Process 3 (WAITING_FOR_JOB) (<u>Rev Animated</u> stable_diffusion_1)) <fg #7b7d7d>"
            "[last message: 0.0 secs ago: START_INFERENCE heartbeat delta: 0.13]</>"
        ),
    ),
    _signature(
        "status_aux_lane",
        r"^\s{2}Process (?P<process>\d+): \((?P<role>SAFETY|POST_PROCESS|UTILITIES)\) (?P<state>[A-Z_]+)",
        emitter="process_management.lifecycle.process_map:get_process_info_strings",
        sample="  Process 1: (POST_PROCESS) WAITING_FOR_JOB  <fg #7b7d7d>vram 0 MB reserved (0 live)</>",
    ),
    _signature(
        "status_sampling_state",
        r"^(?P<percent>\d+)% of (?P<steps>\d+) steps using (?P<sampler>\S+)",
        emitter="process_management.lifecycle.process_map:get_process_info_strings",
        sample="63% of 30 steps using k_euler_a",
        dry_run_reason="the fake inference children report no per-step sampling progress",
        field_of="status_inference_lane",
    ),
    _signature(
        "status_jobs",
        r"^\s{2}Jobs: (?P<body>.*)$",
        emitter="reporting.status_reporter:_print_job_info",
        sample="  Jobs: <3ef78e3d: NTR MIX IL-Noob XL>, <a5477739: Z-Image-Turbo>",
    ),
    _signature(
        "queue_entry",
        r"<(?P<job>[^:>]{1,12}): (?P<model>.*?)>(?=, <|$)",
        emitter="reporting.status_reporter:_print_job_info",
        sample="<3ef78e3d: NTR MIX IL-Noob XL>, <a5477739: Z-Image-Turbo>",
        field_of="status_jobs",
    ),
    # --- Parent loop ---
    _signature(
        "ipc_drain",
        r"Received (?P<message_type>\w+) from process (?P<process>\d+)",
        emitter="process_management.ipc.message_dispatcher:_dispatch_buffered_message",
        sample="Received HordeInferenceResultMessage from process 7: 3.42 iterations per second",
    ),
    _signature(
        "abort_sentinel_found",
        rf"Found (?:{_ABORT_SENTINEL_NAMES_PATTERN}) file",
        emitter="process_management.process_manager:_process_control_loop",
        sample="Found .abort_benchmark file; aborting immediately",
        dry_run_reason=_RUN_NOT_ABORTED,
    ),
    _signature(
        "control_loop_crash",
        r"Unexpected error in control loop; shutting down gracefully: (?P<error>.+)",
        emitter="process_management.process_manager:_process_control_loop",
        sample="Unexpected error in control loop; shutting down gracefully: deque mutated during iteration",
        dry_run_reason=_CONTROL_LOOP_NOT_FAULTED,
    ),
    # --- Recovery supervisor (save-our-ship) ---
    _signature(
        "quarantine",
        r"quarantined \(crash on start",
        emitter="process_management.lifecycle.process_lifecycle:_replace_inference_process",
        sample=(
            "Inference slot 3 quarantined (crash on start: 4 consecutive failures before reaching "
            "readiness); not respawning it."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "soft_reset",
        r"Save-our-ship soft reset",
        emitter="process_management.lifecycle.worker_recovery_coordinator:perform_soft_reset",
        sample="Save-our-ship soft reset #1: rebuilding process pools after repeated crash/hang recoveries.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "dispatch_hold_deferral_end",
        r"Recovery stopped deferring to the head's dispatch hold: (?P<ended>.+?), so the wedge assessment reads "
        r"the queue on its own terms again",
        emitter="process_management.lifecycle.worker_recovery_coordinator:_note_dispatch_hold_deferral",
        sample=(
            "Recovery stopped deferring to the head's dispatch hold: the hold has no remedy left after 34s, so the "
            "wedge assessment reads the queue on its own terms again."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "pools_recovered",
        r"pools recovered.*limp-by cleared",
        emitter="process_management.lifecycle.worker_recovery_coordinator:run_recovery_supervisor",
        sample="Save-our-ship: pools recovered (soft-reset episode cleared, limp-by cleared).",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "abandon_ship",
        r"abandoning ship|cannot restore a working process pool",
        emitter="process_management.lifecycle.worker_recovery_coordinator:run_recovery_supervisor",
        sample=(
            "Save-our-ship: the worker cannot restore a working process pool after repeated soft resets; "
            "abandoning ship (the last resort) rather than spinning indefinitely."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "give_up",
        r"gave up on (\d+) unservable job",
        emitter="process_management.lifecycle.worker_recovery_coordinator:give_up_on_wedged_jobs",
        sample=(
            "Save-our-ship: gave up on 4 unservable job(s) (scheduler wedged with idle processes (queue "
            "deadlock)) and reported them faulted so the horde reissues them."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "giveup_copy_retire",
        r"Save-our-ship: gave up on (?P<model>.+?) job (?P<job>\S+), so process (?P<process>\d+)'s copy on device "
        r"(?P<device>\d+) is unloaded from RAM",
        emitter="process_management.scheduling.inference_scheduler:retire_copy_pinning_given_up_job",
        sample=(
            "Save-our-ship: gave up on Flux.1-Schnell fp8 (Compact) job 8dc9287e, so process 1's copy on device 1 "
            "is unloaded from RAM and the next job of the model is placed by preload."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "soft_reset_held_for_boot",
        r"Save-our-ship: holding the soft reset while a replacement child is still alive and booting "
        r"\(boot elapsed (?P<boot_elapsed>\d+)s, hard cap (?P<hard_cap>\d+)s\)",
        emitter="process_management.lifecycle.recovery_supervisor:RecoverySupervisor.evaluate",
        sample=(
            "Save-our-ship: holding the soft reset while a replacement child is still alive and booting (boot "
            "elapsed 47s, hard cap 120s). Rebuilding the pool now would replace the replacement."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "dispatch_hold_deferral_start",
        r"Recovery is deferring to the head's dispatch hold \(held (?P<held>\d+)s of a (?P<bound>\d+)s liveness "
        r"bound\): the residency gate is (?P<activity>.+?), so the idle card with pending work is not a wedge yet",
        emitter="process_management.lifecycle.worker_recovery_coordinator:_note_dispatch_hold_deferral",
        sample=(
            "Recovery is deferring to the head's dispatch hold (held 44s of a 190s liveness bound): the residency "
            "gate is waiting on its measured-load probe, so the idle card with pending work is not a wedge yet."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    # --- Inference process replacement ---
    _signature(
        "inference_lane_cuda_context_fault",
        r"Inference process (?P<process>\d+) failed a job on (?P<model>.*?) with a CUDA runtime error and will be "
        r"replaced\.",
        emitter="process_management.lifecycle.process_lifecycle:record_inference_lane_outcome",
        sample=(
            "Inference process 2 failed a job on Anima-Turbo-v1.1 with a CUDA runtime error and will be replaced."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "inference_lane_fault_streak",
        r"Inference process (?P<process>\d+) faulted (?P<faults>\d+) jobs in a row across (?P<models>\d+) models "
        r"\((?P<model_names>.*)\), (?P<resource_faults>\d+) of them resource/OOM faults, and will be replaced\.",
        emitter="process_management.lifecycle.process_lifecycle:record_inference_lane_outcome",
        sample=(
            "Inference process 2 faulted 3 jobs in a row across 2 models (AbsoluteReality, Flux.1-Schnell fp8 "
            "(Compact)), 2 of them resource/OOM faults, and will be replaced."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "inference_slot_quarantined",
        r"Inference slot (?P<slot>\d+) quarantined \((?P<reason>.+)\); not respawning it\.",
        emitter="process_management.lifecycle.process_lifecycle:_quarantine_inference_slot",
        sample="Inference slot 2 quarantined (crash loop: 4 replacements within 300s); not respawning it.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "cuda_runtime_out_of_memory",
        r"AcceleratorError: CUDA error: out of memory",
        emitter="process_management.ipc.message_dispatcher:_handle_faulted_inference_result",
        sample=(
            "Job c0d7c4c8-c1fd-4082-b295-6dbb345f3e45 faulted on process 2 (RuntimeError: Pipeline failed to run - "
            "declared output node(s) ['output_image'] produced no results. Model: Anima-Turbo-v1.1. Error: sampler "
            "(KSampler): torch.AcceleratorError: CUDA error: out of memory"
        ),
        dry_run_reason=_NO_FAULT,
        field_of="job_faulted_on_process",
    ),
    _signature(
        "ram_danger_floor_pause",
        r"System RAM below the danger floor \(available (?P<available>[\d.]+) MB "
        r"(?:\(commit-bound; physical (?P<physical>[\d.]+) MB\) )?below danger floor (?P<floor>[\d.]+) MB\); "
        r"pausing job pops",
        emitter="process_management.scheduling.admission.executor:execute_governance_actions",
        sample=(
            "System RAM below the danger floor (available 3739 MB (commit-bound; physical 6097 MB) below danger "
            "floor 4582 MB); pausing job pops for 30s and shedding idle footprint so the host is not driven into an "
            "OS OOM kill. In-flight jobs finish; pops resume once RAM recovers."
        ),
        dry_run_reason=_RAM_NOT_EXERCISED,
    ),
    _signature(
        "supervisor_channel_dropped",
        r"The supervisor channel closed\. The worker keeps running without reporting liveness or state to its "
        r"supervisor\.",
        emitter="process_management.process_manager:_drop_closed_supervisor",
        sample=(
            "The supervisor channel closed. The worker keeps running without reporting liveness or state to its "
            "supervisor."
        ),
        dry_run_reason="a dry run's supervisor channel stays open until the run shuts down",
    ),
    # --- Per-job faults ---
    _signature(
        "faulted_on_process",
        r"faulted on process (?P<pid>\d+)",
        emitter="process_management.ipc.message_dispatcher:_handle_faulted_inference_result",
        sample=(
            "Job 597d4471-b223-4383-b874-86c6a1549594 faulted on process 3 (RuntimeError: Pipeline failed to "
            "run - declared output node(s) ['output_image'] produced no results."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "faulted_on_process_job",
        r"Job (?P<job>[0-9a-fA-F-]{8,}) faulted on process (?P<pid>\d+)",
        emitter="process_management.ipc.message_dispatcher:_handle_faulted_inference_result",
        sample=(
            "Job 597d4471-b223-4383-b874-86c6a1549594 faulted on process 3 (RuntimeError: Pipeline failed to "
            "run - declared output node(s) ['output_image'] produced no results."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "fault_requeued_suffix",
        r"requeued for (?:a degraded, isolated|another) attempt",
        emitter="process_management.ipc.message_dispatcher:_handle_faulted_inference_result",
        sample=(
            "Job 597d4471-b223-4383-b874-86c6a1549594 faulted on process 3 (RuntimeError: ...); requeued for "
            "another attempt."
        ),
        dry_run_reason=_NO_FAULT,
        field_of="faulted_on_process_job",
    ),
    _signature(
        "popped_job_model",
        r"Popped job (?P<job>\S+) .*?\(model: (?P<model>.+?), batch:",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample=(
            "Popped job 019546e7-4a4a-4eea-afd6-d41078e14ac7 (35 eMPS) "
            "(model: NatViS, batch: 1, loras: False, post_processing: False)"
        ),
    ),
    _signature(
        "safety_unrecoverable_job",
        r"Job (?P<job>\S+) could not be safety-checked",
        emitter="process_management.lifecycle.worker_recovery_coordinator:reconcile_orphaned_safety_jobs",
        sample=(
            "Job 9c46c418-81a8-4727-b8c5-495da36f9efd could not be safety-checked (requeue attempts "
            "exhausted); dropping its images and faulting the job."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "safety_unrecoverable",
        r"could not be safety-checked",
        emitter="process_management.lifecycle.worker_recovery_coordinator:reconcile_orphaned_safety_jobs",
        sample=(
            "Job 9c46c418-81a8-4727-b8c5-495da36f9efd could not be safety-checked (requeue attempts "
            "exhausted); dropping its images and faulting the job."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "post_processing_admission_aged_out",
        r"Post-processing for job (?P<job>\S+) could not be admitted within",
        emitter="process_management.workers.post_process_orchestrator:_age_out_unfittable",
        sample=(
            "Post-processing for job 7d09b462-b6d4-4431-b003-4bd84c8a4c82 could not be admitted within 90s; "
            "faulting it."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "stage_fault",
        r"(?P<stage>\w[\w -]*) stage faulted for job (?P<job>\S+?):",
        emitter="process_management.workers.inference_process:_run_sample_stage",
        sample="Sample stage faulted for job 9c46c418-81a8-4727-b8c5-495da36f9efd: RuntimeError: ...",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "model_reference_unreadable",
        r"Model reference for category (?P<category>\S+) not found or could not be parsed",
        emitter="process_management.workers.inference_process:_run_sample_stage",
        sample="Model reference for category image_generation not found or could not be parsed.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "model_reference_stale",
        r"needs refresh|cache is stale",
        emitter="horde_model_reference.backends.replica_backend_base:needs_refresh",
        sample="Category blip cache is stale, needs refresh",
        dry_run_reason=(
            "the dry-run harness's model reference cache never goes stale within the scenario's short runtime"
        ),
    ),
    # --- Pop liveness and governors ---
    _signature(
        "pop_liveness_frozen",
        r"Pop liveness: the local job queue has been full and not draining",
        emitter="process_management.process_manager:_full_queue_frozen_line",
        sample=(
            "Pop liveness: the local job queue has been full and not draining for 180s (8 accepted job(s) "
            "waiting, head model 'Z-Image-Turbo')"
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "pop_liveness_frozen_fields",
        r"Pop liveness: the local job queue has been full and not draining for (?P<seconds>\d+)s "
        r"\((?P<waiting>\d+) accepted job\(s\) waiting, head model '(?P<model>[^']*)'\)",
        emitter="process_management.process_manager:_full_queue_frozen_line",
        sample=(
            "Pop liveness: the local job queue has been full and not draining for 180s (8 accepted job(s) "
            "waiting, head model 'Z-Image-Turbo')"
        ),
        dry_run_reason=_NO_FAULT,
        field_of="pop_liveness_frozen",
    ),
    _signature(
        "residency_governor_model",
        r"Pop governor ENTER: whole_card_residency \((?P<model>.+?) holds the card",
        emitter="process_management.scheduling.pop_governor_registry:_enter_line",
        sample="Pop governor ENTER: whole_card_residency (Z-Image-Turbo holds the card (established))",
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    # --- Swallowed/misclassified faults ---
    _signature(
        "no_images",
        r"no images were produced|no images produced",
        emitter="process_management.jobs.failure_classification:is_resource_failure",
        sample="Pipeline failed to run - no images were produced",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "orphaned_job_punt",
        r"orphaned? in-progress|punt(?:ing|ed) (?:an? )?orphan|orphaned-job watchdog",
        emitter="process_management.lifecycle.worker_recovery_coordinator:reconcile_orphaned_in_progress_jobs",
        sample="Job 9c46c418 in-progress for 320s; punting it so the queue can drain (orphaned-job watchdog).",
        dry_run_reason=_NO_FAULT,
    ),
    # --- Maintenance and pop rejection ---
    _signature(
        "maintenance_pop",
        r"Failed to pop job \(Maintenance Mode\)",
        emitter="process_management.jobs.job_popper:_handle_pop_error_response",
        sample=(
            "Failed to pop job (Maintenance Mode): message='Maintenance mode activated because worker is "
            "dropping too many jobs.Please investigate if your performance has been impacted and consider "
            "reducing your max_power or your max_threads' object_data=None rc='WorkerMaintenance'"
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "dropping_jobs_reason",
        r"dropping too many jobs",
        emitter="process_management.jobs.job_popper:_handle_pop_error_response",
        sample=(
            "Failed to pop job (Maintenance Mode): message='Maintenance mode activated because worker is "
            "dropping too many jobs.'"
        ),
        dry_run_reason=_NO_FAULT,
        field_of="maintenance_pop",
    ),
    _signature(
        "consecutive_pause",
        r"Too many consecutive failed jobs, pausing job pops",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample=(
            "Too many consecutive failed jobs, pausing job pops. This may be due to a misconfiguration or other issue."
        ),
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "server_slow_abort",
        r"took too long to process and has been aborted",
        emitter="process_management.jobs.job_submitter:submit_single_generation",
        sample=(
            "Processing Generation with ID d2a16369-e70c-4288-aefe-084d41e79f25 took too long to process and "
            "has been aborted! Please check your worker speed - generations must complete within 150 seconds "
            "(minimum ~1 it/s, higher for large requests)!"
        ),
        dry_run_reason=(
            "the dry-run contract scenario generates well inside the horde's per-job deadline, so nothing is "
            "aborted as too slow"
        ),
    ),
    _signature(
        "server_slow_abort_job",
        r"Processing Generation with ID (?P<job>\S+) took too long to process and has been aborted",
        emitter="process_management.jobs.job_submitter:submit_single_generation",
        sample=(
            "Processing Generation with ID d2a16369-e70c-4288-aefe-084d41e79f25 took too long to process and "
            "has been aborted! Please check your worker speed - this generation had to complete within 150 "
            "seconds!"
        ),
        dry_run_reason=(
            "the dry-run contract scenario generates well inside the horde's per-job deadline, so nothing is "
            "aborted as too slow"
        ),
    ),
    _signature(
        "slowdown_grade",
        r"is ([\d.]+)x its expected sampling time",
        emitter="process_management.lifecycle.process_lifecycle:_grade_running_inference",
        sample=("Inference on process 5 is 4.0x its expected sampling time (22s vs ~6s); watching for a hang."),
        dry_run_reason=(
            "the fake inference children in the dry-run scenario complete at a fixed fast rate, so grading "
            "never reports a multiple of expected time"
        ),
    ),
    _signature(
        "slowdown_grade_process",
        r"Inference on process (?P<process>\d+) is [\d.]+x its expected sampling time",
        emitter="process_management.lifecycle.process_lifecycle:_grade_running_inference",
        sample=("Inference on process 5 is 4.0x its expected sampling time (22s vs ~6s); watching for a hang."),
        dry_run_reason=(
            "the fake inference children in the dry-run scenario complete at a fixed fast rate, so grading "
            "never reports a multiple of expected time"
        ),
        field_of="slowdown_grade",
    ),
    _signature(
        "safety_check_duration",
        r"took ([\d.]+) seconds to check safety",
        emitter="process_management.ipc.message_dispatcher:_handle_safety_result",
        sample=(
            "Job 9c46c418-81a8-4727-b8c5-495da36f9efd had 0 images censored and took 0.11 seconds to check safety"
        ),
        field_of="safety_checked",
    ),
    # --- Safety stage stall/recovery ---
    _signature(
        "safety_requeue",
        r"requeued it for a fresh safety check",
        emitter="process_management.lifecycle.worker_recovery_coordinator:reconcile_orphaned_safety_jobs",
        sample="Job 9c46c418 had no safety result after 60s; requeued it for a fresh safety check (attempt 1/3).",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "safety_soft_pause",
        r"Soft-pausing job pops.*safety could not check a result",
        emitter="process_management.lifecycle.worker_recovery_coordinator:engage_safety_soft_pause",
        sample="Soft-pausing job pops for 60s: safety could not check a result (requeue attempts exhausted).",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "safety_backpressure",
        r"Withholding job pops: post-inference safety backlog (\d+) >= cap (\d+)",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample="Withholding job pops: post-inference safety backlog 12 >= cap 10.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "lost_safety_result",
        r"Expected to find a completed job .* none was found",
        emitter="process_management.ipc.message_dispatcher:_handle_safety_result",
        sample="Expected to find a completed job with ID 9c46c418-81a8-4727-b8c5-495da36f9efd but none was found.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "safety_placement_cycle",
        r"(?P<owner>[\w -]+): (?:moving the safety process off-GPU|restoring the safety process to the GPU)",
        emitter="process_management.lifecycle.process_lifecycle:pause_safety_on_gpu",
        sample="Runtime safety placement: moving the safety process off-GPU to free its VRAM context.",
        dry_run_reason=_SAFETY_PLACEMENT_NOT_EXERCISED,
    ),
    _signature(
        "retired_safety_result",
        r"Ignoring result message from retired safety process",
        emitter="process_management.ipc.message_dispatcher:_classify_retired_launch_message",
        sample="Ignoring result message from retired safety process (launch retired by a placement cycle).",
        dry_run_reason=_SAFETY_PLACEMENT_NOT_EXERCISED,
    ),
    # --- Safety running out of device memory and staying up, written to the safety process's log ---
    _signature(
        "safety_check_cpu_fallback",
        rf"Safety job (?P<job>\S+) ran out of device memory during (?P<stage>{_SAFETY_EVALUATION_STAGES_PATTERN}) "
        r"\((?:(?P<free>[\d.]+ \w+) free|free figure not stated)\)\. The check was rerun on the CPU in "
        r"(?P<seconds>[\d.]+) seconds",
        emitter="process_management.workers.safety_process:_evaluate_images_on_cpu",
        sample=(
            "Safety job 9c46c418-81a8-4727-b8c5-495da36f9efd ran out of device memory during NSFW check "
            "(0 bytes free). The check was rerun on the CPU in 5.73 seconds and the process stays up."
        ),
        dry_run_reason=_SAFETY_DEVICE_MEMORY_NOT_EXHAUSTED,
    ),
    _signature(
        "safety_weights_release_out_of_memory",
        r"Releasing the demoted safety weights ran out of device memory\.",
        emitter="process_management.workers.safety_process:demote_safety_weights",
        sample=(
            "Releasing the demoted safety weights ran out of device memory. CLIP is held in host RAM and the "
            "process stays up."
        ),
        dry_run_reason=_SAFETY_DEVICE_MEMORY_NOT_EXHAUSTED,
    ),
    _signature(
        "safety_weights_promotion_out_of_memory",
        r"Promoting the safety weights ran out of device memory\.",
        emitter="process_management.workers.safety_process:promote_safety_weights",
        sample=(
            "Promoting the safety weights ran out of device memory. They stay demoted in host RAM and the "
            "process stays up."
        ),
        dry_run_reason=_SAFETY_DEVICE_MEMORY_NOT_EXHAUSTED,
    ),
    # --- Deferred GPU starts: a safety start moved to the CPU, an inference start retired and restored ---
    _signature(
        "safety_start_escalated_to_cpu",
        r"Deferred SAFETY process start on device (?P<device>\d+) has waited (?P<waited>\d+)s with no headroom "
        r"progress \((?P<free>\d+MB|unreported) free, governor (?P<governor>\w+); the start needs at least "
        r"(?P<required>\d+)MB",
        emitter="process_management.lifecycle.process_lifecycle:_escalate_safety_start_off_gpu",
        sample=(
            "Deferred SAFETY process start on device 0 has waited 612s with no headroom progress (650MB free, "
            "governor pressure; the start needs at least 1631MB and a healthy governor). Starting the safety "
            "process on the CPU so finished images can be checked; runtime safety placement returns it to a GPU "
            "once a permitted card shows durable room."
        ),
        dry_run_reason=_DEFERRED_GPU_START_NOT_EXERCISED,
    ),
    _signature(
        "safety_start_escalated_structural",
        r"Deferred SAFETY process start on device (?P<device>\d+) has a structural shortfall\. It needs "
        r"(?P<required>\d+)MB free and the card can give back at most (?P<room>-?\d+)MB",
        emitter="process_management.lifecycle.process_lifecycle:_escalate_safety_start_off_gpu",
        sample=(
            "Deferred SAFETY process start on device 0 has a structural shortfall. It needs 1631MB free and the "
            "card can give back at most 677MB beside its standing tenants (650MB free now, waited 3s). Starting the "
            "safety process on the CPU so finished images can be checked; runtime safety placement returns it to "
            "a GPU once a permitted card shows durable room."
        ),
        dry_run_reason=_DEFERRED_GPU_START_NOT_EXERCISED,
    ),
    _signature(
        "inference_start_retired",
        r"Deferred INFERENCE process (?P<process>\d+) start on device (?P<device>\d+) has waited (?P<waited>\d+)s "
        r"with no headroom progress \((?P<free>\d+MB|unreported) free, governor (?P<governor>\w+); the start needs "
        r"at least (?P<required>\d+)MB and a healthy governor\)\. Retiring the slot",
        emitter="process_management.lifecycle.process_lifecycle:_retire_stalled_inference_start",
        sample=(
            "Deferred INFERENCE process 2 start on device 0 has waited 604s with no headroom progress (552MB free, "
            "governor pressure; the start needs at least 3044MB and a healthy governor). Retiring the slot: device "
            "0 now plans 1 inference process(es) and the worker plans 1. It is planned again once the card has "
            "held room for a start for 300s."
        ),
        dry_run_reason=_DEFERRED_GPU_START_NOT_EXERCISED,
    ),
    _signature(
        "inference_start_retired_structural",
        r"Deferred INFERENCE process (?P<process>\d+) start on device (?P<device>\d+) has a structural shortfall "
        r"\(it needs (?P<required>\d+)MB free and the card can give back at most (?P<room>-?\d+)MB beside its "
        r"standing tenants.*?\)\. Retiring the slot",
        emitter="process_management.lifecycle.process_lifecycle:_retire_stalled_inference_start",
        sample=(
            "Deferred INFERENCE process 2 start on device 0 has a structural shortfall (it needs 3044MB free and "
            "the card can give back at most 677MB beside its standing tenants, 552MB free now, waited 2s). "
            "Retiring the slot: device 0 now plans 1 inference process(es) and the worker plans 1. It is planned "
            "again once the card has held room for a start for 300s."
        ),
        dry_run_reason=_DEFERRED_GPU_START_NOT_EXERCISED,
    ),
    _signature(
        "inference_slot_restored",
        r"Restoring a retired INFERENCE slot on device (?P<device>\d+) as process (?P<process>\d+): the card has "
        r"held room for a start for (?P<held>\d+)s",
        emitter="process_management.lifecycle.process_lifecycle:_restore_retired_inference_slot",
        sample=(
            "Restoring a retired INFERENCE slot on device 0 as process 3: the card has held room for a start for "
            "301s (8120MB free, the start needs 3044MB). Device 0 now plans 2 inference process(es) and the worker "
            "plans 2."
        ),
        dry_run_reason=_DEFERRED_GPU_START_NOT_EXERCISED,
    ),
    # The text backend the worker launches, charged against its card's room: what a structural shortfall on
    # that card is standing beside.
    _signature(
        "managed_text_backend_charged",
        r"VRAM: the managed text backend holds (?P<footprint>\d+) MB on device (?P<device>\d+); it is charged as a "
        r"standing floor there",
        emitter="process_management.scheduling.inference_scheduler:_note_managed_tenant_charge",
        sample=(
            "VRAM: the managed text backend holds 5120 MB on device 0; it is charged as a standing floor there and "
            "the most one load on device 0 can now be offered is 17800 MB."
        ),
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    _signature(
        "managed_text_backend_released",
        r"VRAM: the managed text backend no longer serves on device (?P<device>\d+); its (?P<footprint>\d+) MB "
        r"standing floor there is released",
        emitter="process_management.scheduling.inference_scheduler:_note_managed_tenant_charge",
        sample=(
            "VRAM: the managed text backend no longer serves on device 0; its 5120 MB standing floor there is "
            "released."
        ),
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    # --- Dispatch stall and whole-card residency ---
    _signature(
        "dispatch_stall",
        r"Inference dispatch stalled: head ",
        emitter="process_management.scheduling.inference_scheduler:_log_dispatch_stall_if_needed",
        sample=(
            "Inference dispatch stalled: head ddd85050 (Z-Image-Turbo) has been parked 10s: its model is "
            "resident and idle on process 10, but dispatch is held to reconcile residency: its materialisation "
            "would over-commit the card, and the residency gate is reclaiming room for the head."
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    _signature(
        "dispatch_stall_no_gate",
        r"dispatch was withheld with no matching gate",
        emitter="process_management.scheduling.inference_scheduler:_classify_dispatch_stall",
        sample=(
            "its model is resident and idle on process 1 but dispatch was withheld with no matching gate; "
            "this is a scheduler stall worth reporting"
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
        field_of="dispatch_stall",
    ),
    _signature(
        "dispatch_stall_reconcile",
        r"held to reconcile residency",
        emitter="process_management.scheduling.inference_scheduler:_classify_dispatch_stall",
        sample=(
            "its model is resident and idle on process 10, but dispatch is held to reconcile residency: its "
            "materialisation would over-commit the card, and the residency gate is reclaiming room for the head"
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
        field_of="dispatch_stall",
    ),
    _signature(
        "dispatch_stall_fields",
        r"Inference dispatch stalled: head \S+ \((?P<model>.+?)\) has been parked (?P<parked>\d+)s:",
        emitter="process_management.scheduling.inference_scheduler:_log_dispatch_stall_if_needed",
        sample="Inference dispatch stalled: head ddd85050 (Z-Image-Turbo) has been parked 10s:",
        dry_run_reason=_NOT_DETERMINISTIC,
        field_of="dispatch_stall",
    ),
    _signature(
        "dispatch_reroute_retire",
        r"Rerouting (?P<model>.+?) job (?P<job>\S+) off device (?P<device>\d+): .*Another card can seat it, so "
        r"process (?P<process>\d+)'s copy is unloaded from RAM",
        emitter="process_management.scheduling.inference_scheduler:_retire_copy_for_reroute",
        sample=(
            "Rerouting Flux.1-Schnell fp8 (Compact) job ac53cbde off device 1: candidate exceeds this card's "
            "achievable ceiling; no reclaim on this card can seat it (candidate 14573 MB against an achievable "
            "ceiling of 14061 MB (total 16275 - noise 814 - foreign floor 1400); candidate 14573 MB vs available "
            "(device-free 13521 - reservations 0 - noise 814) = 12707 MB: does NOT fit). Another card can seat it, "
            "so process 1's copy is unloaded from RAM and the job is placed again by preload."
        ),
        dry_run_reason=_MULTI_CARD_NOT_EXERCISED,
    ),
    _signature(
        "whole_card_wedge",
        r"whole-card residency stuck: cannot reach sole residency",
        emitter="process_management.scheduling.inference_scheduler:_classify_dispatch_stall",
        sample=(
            "its model is resident and idle on process 10, but the whole-card residency stuck: cannot reach "
            "sole residency because process 4 holds queued model 'Z-Image-Turbo'; the convergence teardown "
            "should have stopped that idle sibling or ordered that lane off-GPU (only the head's holder is "
            "spared), so the gate's structural legs never pass and the head never dispatches"
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
        field_of="dispatch_stall",
    ),
    _signature(
        "whole_card_nonhead",
        r"whole-card residency is held for non-head model",
        emitter="process_management.scheduling.inference_scheduler:_classify_dispatch_stall",
        sample=(
            "its model is not resident because a whole-card residency is held for non-head model "
            "'Flux.1-Schnell fp8 (Compact)': the card is reserved for that model and its siblings were torn "
            "down, so this head cannot load until that residency restores"
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
        field_of="dispatch_stall",
    ),
    _signature(
        "whole_card_establish",
        r"Whole-card residency: reserving the device for",
        emitter="process_management.scheduling.inference_scheduler:_establish_whole_card_residency",
        sample=(
            "Whole-card residency: reserving the device for Z-Image-Turbo (inference processes 8 -> 1 of 8, "
            "target 1). Its weights + activations need nearly the whole card; co-resident siblings/safety "
            "would force the driver to stream activations to host RAM and run several times slower."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "whole_card_establish_fields",
        r"Whole-card residency: reserving the device for (?P<model>.+?) \(inference processes "
        r"(?P<current>\d+) -> (?P<after>\d+) of (?P<total>\d+), target (?P<target>\d+)\)",
        emitter="process_management.scheduling.inference_scheduler:_establish_whole_card_residency",
        sample=(
            "Whole-card residency: reserving the device for Z-Image-Turbo (inference processes 8 -> 1 of 8, target 1)"
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
        field_of="whole_card_establish",
    ),
    _signature(
        "whole_card_declined",
        r"Declined a whole-card residency for",
        emitter="process_management.scheduling.inference_scheduler:_log_whole_card_declined",
        sample=(
            "Declined a whole-card residency for Z-Image-Turbo: its weights (~11800MB, 60% of the 19600MB "
            "card) do not dominate the device and the per-context overhead is unmeasured (using the "
            "conservative first-context fallback), so a teardown demand cannot be trusted. Serving it "
            "co-resident via model eviction instead of reserving the card."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "pop_claim_engaged",
        r"Whole-card pop claim engaged for (?P<model>.+?): advertising that model alone",
        emitter="process_management.scheduling.governance.whole_card:disclose_edge",
        sample=(
            "Whole-card pop claim engaged for Z-Image-Turbo: advertising that model alone while it holds the card, "
            "for at most 180s. Earning on card 0, in kudos per card second: 0.512 for the claimed model, 0.430 for "
            "the rest of the card, over 34 jobs of the claimed model. The claimed model is not below the rest of the "
            "card by more than the spread of the readings."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "pop_claim_released",
        r"Whole-card pop claim released for (?P<model>.+?): (?P<release>[^;]+); advertising the full pool again",
        emitter="process_management.scheduling.governance.whole_card:disclose_edge",
        sample=(
            "Whole-card pop claim released for Z-Image-Turbo: the maximum hold elapsed; advertising the full "
            "pool again."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "pop_claim_withheld",
        r"Not holding the card for (?P<model>.+?), since it earns below the rest of the card\. On card "
        r"(?P<card>\d+) it earns (?P<model_rate>\S+) kudos per card second, and the rest of the card's work "
        r"earns (?P<rest_rate>[^.\s]+(?:\.\d+)?)\.",
        emitter="process_management.scheduling.governance.whole_card:_withheld_line",
        sample=(
            "Not holding the card for Qwen-Image_fp8, since it earns below the rest of the card. On card 0 it earns "
            "5.060 kudos per card second, and the rest of the card's work earns 10.700. The worker asks the horde for "
            "the other models, and asks for Qwen-Image_fp8 again 180s after its jobs finish "
            "(whole_card_low_earning_return_seconds). To ask the horde only for Qwen-Image_fp8 while it holds the "
            "card, set whole_card_claim_policy to always, or add the model to whole_card_claim_always_models."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    # The stall summary for a residency hold whose latest pass left no remedy on its card: the remedy phrase is
    # HoldRemedy.NONE's, so a detector can tell a hold that frees nothing from swap churn.
    _signature(
        "dispatch_stall_reconcile_no_remedy",
        r"held to reconcile residency: .*no remedy left on this card",
        emitter="process_management.scheduling.inference_scheduler:_classify_dispatch_stall",
        sample=(
            "its model is resident and idle on process 1, but dispatch is held to reconcile residency: its "
            "materialisation would over-commit the card, and the residency gate is holding the head with no "
            "remedy left on this card"
        ),
        dry_run_reason=_MULTI_CARD_NOT_EXERCISED,
        field_of="dispatch_stall",
    ),
    _signature(
        "dispatch_residency_hold",
        r"Holding dispatch of (?P<model>.+?) to reconcile residency: (?P<verdict>.+?)\. "
        r"(?P<reclaim>Evicting idle VRAM|Reclaim was proposed but no actuator accepted it|"
        r"Nothing is being reclaimed for this hold and no remedy is left on this card|"
        r"Nothing is being reclaimed for this hold)",
        emitter="process_management.scheduling.inference_scheduler:_dispatch_residency_reconciliation_holds",
        sample=(
            "Holding dispatch of Flux.1-Schnell fp8 (Compact) to reconcile residency: candidate exceeds this card's "
            "achievable ceiling; no reclaim on this card can seat it (candidate 14548 MB against an achievable "
            "ceiling of 14130 MB (total 16275 - noise 814 - foreign floor 1331); candidate 14548 MB vs available "
            "(device-free 14388 - reservations 0 - noise 814) = 13574 MB: does NOT fit). Nothing is being "
            "reclaimed for this hold and no remedy is left on this card, so recovery reads the queue on its own "
            "terms. Room: short 974 MB (not "
            "closable); tenancy MB: inference_target 398, foreign 1489; noise 814; rungs MB: none; unpausable "
            "1489. Held 0.0s, head starved 0.0s, probe waiting_10s, whole-card intent standing."
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    _signature(
        "head_protection_released",
        r"Head (?P<job>\S+) \((?P<model>.+?)\) has been parked (?P<parked>\d+)s without dispatching, so it no "
        r"longer reserves card room from the jobs behind it",
        emitter="process_management.scheduling.inference_scheduler:_note_head_protection_released",
        sample=(
            "Head 8dc9287e (Flux.1-Schnell fp8 (Compact)) has been parked 120s without dispatching, so it no "
            "longer reserves card room from the jobs behind it; a fitting sibling may dispatch. The head keeps its "
            "queue position."
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    # --- Stream forecast ---
    _signature(
        "stream_forecast",
        r"Stream forecast for (?P<model>.+?): ",
        emitter="process_management.scheduling.inference_scheduler:_log_stream_forecast",
        sample=(
            "Stream forecast for Z-Image-Turbo: weights ~11800 MB + 4135 MB reserve exceed 6653 MB free "
            "(after model evict: 15644 MB, alone: 15644 MB): whole-card baseline: sole residency on intent "
            "(evict sibling models) [free_now=6653.0, after_model_evict=15644.0, alone=15644.0, "
            "unreclaimable=0MB, live_procs=8, overhead/proc=204MB, marginal/ctx=198MB(src=probe,probe=198,"
            "idle_floor=?)] -> coresident=False, needs_exclusive=True, "
            "needs_process_count_reduction=False(max_resident=1), streams_unavoidably=False"
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "forecast_marginal",
        r"marginal/ctx=(?P<marginal>[\d?]+)MB\(src=(?P<source>\w+)",
        emitter="process_management.scheduling.inference_scheduler:_log_stream_forecast",
        sample="marginal/ctx=198MB(src=probe,probe=198,idle_floor=?)",
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
        field_of="stream_forecast",
    ),
    _signature(
        "forecast_unreclaimable",
        r"unreclaimable=(?P<unreclaimable>[\d.]+)MB",
        emitter="process_management.scheduling.inference_scheduler:_log_stream_forecast",
        sample="unreclaimable=0MB",
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
        field_of="stream_forecast",
    ),
    _signature(
        "forecast_reduction",
        r"needs_process_count_reduction=(?P<reduction>True|False)",
        emitter="process_management.scheduling.inference_scheduler:_log_stream_forecast",
        sample="needs_process_count_reduction=False(max_resident=1)",
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
        field_of="stream_forecast",
    ),
    _signature(
        "whole_card_governor_defer_cleared",
        r"Whole-card governor deferral of (?P<model>.+) on card (?P<device>\d+|None) cleared after "
        r"(?P<held>\d+)s held\.",
        emitter="process_management.scheduling.governance.whole_card:WholeCardResidencyLedger.clear_governor_defer",
        sample="Whole-card governor deferral of Krea2-Turbo_fp8 on card None cleared after 2448s held.",
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "exclusive_admit_released_without_residency",
        r"Released the pending exclusive admits for (?P<model>.+) on card (?P<device>\d+|None), since the card "
        r"does not hold a residency for that model\.",
        emitter="process_management.scheduling.inference_scheduler:_release_exclusive_admits_without_residency",
        sample=(
            "Released the pending exclusive admits for Z-Image-Turbo on card 0, since the card does not hold a "
            "residency for that model."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "foreign_floor_moved",
        r"Foreign floor on device (?P<device>\d+) moved from (?P<previous>\d+MB|None) to (?P<floor>\d+MB|None): "
        r"total (?P<total>\d+MB|None), device free (?P<free>\d+MB|None), worker footprint "
        r"(?P<footprint>\d+)MB from (?P<source>.+?) \((?P<pids>\d+) pids listed\), ledger (?P<ledger>\d+)MB, "
        r"reading (?P<reading>\d+MB|None)\.",
        emitter="process_management.scheduling.inference_scheduler:_log_foreign_floor_move",
        sample=(
            "Foreign floor on device 0 moved from 2953MB to 3272MB: total 24074MB, device free 11500MB, worker "
            "footprint 9302MB from the ledger, since the driver lists no worker pid (0 pids listed), ledger "
            "9302MB, reading 3272MB."
        ),
        dry_run_reason="the dry-run harness holds the device reading steady, so the sustained floor does not move",
    ),
    # --- Blank/malformed model-name pop cascade ---
    _signature(
        "empty_model_pop",
        r"Popped job (?P<job>\S+) .*\(model: , ",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample="Popped job 019546e7-4a4a-4eea-afd6-d41078e14ac7 (35 eMPS) (model: , batch: 1, loras: False)",
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "blank_preload",
        r"Preloading model {2}on process (?P<pid>\d+)",
        emitter="process_management.scheduling.inference_scheduler:_send_preload",
        sample="Preloading model  on process 10",
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "blank_model_quarantine",
        r"Model {2}caused (?P<count>\d+) (?P<kind>\w+) incident\(s\)",
        emitter="process_management.lifecycle.process_lifecycle:record_model_incident",
        sample="Model  caused 3 load_failure incident(s) within 300s; quarantining it.",
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "blank_quarantine_skip",
        r"Skipping preload of quarantined model ;",
        emitter="process_management.scheduling.admission.executor:execute_commands",
        sample="Skipping preload of quarantined model ; faulting its job for reissue.",
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "malformed_pop_rejected",
        r"Popped job (?P<job>\S+) (?:carries no|does not include a) model name \(got .*?\)"
        r"(?:; returning|\. Returning) it to the horde",
        emitter="process_management.jobs.job_popper:_reject_malformed_pop",
        sample=(
            "Popped job 019546e7-4a4a-4eea-afd6-d41078e14ac7 does not include a model name (got ''). Returning it to "
            "the horde for reissue without queueing it. The pop response is malformed. "
            "This does not count as a model failure."
        ),
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "blank_preload_refused",
        r"Refusing to preload a blank model name",
        emitter="process_management.workers.inference_process:preload_model",
        sample="Refusing to preload a blank model name (got '') for job 019546e7.",
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "blank_incident_refused",
        r"incident reported against a blank model name",
        emitter="process_management.lifecycle.process_lifecycle:record_model_incident",
        sample="Ignoring a load_failure incident reported against a blank model name (got '').",
        dry_run_reason=_MALFORMED_POP_NOT_EXERCISED,
    ),
    _signature(
        "load_failure_model",
        r"inference process replaced \(failed to load model (?P<model>.*)\)$",
        emitter="process_management.lifecycle.process_lifecycle:_replace_inference_process",
        sample="inference process replaced (failed to load model WAI-NSFW-illustrious-SDXL)",
        dry_run_reason=_NO_FAULT,
    ),
    # --- Pop API errors ---
    _signature(
        "pop_api_error",
        r"Failed to pop job \(API Error\): message='(?P<message>[^']*)'",
        emitter="process_management.jobs.job_popper:_handle_pop_error_response",
        sample="Failed to pop job (API Error): message='Invalid API key.' object_data=None rc='InvalidAPIKey'",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "pop_api_error_code",
        r"rc='(?P<code>[^']*)'",
        emitter="process_management.jobs.job_popper:_handle_pop_error_response",
        sample="rc='InvalidAPIKey'",
        dry_run_reason=_NO_FAULT,
        field_of="pop_api_error",
    ),
    # --- Host environment faults ---
    _signature(
        "pagefile_exhausted",
        r"WinError 1455\b|os error 1455\b",
        # Windows raises the error. The worker records it in the traceback its crash backstop writes, or in
        # the child's loguru catch once the sink is open.
        emitter="process_management.lifecycle.child_crash_capture:write_startup_crash",
        sample="OSError: Die Auslagerungsdatei ist zu klein, um diesen Vorgang durchzuführen. (os error 1455)",
        dry_run_reason="commit-charge exhaustion is a Windows memory condition the dry-run harness never produces",
    ),
    _signature(
        "accelerator_unusable",
        r"reports the accelerator is unusable\. The worker will stop popping jobs",
        emitter="process_management.ipc.message_dispatcher:_handle_process_state_change",
        sample=(
            "Process 3 reports the accelerator is unusable. The worker will stop popping jobs. The accelerator "
            "(cuda:0) refused work at start (RuntimeError: NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() "
            "INTERNAL ASSERT FAILED). This is a host driver fault. Reboot the host or reload its GPU driver "
            "modules, then restart the worker. The worker will not pop jobs until then."
        ),
        dry_run_reason="a device that refuses a tensor is a host driver fault the dry-run harness never produces",
    ),
    _signature(
        "torch_driver_assert",
        r"NVML_SUCCESS == DriverAPI::get\(\)->nvmlInit_v2_\(\)",
        # torch raises it on a tensor move when the NVIDIA libraries no longer match the kernel module. The
        # worker records it in the faulted job's reason.
        emitter="torch.c10.cuda:PeerToPeerAccess",
        sample=(
            "Job 0f231c1b-e704-41f1-a668-edc362571c79 faulted on process 6 (PipelineExecutionError: Pipeline "
            "failed to run - declared output node(s) ['output_image'] produced no results. Model: AMPonyXL. "
            "Error: negative_prompt (CLIPTextEncode): RuntimeError: NVML_SUCCESS == "
            'DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED at "/__w/pytorch/pytorch/c10/cuda/'
            'PeerToPeerAccess.cpp":83, please report a bug to PyTorch.'
        ),
        dry_run_reason="the assert needs a mismatched NVIDIA driver, which the dry-run harness never has",
    ),
    _signature(
        "nvml_driver_mismatch",
        r"NVML unavailable \((?P<error>NVMLError_LibRmVersionMismatch)",
        emitter="hordelib.utils.nvml:_nvml_module",
        sample=(
            "NVML unavailable (NVMLError_LibRmVersionMismatch: RM has detected an NVML/RM version mismatch.); "
            "NVIDIA telemetry disabled"
        ),
        dry_run_reason="NVML initialisation is a host driver condition the dry-run harness never exercises",
    ),
    _signature(
        "device_reading_missing_defer",
        r"VRAM admission for .+ deferred: no device-free reading for card (?P<card>\d+)",
        emitter="process_management.resources.vram_arbiter:_note_device_free_missing",
        sample=(
            "VRAM admission for Flux.1-Schnell fp8 (Compact) deferred: no device-free reading for card 0 this "
            "cycle. Admission neither denies nor fabricates a free figure on a missing measurement; it waits "
            "for the next device reading."
        ),
        dry_run_reason="the dry-run harness injects its device inventory, so every card has a reading",
    ),
    # --- Stuck/stalled slots ---
    _signature(
        "stuck_step",
        r"stuck on a non-advancing sampling step|stuck-step watchdog",
        emitter="process_management.lifecycle.process_lifecycle:replace_hung_processes",
        sample=(
            "Inference slot 3 is stuck on a non-advancing sampling step (reported step 24/25 without "
            "advancing 3060 times); the ComfyUI generation will not return a result, replacing it "
            "(stuck-step watchdog)."
        ),
        dry_run_reason="the dry-run contract scenario's fake inference never loops on a non-advancing step",
    ),
    _signature(
        "post_processing_stall",
        r"seems to be stuck post processing",
        emitter="process_management.lifecycle.process_lifecycle:replace_hung_processes",
        sample="Process 1 seems to be stuck post processing (no progress for 120s); replacing it.",
        dry_run_reason="the dry-run contract scenario's fake post-processing lane never goes silent",
    ),
    _signature(
        "alchemy_form_stall",
        r"seems to be stuck running an alchemy form",
        emitter="process_management.lifecycle.process_lifecycle:replace_hung_processes",
        sample="Process 1 seems to be stuck running an alchemy form (no progress for 123s); replacing it.",
        dry_run_reason="the dry-run contract scenario's fake post-processing lane finishes every alchemy form",
    ),
    _signature(
        "post_processor_missing",
        r"PostProcessorNotOnDiskError: ",
        emitter=(
            "process_management.workers.post_process_process:_run_post_processing and _run_graph_alchemy, "
            "raised by _require_post_processor_on_disk"
        ),
        sample=(
            "Post-processing failed for job 0123abcd: PostProcessorNotOnDiskError: post-processor "
            "'RealESRGAN_x4plus' is in the model reference but not on disk; the download process fetches it"
        ),
        dry_run_reason="the dry-run post-processing lane consults no model managers",
    ),
    _signature(
        "dedicated_post_process_activity",
        r"(?:last_process_state=HordeProcessState\.(?:INFERENCE_POST_PROCESSING|POST_PROCESSING)\b|"
        r"Post-processing (?:job|for job|finished for job) [0-9a-fA-F]{8})",
        emitter=(
            "process_management.ipc.message_dispatcher:_dispatch_buffered_message wrapping "
            "process_management.lifecycle.process_info:HordeProcessInfo.__repr__"
        ),
        sample="Post-processing finished for job 284ef66f in 3.86 seconds on process 1.",
        flags=re.IGNORECASE,
    ),
    # --- VRAM readouts and breakers (hordelib-emitted, read verbatim from the child log) ---
    _signature(
        "low_vram_readout",
        r"Free VRAM: (?P<free_mb>\d+) MB",
        emitter="hordelib.comfy.model_management:free_memory",
        sample="Free VRAM: 316 MB (+5272 MB reclaimable torch cache; comfy sees 5588)",
        dry_run_reason=_HORDELIB_READOUT_NOT_EXERCISED,
    ),
    _signature(
        "low_vram_reserve_warning",
        r"Free VRAM \d+ MB is below the \d+ MB inference reserve",
        emitter="hordelib.comfy.model_management:free_memory",
        sample=(
            "Free VRAM 11 MB is below the 1219 MB inference reserve: sampling activations will stream from host RAM."
        ),
        dry_run_reason=_HORDELIB_READOUT_NOT_EXERCISED,
    ),
    _signature(
        # Logged once per load that skipped hordelib's force-full load while other models kept weights on the
        # device. hordelib does not force that load, and ComfyUI may still unload residents for room, so an OOM
        # after it is attributable to the residents that stayed. The line's ending differs between hordelib
        # versions, and the pattern matches both endings. The sample is built from the emitter's format string.
        "sampling_beside_resident_models",
        r"Sampling beside resident models: reason=(?P<reason>\w+) (?P<loading>.+?) loading (?P<loading_mb>\d+) MB "
        r"with (?P<resident_mb>\d+) MB of other models resident \((?P<resident>.*)\), free (?P<free_mb>-?\d+) MB; "
        r"(?:no forced eviction|load not forced, ComfyUI may still unload residents for room)",
        emitter="hordelib.execution.comfy_patches:_log_sampling_beside_resident_models",
        sample=(
            "Sampling beside resident models: reason=overflow Flux loading 11350 MB with 9420 MB of other models "
            "resident (FluxClipModel_), free 8120 MB; load not forced, ComfyUI may still unload residents for room"
        ),
        dry_run_reason=_CHILD_LOG_NOT_READ,
    ),
    _signature(
        "post_processing_breaker_tripped",
        r"Post-processing fault breaker tripped",
        emitter="process_management.process_manager:_apply_post_processing_fault_breaker",
        sample="Post-processing fault breaker tripped: 5 post-processing over-commit fault(s) in the last 10 minutes.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "post_processing_offer_withheld",
        r"Post-processing offer changed: (?P<before>unset|offered|withheld) -> withheld \((?P<reason>.+)\)$",
        emitter="process_management.jobs.job_popper:_note_post_processing_offer",
        sample=("Post-processing offer changed: offered -> withheld (2 post-processing jobs are already in hand)"),
        dry_run_reason=_OFFER_NEVER_WITHHELD,
    ),
    _signature(
        "post_processing_offer_restored",
        r"Post-processing offer changed: withheld -> offered$",
        emitter="process_management.jobs.job_popper:_note_post_processing_offer",
        sample="Post-processing offer changed: withheld -> offered",
        dry_run_reason=_OFFER_NEVER_WITHHELD,
    ),
    _signature(
        "post_processing_offer_first_offered",
        r"Post-processing offer changed: unset -> offered$",
        # The first pop of a session settles the offer from no prior state, so this is the edge that tells a
        # reader the offer was on from the start rather than unknown until the first withhold.
        emitter="process_management.jobs.job_popper:_note_post_processing_offer",
        sample="Post-processing offer changed: unset -> offered",
    ),
    # Written by workers up to 18.8.1, whose headroom gate closed on any free-VRAM reading under the
    # post-processing peak and reopened only after a sustained reading well above it. Kept so their bundles
    # still diagnose; the current gate logs a VRAM-arbiter verdict in different words.
    _signature(
        "post_processing_advertising_withheld_legacy",
        r"Withholding post-processing advertising: a driven card's measured free VRAM \((?P<free_mb>\d+)MB\)",
        emitter="process_management.process_manager:_apply_post_processing_headroom_gate",
        sample=(
            "Withholding post-processing advertising: a driven card's measured free VRAM (3054MB) is below the "
            "~3.5GB post-processing peak requirement, so a post-processing job would only fault at the lane. "
            "Attempting a one-shot idle-resident reclaim to free the card."
        ),
        dry_run_reason=_EARLIER_WORKER_VERSIONS_ONLY,
    ),
    _signature(
        "post_processing_advertising_holding_legacy",
        r"Holding post-processing advertising until free VRAM \((?P<free_mb>\d+)MB\)",
        emitter="process_management.process_manager:_apply_post_processing_headroom_gate",
        sample=(
            "Holding post-processing advertising until free VRAM (21396MB) sustains the ~8.5GB open requirement "
            "for 60s (steady-state proof)."
        ),
        dry_run_reason=_EARLIER_WORKER_VERSIONS_ONLY,
    ),
    _signature(
        "post_processing_advertising_restored_legacy",
        r"Re-advertising post-processing: a driven card's measured free VRAM \((?P<free_mb>\d+)MB\)",
        emitter="process_management.process_manager:_apply_post_processing_headroom_gate",
        sample=(
            "Re-advertising post-processing: a driven card's measured free VRAM (21242MB) held above the ~8.5GB "
            "open requirement (peak plus resident-shift margin) for the sustain window."
        ),
        dry_run_reason=_EARLIER_WORKER_VERSIONS_ONLY,
    ),
    _signature(
        "wddm_paging",
        r"WDDM demand-paging detected on worker processes",
        emitter="process_management.scheduling.inference_scheduler:note_wddm_paging",
        sample=(
            "WDDM demand-paging detected on worker processes (pid 23320: 4470MB shared, 15890MB local, card 0 free "
            "212MB of 16375MB, adapter dedicated 16163MB): shared GPU usage over the threshold while the card's "
            "dedicated memory is short or unread. Denying model retention and reclaiming idle resident VRAM "
            "(newest idle resident first)."
        ),
        dry_run_reason="WDDM demand-paging is a Windows driver signal the dry-run harness never produces",
    ),
    _signature(
        "post_processing_deferred",
        r"Deferring post-processing for job ([0-9a-f][0-9a-f-]{7,35})",
        emitter="process_management.workers.post_process_orchestrator:_ensure_lane_liveness_for_pending_work",
        sample=(
            "Deferring post-processing for job 3b678c36-1282-44b4-b062-f416ed7a1ba7: its chain (2629MB) "
            "cannot share the card with the sampling in progress; waiting for the card."
        ),
        dry_run_reason=_NOT_DETERMINISTIC,
    ),
    _signature(
        "post_processing_finished",
        r"Post-processing finished for job",
        emitter="process_management.ipc.message_dispatcher:_handle_post_process_result",
        sample="Post-processing finished for job 284ef66f in 3.86 seconds on process 1.",
    ),
    # --- Head-of-queue starvation (VRAM arbiter) ---
    _signature(
        "head_starvation_model",
        r"Head-of-queue (?P<model>.+?) deferred (?P<seconds>\d+)s >= \d+s with no verified progress",
        emitter="process_management.resources.vram_arbiter:_note_starvation_diagnostic",
        sample=(
            "Head-of-queue AlbedoBase XL (SDXL) deferred 130s >= 60s with no verified progress; it stays "
            "queued for the structural-wedge recovery supervisor to reroute. Measured: candidate 14573 MB vs "
            "available (device-free 19000 - reservations 0 - noise 819) = 18181 MB: does NOT fit."
        ),
        dry_run_reason=(
            "reachable only through a sustained scheduling starvation a short deterministic dry run does not sustain"
        ),
    ),
    _signature(
        "head_starvation_available",
        r"device-free (?P<free>\d+)",
        emitter="process_management.resources.vram_arbiter:_note_starvation_diagnostic",
        sample="device-free 19000 - reservations 0 - noise 819",
        dry_run_reason=(
            "reachable only through a sustained scheduling starvation a short deterministic dry run does not sustain"
        ),
        field_of="head_starvation_model",
    ),
    # --- Text backend load-time buffer sizes (printed by llama.cpp inside koboldcpp) ---
    _signature(
        "text_backend_model_buffer",
        r"^\S+:\s+(?P<device>\S+) model buffer size =\s+(?P<mebibytes>[\d.]+) MiB",
        emitter="koboldcpp.llama.cpp:load_tensors",
        sample="load_tensors:        CUDA0 model buffer size =  1918.35 MiB",
        dry_run_reason=_TEXT_BACKEND_NOT_LAUNCHED,
        flags=re.MULTILINE,
    ),
    _signature(
        "text_backend_kv_buffer",
        r"^\S+:\s+(?P<device>\S+) KV buffer size =\s+(?P<mebibytes>[\d.]+) MiB",
        emitter="koboldcpp.llama.cpp:llama_kv_cache",
        sample="llama_kv_cache:      CUDA0 KV buffer size =   476.00 MiB",
        dry_run_reason=_TEXT_BACKEND_NOT_LAUNCHED,
        flags=re.MULTILINE,
    ),
    _signature(
        "text_backend_compute_buffer",
        r"^\S+:\s+(?P<device>\S+) compute buffer size =\s+(?P<mebibytes>[\d.]+) MiB",
        emitter="koboldcpp.llama.cpp:sched_reserve",
        sample="sched_reserve:      CUDA0 compute buffer size =   278.79 MiB",
        dry_run_reason=_TEXT_BACKEND_NOT_LAUNCHED,
        flags=re.MULTILINE,
    ),
    # --- Text generation flow: jobs a backend refuses as busy ---
    _signature(
        "text_backend_wedged",
        r"The text backend at (?P<address>\S+) has (?:answered busy|returned busy responses) for (?P<seconds>\d+)s "
        r"\((?P<answers>\d+) (?:busy answers|responses)\) "
        r"(?:with no job receiving text|without sending text to any job)"
        r"(?: \[(?:backend counters: (?P<generations_at_start>\d+) generations completed at spell start, "
        r"(?P<generations_now>\d+) now, idle (?P<idle>yes|no|unknown), queue (?P<queue>\d+|unknown)"
        r"|(?P<no_counters>backend reports no counters))\])?",
        # Every line the wedge hold writes opens this way: the relaunch, the relaunch already under way, the
        # attached backend, and the exhausted relaunch bound. The bracket states the backend's own counters at
        # the decision; a worker from before the counters wrote no bracket, so the group is optional.
        emitter="process_management.jobs.text_generation_coordinator:_enter_wedge_hold",
        sample=(
            "The text backend at http://127.0.0.1:5001 has returned busy responses for 64s (5 responses) without "
            "sending text to any job [backend counters: 41 generations completed at spell start, "
            "41 now, idle no, queue 2]. "
            "It appears stuck. Relaunching it (relaunch 1 of 3 without a successful generation). Text jobs are not "
            "popped until it responds again."
        ),
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    _signature(
        "text_backend_wedge_relaunch_bound",
        r"after (?P<relaunches>\d+) relaunches with no successful generation between them\. "
        r"It is not relaunched again",
        emitter="process_management.jobs.text_generation_coordinator:_enter_wedge_hold",
        sample=(
            "The text backend at http://127.0.0.1:5001 has returned busy responses for 64s (5 responses) without "
            "sending text to any job [backend reports no counters], after 3 relaunches with no successful generation "
            "between them. It is not relaunched again, and no text jobs are popped until it generates or restarts. "
            "Look in logs/text_backend.log for "
            "`find_slot` or `failed to find a memory slot`: parallel requests share one context pool of "
            "`text_threads` x `max_context_length` tokens, which the worker opens at launch, so those lines mean "
            "the pool still ran out. `text_threads: 1` only confirms that cause. It does not fix the context size."
        ),
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    _signature(
        "text_backend_busy_reoffer",
        r"Text backend busy for job (?P<job>[0-9a-fA-F]{8}), re-offering it",
        emitter="process_management.jobs.text_generation_coordinator:_offer_until_answered",
        sample=(
            "Text backend busy for job 6dbc2470, re-offering it: Text backend is already generating (backend at "
            'http://127.0.0.1:5001, generation 6dbc2470-de25-45d6-b003-606cc79cd552, status 503: {"detail": '
            '{"msg": "Server is busy; please try again later.", "type": "service_unavailable"}})'
        ),
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    _signature(
        "text_backend_busy_fault_legacy",
        r"Text backend was busy for all (?P<attempts>\d+) attempts at job (?P<job>[0-9a-fA-F]{8}); faulting it",
        # Written by workers from before the wedge hold, which faulted a job after a fixed number of busy
        # answers. Kept so their bundles still diagnose; a current worker re-offers until the job's ttl.
        emitter="process_management.jobs.text_generation_coordinator:_offer_until_answered",
        sample=(
            "Text backend was busy for all 5 attempts at job 6dbc2470; faulting it rather than holding it longer: "
            "Text backend is already generating (backend at http://127.0.0.1:5001, generation "
            "6dbc2470-de25-45d6-b003-606cc79cd552, status 503: ...)"
        ),
        dry_run_reason="written only by workers from before the wedge hold, which this codebase no longer emits",
    ),
    _signature(
        "text_job_fault_reported",
        r"Reported text job (?P<job>[0-9a-fA-F]{8}) as faulted to the horde",
        emitter="process_management.jobs.text_generation_coordinator:_note_submitted",
        sample="Reported text job 6dbc2470 as faulted to the horde",
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    _signature(
        "text_job_submitted",
        r"Submitted text job (?P<job>[0-9a-fA-F]{8}) ",
        emitter="process_management.jobs.text_generation_coordinator:_note_submitted",
        sample="Submitted text job 817d78c0 for 0.66 kudos. Job popped 3.84 seconds ago.",
        dry_run_reason=_TEXT_FLOW_NOT_EXERCISED,
    ),
    _signature(
        "alchemy_already_submitted",
        r"Alchemy form (?P<form>\S+) was already submitted on the horde\. Recorded as delivered with no reward\.",
        emitter="process_management.jobs.alchemy_popper:AlchemyCoordinator._submit_single_form",
        sample=(
            "Alchemy form 5c3e8f1a-2b4d-4f6e-8a0c-1e3f5a7b9d2c was already submitted on the horde. Recorded as "
            "delivered with no reward. Horde response: Processing Generation with ID "
            "5c3e8f1a-2b4d-4f6e-8a0c-1e3f5a7b9d2c already submitted."
        ),
        dry_run_reason="a dry run does not submit to the horde, so no submit is refused as already submitted",
    ),
    _signature(
        "hordelib_identity",
        r"hordelib: (?P<version>\S+) \((?P<source>[^)]+)\)",
        emitter="process_management.resources.run_metrics:WorkerRunMetrics.record_session_start",
        sample="hordelib: 7.9.0 (editable hordelib gc3202bd0.modified)",
    ),
    _signature(
        "post_processing_phase_split",
        r"Post-processing finished for job [0-9a-fA-F]{8} in (?P<total>[\d.]+) seconds on process (?P<process>\d+) "
        r"\(chain (?P<chain>[\d.]+)s, encode (?P<encode>[\d.]+)s, (?P<width>\d+)x(?P<height>\d+), "
        r"(?P<operations>[^)]*)\)\.",
        emitter="process_management.ipc.message_dispatcher:_handle_post_process_result",
        sample="Post-processing finished for job 284ef66f in 3.86 seconds on process 1 "
        "(chain 2.50s, encode 0.31s, 2048x1536, GFPGAN, RealESRGAN_x4plus).",
        dry_run_reason=_LANE_MEASUREMENTS_NOT_SENT,
    ),
    _signature(
        "idle_fill_offer",
        r"Idle-fill offer: rung (?P<rung>\d+) of (?P<rungs>\d+), (?P<models>\d+) model\(s\) "
        r"at max_power (?P<max_power>\d+)",
        emitter="process_management.jobs.job_popper:JobPopper._apply_idle_fill_ladder",
        sample="Idle-fill offer: rung 2 of 4, 3 model(s) at max_power 32",
        dry_run_reason=_IDLE_FILL_NOT_ARMED,
    ),
    _signature(
        "ended_job_ownership_released",
        r"Released process (?P<process>\d+)'s ownership of job (?P<job_id>\S+): "
        r"the job ended without a result from that lane\.",
        emitter="process_management.process_manager:HordeWorkerProcessManager._control_loop_tick",
        sample="Released process 3's ownership of job 0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0: "
        "the job ended without a result from that lane.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "reclaim_lane_hold",
        r"Reclaim ladder: keeping the (?P<lane>[\w-]+) lane down until job (?P<job_id>\S+) finishes sampling.",
        emitter="process_management.resources.reclaim_ladder:VerifiedReclaimLadder._unwind_restore_obligations",
        sample="Reclaim ladder: keeping the post-processing lane down until job "
        "0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0 finishes sampling.",
        dry_run_reason=_RECLAIM_HOLD_NOT_EXERCISED,
    ),
    _signature(
        "reclaim_lane_restored_for_waiting_job",
        r"Reclaim ladder: restoring the (?P<lane>[\w-]+) lane while job (?P<job_id>\S+) still waits, since the job "
        r"waits on that lane\.",
        emitter="process_management.resources.reclaim_ladder:VerifiedReclaimLadder._unwind_restore_obligations",
        sample="Reclaim ladder: restoring the post-processing lane while job 9dcb145f-ebfb-4585-99e5-311e343a8511 "
        "still waits, since the job waits on that lane.",
        dry_run_reason=_RECLAIM_HOLD_NOT_EXERCISED,
    ),
    _signature(
        "idle_fill_armed",
        r"Idle-fill armed: head job model (?P<model>.+) waited (?P<waited>\d+)s for dispatch",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._update_idle_fill_arm",
        sample="Idle-fill armed: head job model AlbedoBase XL (SDXL) waited 7s for dispatch",
        dry_run_reason=_IDLE_FILL_NOT_ARMED,
    ),
    _signature(
        "idle_fill_disarmed",
        r"Idle-fill disarmed: the head is no longer starved or no inference sibling is free",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._disarm_idle_fill",
        sample="Idle-fill disarmed: the head is no longer starved or no inference sibling is free",
        dry_run_reason=_IDLE_FILL_NOT_ARMED,
    ),
    _signature(
        "advertised_models",
        r"Advertising models in pop request: (?P<models>\d+) ",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample="Advertising models in pop request: 2 [\"'Anima-Turbo-v1.1'\", \"'Babes'\"]",
    ),
    _signature(
        "card_scoped_pop",
        r"Card-scoped pop: selecting card (?P<device>\d+) due to ",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample=(
            "Card-scoped pop: selecting card 1 due to heterogeneous offer rotation. The request includes only "
            "combinations supported by that card."
        ),
        dry_run_reason=(
            "the dry-run harness drives two cards with one profile and keeps both fed, so it does not scope a "
            "pop to one card"
        ),
    ),
    _signature(
        "no_job_available",
        r"^No job available\. .*\(Skipped reasons: (?P<reasons>\{.*\})\)$",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample="No job available. (Skipped reasons: {'models': 157, 'worker_id': 1, 'max_pixels': 46})",
    ),
    _signature(
        "models_skip_count",
        r"'models': (?P<count>\d+)",
        emitter="process_management.jobs.job_popper:api_job_pop",
        sample="'models': 157",
        field_of="no_job_available",
        dry_run_reason="the dry-run harness's canned horde skips no job for the models offered",
    ),
    _signature(
        "reclaim_ladder_reread_before_teardown",
        r"Reclaim ladder: re-read device (?P<device>\d+) before the (?P<rung>[\w_]+) rung and added "
        r"(?P<added>\d+) cheaper rung\(s\) ahead of it, first (?P<first_kind>[\w_]+) on (?P<tenant>.+)\.",
        emitter="process_management.resources.reclaim_ladder:VerifiedReclaimLadder._issue_next",
        sample=(
            "Reclaim ladder: re-read device 0 before the pause_pp_lane rung and added 1 cheaper rung(s) ahead of "
            "it, first unload_idle_model on model#5."
        ),
        dry_run_reason=_RECLAIM_HOLD_NOT_EXERCISED,
    ),
    _signature(
        "service_lane_stopped",
        r"(?P<owner>Reclaim ladder|Whole-card residency[^:]*): stopping the (?P<lane>[\w-]+) lane to free its VRAM "
        r"context\.",
        emitter="process_management.lifecycle.process_lifecycle:ProcessLifecycleManager.pause_post_process_off_gpu",
        sample="Reclaim ladder: stopping the post-processing lane to free its VRAM context.",
        dry_run_reason=_RECLAIM_HOLD_NOT_EXERCISED,
    ),
    _signature(
        "service_lane_restarted",
        r"(?P<owner>Reclaim ladder|Whole-card residency[^:]*): restarting the (?P<lane>[\w-]+) lane after releasing "
        r"the card\.",
        emitter="process_management.lifecycle.process_lifecycle:ProcessLifecycleManager.restore_post_process_off_gpu",
        sample="Reclaim ladder: restarting the post-processing lane after releasing the card.",
        dry_run_reason=_RECLAIM_HOLD_NOT_EXERCISED,
    ),
    _signature(
        "service_lane_left_down",
        r"(?P<owner>Reclaim ladder|Whole-card residency[^:]*): leaving the (?P<lane>[\w-]+) lane down until a job "
        r"needs it\.",
        emitter="process_management.lifecycle.process_lifecycle:ProcessLifecycleManager.restore_utilities_off_gpu",
        sample="Reclaim ladder: leaving the image-utilities lane down until a job needs it.",
        dry_run_reason=_RECLAIM_HOLD_NOT_EXERCISED,
    ),
    _signature(
        "extended_controlnet_lane_hold",
        r"Holding extended-ControlNet job (?P<job_id>\S+) for the image-utilities lane, which cannot serve control "
        r"type (?P<control_type>\S+) yet\.",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler.reconcile_utilities_lane_holds",
        sample=(
            "Holding extended-ControlNet job 6cf4693b for the image-utilities lane, which cannot serve control "
            "type lineart yet."
        ),
        dry_run_reason=_UTILITIES_LANE_NOT_WANTED,
    ),
    _signature(
        "inference_result_lost",
        r"Process (?P<process>\d+) returned to idle while job (?P<job_id>\S+) was still in progress; its inference "
        r"result was lost\.",
        emitter="process_management.ipc.message_dispatcher:MessageDispatcher._reap_lost_inference_result",
        sample="Process 2 returned to idle while job 0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0 was still in progress; "
        "its inference result was lost. Releasing the job so it can be retried.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "inference_result_job_missing",
        r"Job (?P<job_id>\S+) not found in jobs_in_progress\. Did it fault\? \(Process (?P<process>\d+)\)",
        emitter="process_management.ipc.message_dispatcher:_handle_inference_result",
        sample="Job 0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0 not found in jobs_in_progress. Did it fault? (Process 2)",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "unpriced_sampling_window",
        r"Clearance lease on device (?P<device>\d+): process (?P<process>\d+) entered its denoise loop without a "
        r"recorded grant",
        emitter="process_management.scheduling.clearance_lease:ClearanceController._reconcile_grants",
        sample="Clearance lease on device 0: process 2 entered its denoise loop without a recorded grant "
        "(unpriced sampling window); liveness preserved.",
        dry_run_reason=_NO_FAULT,
    ),
    _signature(
        "clearance_stage_granted",
        r"Clearance lease on device (?P<device>\d+): cleared process (?P<process>\d+) to stage its weights ahead "
        r"of its sample window",
        emitter="process_management.scheduling.clearance_lease:ClearanceController._clear_stage",
        sample="Clearance lease on device 0: cleared process 2 to stage its weights ahead of its sample window.",
        dry_run_reason=_CLEARANCE_LEASE_NOT_EXERCISED,
    ),
    _signature(
        "clearance_sample_granted",
        r"Clearance lease on device (?P<device>\d+): cleared process (?P<process>\d+) into its load-and-sample "
        r"window",
        emitter="process_management.scheduling.clearance_lease:ClearanceController._clear",
        sample="Clearance lease on device 0: cleared process 2 into its load-and-sample window.",
        dry_run_reason=_CLEARANCE_LEASE_NOT_EXERCISED,
    ),
    _signature(
        "clearance_booking_rebooked",
        r"Clearance booking for job (?P<job>\S+) on process (?P<process>\d+) went from (?P<before_mb>\d+) MB to "
        r"(?P<after_mb>\d+) MB at the (?P<moment>stage grant|sample grant|encode boundary)\.",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._log_clearance_booking",
        sample=(
            "Clearance booking for job a7e54dd6 on process 2 went from 2048 MB to 9214 MB at the sample grant. The "
            "encode boundary report has not arrived, so the grant's charge is held whole until it does."
        ),
        dry_run_reason=_CLEARANCE_LEASE_NOT_EXERCISED,
    ),
    _signature(
        "clearance_stage_refused",
        r"Clearance lease on device (?P<device>\d+): stage grant for process (?P<process>\d+) refused by admission",
        emitter="process_management.scheduling.clearance_lease:ClearanceController._note_stage_refusal",
        sample="Clearance lease on device 0: stage grant for process 2 refused by admission.",
        dry_run_reason=_CLEARANCE_LEASE_NOT_EXERCISED,
    ),
    _signature(
        "clearance_reserve_restored",
        r"Clearance lease on device (?P<device>\d+): restored the (?P<reserve_mb>\d+)MB activation reserve of "
        r"process (?P<process>\d+)'s unconsumed grant after its job start\.",
        emitter=(
            "process_management.scheduling.clearance_lease:ClearanceController._refresh_unconsumed_grant_figures"
        ),
        sample="Clearance lease on device 0: restored the 1219MB activation reserve of process 4's unconsumed "
        "grant after its job start.",
        dry_run_reason=_CLEARANCE_LEASE_NOT_EXERCISED,
    ),
    _signature(
        "clearance_stage_hold",
        r"Clearance held for process (?P<process>\d+) \((?P<model>.+?)\): stage (?P<clause>\w+);",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._log_clearance_hold",
        sample=(
            "Clearance held for process 2 (WAI-NSFW-illustrious-SDXL): stage defer; candidate 6600MB (child already "
            "holds 2100MB) vs device free 9000MB, available 5200MB, reserve 1024MB, outstanding reservations "
            "3300MB, noise buffer 500MB; reclaim run: none; outstanding by unit: none. The staged child waits for "
            "room (or samples via its lease-acquire timeout); this repeats at most once per distinct cause."
        ),
        dry_run_reason=_CLEARANCE_LEASE_NOT_EXERCISED,
    ),
    _signature(
        "dispatch_to_first_step",
        r"Job (?P<job>[0-9a-fA-F]{8}) took (?P<seconds>[\d.]+)s from dispatch to first step \((?P<residency>\w+)\)",
        emitter="process_management.scheduling.performance_model:PerformanceModel.on_job_finalized",
        sample=(
            "Job 3b2aba51 took 1.36s from dispatch to first step (resident) for signature "
            "stable_diffusion_xl|<=1.3MP|<=20|1|nocn|hires"
        ),
    ),
    _signature(
        "dominant_run_opened",
        r"Dominant-model run for (?P<model>.+?) on device (?P<device>\d+): no offered model",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._note_dominant_run",
        sample=(
            "Dominant-model run for Flux.1-Schnell fp8 (Compact) on device 0: no offered model can sample beside "
            "it, so the offer narrows to it and its weights stay on the card between its jobs; nothing is torn down."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "dominant_run_ended",
        r"Dominant-model run for (?P<model>.+?) ended(?: because|: its jobs drained)",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._end_dominant_run",
        sample=(
            "Dominant-model run for Flux.1-Schnell fp8 (Compact) ended because the head job for Krea2-Turbo_fp8 "
            "has waited 135s since pop, past the anti-starvation bound."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "dominant_run_ended_starved_head",
        r"Dominant-model run for (?P<model>.+?) ended because the head job for (?P<head>.+?) has waited "
        r"(?P<seconds>\d+)s since pop, past the anti-starvation bound",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._end_dominant_run",
        sample=(
            "Dominant-model run for Flux.1-Schnell fp8 (Compact) ended because the head job for Moss-Image-Base "
            "has waited 207s since pop, past the anti-starvation bound."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
    _signature(
        "whole_card_prestage",
        r"Pre-staging whole-card head (?P<model>.+?) into a spare process's RAM",
        emitter="process_management.scheduling.inference_scheduler:InferenceScheduler._begin_whole_card_residency",
        sample=(
            "Pre-staging whole-card head Qwen-Image_fp8 into a spare process's RAM while the in-flight job "
            "finishes; the device will be reserved for it (idle siblings stopped and safety moved off-GPU) once it "
            "frees, so its weights are loaded before it samples instead of after."
        ),
        dry_run_reason=_WHOLE_CARD_NOT_EXERCISED,
    ),
]

SIGNATURES: dict[str, LogSignature] = {signature.name: signature for signature in _SIGNATURE_LIST}
"""Every worker log line the analysis package parses, keyed by signature name."""


def pattern_for(name: str) -> re.Pattern[str]:
    """Return the compiled pattern registered under ``name``.

    Args:
        name: A key of :data:`SIGNATURES`.

    Returns:
        The compiled pattern.

    Raises:
        KeyError: If no signature is registered under that name.
    """
    return SIGNATURES[name].pattern
