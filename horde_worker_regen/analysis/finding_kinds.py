"""The declared set of diagnoses ``horde-log diagnose`` can reach, and the shape of one.

A finding id is a compatibility surface: it keys the ``diagnose --json`` output, the dashboard's
Diagnostics tab, the ``see also:`` cross-references, and the catalogue in
``docs/reference/log_findings.md``. Declaring the set here rather than at each emit site is what makes a
cross-reference checkable and a catalogue entry enforceable.

Public surface:

- :class:`Severity`: how urgent a finding is, and the report's sort key.
- :class:`FindingKind`: one member per diagnosis; its value is the printed id.
- :class:`FindingSpec`: the per-kind constants (catalogue title, invariant remediation, default
  cross-reference).
- :data:`FINDING_SPECS`: the table, one entry per kind.
- :class:`Finding`: one emitted diagnosis, pairing a kind with the measurement that produced it.

This module deliberately imports nothing from the rest of the analysis package: the detectors, the
report renderers and the catalogue test all read the table, so it has to sit below all of them.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field


class Severity(enum.StrEnum):
    """Urgency and sort order for a finding (critical first).

    The badge for each level comes from :data:`SEVERITY_BADGE_WORDS`. Enum values are
    the IDs used in JSON output and the catalogue.
    """

    CRITICAL = "critical"
    """The worker is losing work or will be paused by the horde."""
    WARNING = "warning"
    """Something is wrong or wasteful and the reader should look."""
    SUGGESTION = "suggestion"
    """Nothing is wrong. A change would likely earn more."""
    INFO = "info"
    """Context for the reader. Action is not required."""


SEVERITY_ORDER: Mapping[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.WARNING: 1,
    Severity.SUGGESTION: 2,
    Severity.INFO: 3,
}
"""The report's sort key: most urgent first."""

SEVERITY_BADGE_WORDS: Mapping[Severity, str] = {
    Severity.CRITICAL: "Fix now",
    Severity.WARNING: "Check",
    Severity.SUGGESTION: "Try",
    Severity.INFO: "Note",
}
"""What the badge says to the reader: what to do with the finding, not a level name to decode."""


class FindingKind(enum.StrEnum):
    """Every diagnosis a detector can emit, by the id it prints.

    The values are the ids operators, the JSON output and the catalogue already use, so they are fixed:
    renaming one is a breaking change to all three, not a refactor.
    """

    CRASH_ON_START_LOOP = "crash_on_start_loop"
    PRELOAD_KILLS_CHILD_LOOP = "preload_kills_child_loop"
    EMPTY_MODEL_POP_CASCADE = "empty_model_pop_cascade"
    DOOMED_POOL_NO_GIVEUP = "doomed_pool_no_giveup"
    GAVE_UP_CLEAN = "gave_up_clean"
    STUCK_INFERENCE_STEP = "stuck_inference_step"
    POST_PROCESSING_VRAM_STALL = "post_processing_vram_stall"
    POST_PROCESSING_OFFER_WITHHELD = "post_processing_offer_withheld"
    IDLE_FILL_OFFER_STUCK = "idle_fill_offer_stuck"
    SERVICE_LANE_RESTART_CHURN = "service_lane_restart_churn"
    LANE_DOUBLE_DISPATCH_SIGNATURE = "lane_double_dispatch_signature"
    ORPHAN_WEDGE = "orphan_wedge"
    INFERENCE_SLOT_RETIRED = "inference_slot_retired"
    SAFETY_START_ESCALATED_TO_CPU = "safety_start_escalated_to_cpu"
    INFERENCE_LANE_REPLACED = "inference_lane_replaced"
    INFERENCE_SLOT_QUARANTINED = "inference_slot_quarantined"
    LANE_FAULT_RULE_MISFIRE = "lane_fault_rule_misfire"

    OOM = "oom"
    SWALLOWED_OOM = "swallowed_oom"
    FILE_DESCRIPTOR_EXHAUSTION = "file_descriptor_exhaustion"
    PAGEFILE_EXHAUSTION = "pagefile_exhaustion"
    ACCELERATOR_DRIVER_FAULT = "accelerator_driver_fault"
    DEVICE_READING_MISSING = "device_reading_missing"
    SCHEDULER_STARVATION_WEDGE = "scheduler_starvation_wedge"
    UNPRICED_SAMPLING_WINDOWS = "unpriced_sampling_windows"
    STAGE_OUTLIVED_SAMPLE_GRANT = "stage_outlived_sample_grant"
    STAGE_REFUSALS = "stage_refusals"
    UNSATISFIABLE_HEAD_STARVATION = "unsatisfiable_head_starvation"
    RESIDENCY_RECONCILIATION_HOLDS = "residency_reconciliation_holds"
    WHOLE_CARD_CONVERGENCE_WEDGE = "whole_card_convergence_wedge"
    WHOLE_CARD_NONHEAD_RESIDENCY_STARVATION = "whole_card_nonhead_residency_starvation"
    WHOLE_CARD_RESIDENCY_CHURN = "whole_card_residency_churn"
    WHOLE_CARD_POP_CLAIM_EPISODES = "whole_card_pop_claim_episodes"
    WHOLE_CARD_POP_CLAIM_MONOPOLY = "whole_card_pop_claim_monopoly"
    MODEL_CHURN = "model_churn"
    HOST_RAM_STARVATION = "host_ram_starvation"

    MULTI_CARD_DISPATCH_SERIALIZATION = "multi_card_dispatch_serialization"
    CARD_IDLE_BEHIND_OTHER_CARD_WORK = "card_idle_behind_other_card_work"
    HEAD_DISPATCH_STALL = "head_dispatch_stall"
    SLOW_GENERATION_DROP_SPIRAL = "slow_generation_drop_spiral"
    POST_PROCESSING_DEFERRAL_STARVATION = "post_processing_deferral_starvation"
    SAFETY_STAGE_STALL = "safety_stage_stall"
    SAFETY_STAGE_CAPACITY = "safety_stage_capacity"
    SAFETY_CHECK_CPU_FALLBACK = "safety_check_cpu_fallback"
    POP_LIVENESS_FULL_QUEUE = "pop_liveness_full_queue"
    PARENT_LOOP_STALL = "parent_loop_stall"
    LANE_PLACEMENT = "lane_placement"
    UTILITIES_LANE_BRINGUP_TIMEOUT = "utilities_lane_bringup_timeout"
    SUPERVISOR_CHANNEL_LOST = "supervisor_channel_lost"

    FORCED_MAINTENANCE = "forced_maintenance"
    CONSECUTIVE_FAILURE_PAUSE = "consecutive_failure_pause"
    POP_API_ERROR_DOMINANCE = "pop_api_error_dominance"
    POP_GOVERNOR_DOMINANCE = "pop_governor_dominance"
    FAULTED_JOB_CENSUS = "faulted_job_census"
    MODEL_REFERENCE_SAMPLE_FAULT = "model_reference_sample_fault"
    ALCHEMY_ALREADY_SUBMITTED = "alchemy_already_submitted"
    TEXT_BACKEND_WEDGED = "text_backend_wedged"

    MODEL_ECONOMICS = "model_economics"
    SESSION_SUMMARY = "session_summary"
    BENCHMARK_COVERAGE_INCOMPLETE = "benchmark_coverage_incomplete"
    BENCHMARK_CONCURRENCY_UNOBSERVED = "benchmark_concurrency_unobserved"

    # Read from the running worker's state by the dashboard's Insights tab, never from a log.
    FAULT_RATE = "fault_rate"
    VRAM_PRESSURE = "vram_pressure"
    LOW_DUTY_CYCLE = "low_duty_cycle"
    LOW_DEMAND_IDLE = "low_demand_idle"
    EXTRA_SLOW_BATCHING = "extra_slow_batching"
    MODEL_POOL_OFF_SWAPS = "model_pool_off_swaps"
    MODEL_POOL_STALE_DEMAND = "model_pool_stale_demand"
    MODEL_POOL_UNPRODUCTIVE_SEATS = "model_pool_unproductive_seats"
    MODEL_POOL_RESIDENT_MATCHES = "model_pool_resident_matches"
    CLAIMED_MODEL_EARNS_BELOW_REST = "claimed_model_earns_below_rest"
    MODEL_EARNS_BELOW_REST = "model_earns_below_rest"
    CARD_EARNING_RESTARTED = "card_earning_restarted"
    STARTUP_MEMORY_FIGURES_DISAGREE = "startup_memory_figures_disagree"


@dataclass(frozen=True)
class FindingSpec:
    """Text and references shared by every finding of one kind.

    The title is the catalogue name. A finding can override the displayed title without changing
    the catalogue or its cross-references.

    ``action`` is the advice common to every finding of the kind. The detector can append advice
    based on the session. When the spec's action is empty, the detector supplies the full advice.
    ``detail`` explains the mechanism. The CLI prints it and the dashboard collapses it.

    ``see_also`` must refer to a declared diagnosis. ``reference_page`` must refer to an existing
    documentation file. A finding can include both.
    """

    kind: FindingKind
    title: str
    action: str = ""
    detail: str = ""
    see_also: FindingKind | None = None
    reference_page: str | None = None
    """A repository-relative path to the documentation for this diagnosis.

    Set this when the remedy needs more explanation than fits in the finding. A test checks that
    the page exists so a moved or renamed page does not result in a broken link.
    """


def _spec_table(*specs: FindingSpec) -> Mapping[FindingKind, FindingSpec]:
    """Index the specs by kind, refusing a duplicate or a kind declared twice."""
    table: dict[FindingKind, FindingSpec] = {}
    for spec in specs:
        if spec.kind in table:
            raise ValueError(f"duplicate FindingSpec for {spec.kind}")
        table[spec.kind] = spec
    return table


FINDING_SPECS: Mapping[FindingKind, FindingSpec] = _spec_table(
    FindingSpec(
        kind=FindingKind.BENCHMARK_COVERAGE_INCOMPLETE,
        title="Some benchmark checks were not completed",
        action=(
            "Read each unfinished check's reason in the benchmark report. "
            "Remove an optional run limit or prepare missing models before rerunning."
        ),
        detail=(
            "Untested settings do not establish a card limit. "
            "Estimates and checks that did not finish remain separate from measured failures."
        ),
        reference_page="docs/reference/cli.md",
    ),
    FindingSpec(
        kind=FindingKind.BENCHMARK_CONCURRENCY_UNOBSERVED,
        title="Concurrent sampling was not confirmed",
        action=(
            "Read the benchmark report and worker logs before changing thread settings. "
            "Jobs that finish one at a time do not confirm concurrent sampling."
        ),
        detail=(
            "The jobs completed without the requested sampling overlap. "
            "Short jobs, model loading or ordinary scheduling restrictions can prevent overlap."
        ),
        reference_page="docs/explanation/architecture.md",
    ),
    FindingSpec(
        kind=FindingKind.HOST_RAM_STARVATION,
        title="System RAM pressure is holding back jobs",
        action=(
            "Update the worker, then check which other programs are using system RAM. "
            "Run `horde-log bundle` and report continued holds or repeated process restarts."
        ),
        detail=(
            "The worker held new jobs or postponed model loads because system RAM was short. "
            "The evidence lists the measured memory, the ordered requirements, and process restarts. "
            "Older workers used the RAM reserve as a soft hold and charged checkpoint swaps as whole processes."
        ),
        reference_page="docs/explanation/resource_governance.md",
    ),
    # --- Startup and process lifecycle ---
    FindingSpec(
        kind=FindingKind.CRASH_ON_START_LOOP,
        title="Image processes crash on start",
        detail=(
            "The worker cannot serve jobs until its image processes start. Each process is started again "
            "after a crash. After repeated crashes the worker stops using it, and when none are left it stops "
            "itself. The error is read from the process's start-up log, since the main process only sees the "
            "exit code. When the error came from preparing the shared ComfyUI environment, the usual cause is "
            "several processes cloning custom nodes into one directory at once. A clone cut off partway leaves "
            "files that are not overwritten on later starts."
        ),
    ),
    FindingSpec(
        kind=FindingKind.PRELOAD_KILLS_CHILD_LOOP,
        title="One model crashes every process that loads it",
        action="Remove the model from your model list, then download it again before adding it back.",
        detail=(
            "A process that dies while loading a model is replaced, and the same model is sent to the new "
            "one, so no single process shows a pattern. Grouping the deaths by model is what reveals it. A "
            "file that fails a size or hash check against the model reference is corrupt on disk. One that "
            "verifies cannot be loaded by this build, and has to stay out of rotation until that is resolved."
        ),
        see_also=FindingKind.EMPTY_MODEL_POP_CASCADE,
    ),
    FindingSpec(
        kind=FindingKind.EMPTY_MODEL_POP_CASCADE,
        title="The horde sent jobs with no model name",
        detail=(
            "A job offer names the model to run. When the name is blank, a current worker refuses the job "
            "and never loads a nameless model or counts the blank name against a real one. The rest of the "
            "model list keeps serving. Each refused offer is still a job that could not run on this worker."
        ),
        see_also=FindingKind.PRELOAD_KILLS_CHILD_LOOP,
    ),
    FindingSpec(
        kind=FindingKind.DOOMED_POOL_NO_GIVEUP,
        title="The worker kept restarting processes that could not recover",
        action="Fix the crash in the crash-on-start finding, then restart the worker.",
        detail=(
            "When every image process has crashed on start the worker is meant to stop itself so a "
            "supervisor can restart it. Here it kept rebuilding the processes instead. The stop only fires "
            "when every process is out of use at the same moment, and a rebuild briefly brings one back, so "
            "the moment never came. Fixing the crash is the only remedy."
        ),
        see_also=FindingKind.CRASH_ON_START_LOOP,
    ),
    FindingSpec(
        kind=FindingKind.GAVE_UP_CLEAN,
        title="The worker stopped itself after its processes could not be restored",
        action="Fix the crash in the crash-on-start finding, then start the worker again.",
        detail=(
            "Stopping is the intended outcome when repeated rebuilds cannot restore a working image process. "
            "A supervisor or service manager can then restart the worker once the cause is fixed. This is "
            "not a hang."
        ),
    ),
    FindingSpec(
        kind=FindingKind.STUCK_INFERENCE_STEP,
        title="A job repeated one sampling step and never finished",
        action=(
            "Check the process log just before the restart for a LoRA shape error, and stop pairing that "
            "LoRA with that model. If healthy jobs are being restarted, raise `inference_stuck_step_repeat_limit`."
        ),
        detail=(
            "The process kept reporting the same step, usually the last one, while still sending heartbeats, "
            "so the silence timeout could not catch it. The stuck-step check restarted it on the repeat count "
            "instead. The usual trigger is a LoRA built for one model family applied to another, such as an "
            "SD1.5 LoRA on an SDXL model. The log then shows a burst of shape errors before the final step "
            "hangs. Each occurrence lost the job in flight and held the process's VRAM until the restart."
        ),
    ),
    FindingSpec(
        kind=FindingKind.POST_PROCESSING_VRAM_STALL,
        title="Post-processing ran out of room on the card",
        detail=(
            "An upscale or face fix peaks after sampling, and that peak competes with the image models and "
            "the other processes on the same card. When it does not fit, ComfyUI falls back to slower tiled "
            "or streamed execution or stalls outright. A process can free only its allocated memory, so making room "
            "is the worker's job. With the VRAM budget on, the post-processing peak is priced before it starts "
            "and idle models are unloaded to fit it. The `post_processing_fault_breaker_enabled` breaker turns "
            "post-processing off after repeated stalls, so the worker stops taking jobs that cannot be completed, and "
            "turns it back on after a stall-free fault window."
        ),
        reference_page="docs/explanation/performance_and_backpressure.md",
    ),
    FindingSpec(
        kind=FindingKind.POST_PROCESSING_OFFER_WITHHELD,
        title="Post-processing was not offered to the horde",
        detail=(
            "The worker can send its job request with post-processing off while the config says on. It logs the "
            "reason each time. It does so after repeated post-processing faults (the fault breaker), when no "
            "card has room for the post-processing peak, or when post-processing is paused to free memory. "
            "It also does so while the post-processing models are not on disk, or with too many "
            "post-processing jobs already in hand. "
            "While it is off, requests with an upscaler or face fixer cannot be assigned to this worker."
        ),
        see_also=FindingKind.POST_PROCESSING_VRAM_STALL,
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    FindingSpec(
        kind=FindingKind.IDLE_FILL_OFFER_STUCK,
        title="The worker requested jobs for fewer models for a long time",
        action="Send the log with `horde-log bundle` to the worker maintainers.",
        detail=(
            "When the next job waits for a free process, the worker requests jobs for fewer models "
            "so an idle process can take a quick job. This is the idle-fill breaker. It should stop within seconds. "
            "Here it stayed on for minutes, so the worker turned away work that could have run."
        ),
        reference_page="docs/explanation/performance_and_backpressure.md",
    ),
    FindingSpec(
        kind=FindingKind.SERVICE_LANE_RESTART_CHURN,
        title="A helper process was stopped and restarted again and again",
        action=(
            "See whether each restart came right after a post-processing job. If so, this is the cost of "
            "post-processing on a full card. Setting `starved_head_utilities_pause` to false keeps the "
            "image-utilities process running instead."
        ),
        detail=(
            "To free memory, the worker can stop a helper process and restart it once the card has room "
            "(the reclaim ladder). A post-processing job that does not fit beside the image-utilities process "
            "stops that process for the job. The job runs in a few seconds and the process restarts right after, "
            "within 5 seconds of the stop. The room was used, but each such job costs a cold restart of 6 to 27 "
            "seconds. With `starved_head_utilities_pause` false, the post-processing job waits for room or moves "
            "the safety check to the CPU instead."
        ),
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    FindingSpec(
        kind=FindingKind.LANE_DOUBLE_DISPATCH_SIGNATURE,
        title="Jobs were lost while a process still held them",
        action="Send the log with `horde-log bundle` to the worker maintainers.",
        detail=(
            "Each job belongs to one process. A job was released as lost while its process still worked on it. "
            "Or a result came for a job that was no longer tracked. "
            "Each means two parts of the worker disagreed about who owned a job."
        ),
        see_also=FindingKind.ORPHAN_WEDGE,
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    FindingSpec(
        kind=FindingKind.ORPHAN_WEDGE,
        title="Jobs were dropped because their process disappeared",
        action="Look at the process crash, hang or memory findings above this one and fix those first.",
        detail=(
            "A job in progress belongs to one image process. When that process is gone and nothing has "
            "picked the job up, the worker drops it so the queue can move. A run of these means something "
            "keeps taking processes out, most often a card that hangs on every job or runs out of memory."
        ),
    ),
    FindingSpec(
        kind=FindingKind.INFERENCE_SLOT_RETIRED,
        title="A card ran fewer image processes than planned",
        detail=(
            "The worker starts an image process only when its card has enough free memory. It gives up on a "
            "start that makes no progress for several minutes. It also gives up at once when the card can never "
            "free enough beside the other programs using it. The worker then takes that process out of the "
            "card's plan and serves with the rest (a retired inference slot). It plans the process again once "
            "the card has held enough room for a few minutes. A card that can never free enough does not get it "
            "back while that lasts."
        ),
        reference_page="docs/explanation/process_lifecycle.md",
    ),
    FindingSpec(
        kind=FindingKind.SAFETY_START_ESCALATED_TO_CPU,
        title="The safety check moved to the CPU because its card had no room",
        detail=(
            "Every finished image waits for the safety check before it is sent back. When the safety check's "
            "card cannot give it room, the worker starts it on the CPU rather than hold all finished work. It "
            "runs on the CPU from then on, until its card has held room for a while and the worker moves it "
            "back. The evidence says whether that happened. A check on the CPU takes longer, so each job does too."
        ),
        see_also=FindingKind.SAFETY_STAGE_STALL,
        reference_page="docs/explanation/process_lifecycle.md",
    ),
    FindingSpec(
        kind=FindingKind.INFERENCE_LANE_REPLACED,
        title="The worker replaced an image process that kept failing jobs",
        detail=(
            "An image process is replaced at once when a job fails with a CUDA runtime error, because the GPU "
            "state cannot be trusted after the error. It is also replaced after a few failed jobs in a row across "
            "more than one model. Each replacement counts toward the limit that takes a process out of service "
            "when it is replaced too often. A CUDA error within a minute of Windows running out of memory to "
            "commit was most likely caused by that shortage. The evidence says, for each CUDA error, whether "
            "that happened."
        ),
        see_also=FindingKind.INFERENCE_SLOT_QUARANTINED,
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    FindingSpec(
        kind=FindingKind.INFERENCE_SLOT_QUARANTINED,
        title="An image process was taken out of service",
        action=(
            "The worker runs with one fewer image process until it rebuilds its processes or restarts. "
            "Fix the cause given in the replacement reasons below."
        ),
        detail=(
            "When one image process is replaced too often in a few minutes, or fails to start several times "
            "in a row, the worker stops starting it (a quarantined inference slot). The card then serves "
            "with the rest. Replacements for CUDA errors and for failed jobs count toward that limit. The "
            "evidence lists the replacements that led up to it."
        ),
        see_also=FindingKind.INFERENCE_LANE_REPLACED,
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    FindingSpec(
        kind=FindingKind.LANE_FAULT_RULE_MISFIRE,
        title="A process replacement may not have helped",
        action=(
            "Send the log with `horde-log bundle` to the worker maintainers. They use it to judge whether the "
            "rules for replacing a failing process need to change."
        ),
        detail=(
            "The worker replaces an image process that fails several jobs in a row on different models. An "
            "out-of-memory fault on a card with too much work counts toward that, so a healthy process can be "
            "replaced because the card was too full. The sign is the same process failing again soon after. A CUDA "
            "error caused by Windows running out of memory to commit also counts. A healthy process can then be "
            "taken out of service because the computer was short of memory."
        ),
        see_also=FindingKind.INFERENCE_LANE_REPLACED,
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    # --- Memory and residency ---
    FindingSpec(
        kind=FindingKind.OOM,
        title="Jobs failed with out-of-memory errors",
        action="Out-of-memory faults come from too much work on the card or from a broken process.",
        detail=(
            "The allocator's message gives the model that faulted and the other processes holding "
            "memory on the card at that moment. Many processes with near-zero free memory means too many "
            "models were admitted onto one card. One process with plenty free elsewhere means that model "
            "alone is too large for the card. When nearly every fault comes from one process while another "
            "keeps finishing jobs, that process is broken and the card still has room. "
            "The evidence also counts faults whose job loaded its model while other models stayed on the card. "
            '"torch.AcceleratorError: CUDA error: out of memory" comes from a failed CUDA call and can leave the '
            "process unusable."
        ),
    ),
    FindingSpec(
        kind=FindingKind.SWALLOWED_OOM,
        title="Jobs failed with no images and no reason given",
        action=(
            "Check free VRAM around these failures. If the card was full, treat them as out-of-memory faults "
            "and lower `max_threads` or `queue_size`."
        ),
        detail=(
            'ComfyUI can report an out-of-memory error as a plain "no images were produced" failure. The '
            "worker's memory-failure protection is triggered by the real error, so it may never engage even "
            "though memory was the cause."
        ),
    ),
    FindingSpec(
        kind=FindingKind.FILE_DESCRIPTOR_EXHAUSTION,
        title="A process ran out of file handles",
        action=(
            'Raise the open-file limit as a stopgap, with "ulimit -n" or "LimitNOFILE" in the service '
            "unit. Lowering memory settings will not help."
        ),
        detail=(
            "The leak is in the worker and these logs cannot say where, so it is worth reporting. "
            "Once a process passes its open-file limit every file open is refused, so it fails every job "
            "while still sending heartbeats, and the silence check cannot see it. The model in the headline is "
            "whatever was running when the limit was hit. It did not cause the fault. The fault text is the "
            'same plain "produced no results" an out-of-memory fault uses, which is why this is easy to misread. '
            "The worker does not log how many files a process has open, so the growth cannot be traced from the "
            "log. Windows has a far higher handle limit, so this is a Linux concern."
        ),
    ),
    FindingSpec(
        kind=FindingKind.PAGEFILE_EXHAUSTION,
        title="Windows ran out of paging file space",
        action=(
            "Let Windows manage the paging file size, or set a larger fixed size, then restart the worker. "
            "As a stopgap, run fewer processes by lowering `max_threads` or `queue_size`."
        ),
        detail=(
            "Windows reserves room in RAM or the paging file for every block of memory a process may use. "
            "That total is the commit limit. Loading a model or a GPU library fails with error 1455 once it "
            "is reached. Every worker process holds a separate copy of its libraries and models, so the total "
            "grows with the "
            "number of processes. A process that fails this way is started again and usually fails again, so "
            "jobs stop until memory is freed."
        ),
        see_also=FindingKind.CRASH_ON_START_LOOP,
    ),
    FindingSpec(
        kind=FindingKind.ACCELERATOR_DRIVER_FAULT,
        title="The GPU driver refused work",
        action=(
            "Restart the computer, or reload the GPU driver, then start the worker again. "
            "Restarting the worker alone will not fix it."
        ),
        detail=(
            "The graphics driver has two parts, a kernel module and the libraries programs load. After a driver "
            "update with no restart they no longer match. The card can still be listed and its memory read, "
            "yet every model moved onto it fails. Each job taken in that state fails and counts against the "
            "worker. A current worker tests the card when an image process starts and stops taking jobs when "
            "the test fails."
        ),
        see_also=FindingKind.DEVICE_READING_MISSING,
    ),
    FindingSpec(
        kind=FindingKind.DEVICE_READING_MISSING,
        title="Model loads waited on a memory reading that never came",
        action=(
            "Update the worker. A current worker reads the card's memory from its image processes when the "
            "NVIDIA library gives no reading."
        ),
        detail=(
            "The worker checks free GPU memory before it loads a model. Older workers took that reading from "
            "the NVIDIA management library only (NVML). A card of another make has no such library, and a "
            "broken NVIDIA driver stops it answering. Every load then waited for a reading, no job started, "
            "and the worker dropped what it held."
        ),
        see_also=FindingKind.ACCELERATOR_DRIVER_FAULT,
    ),
    FindingSpec(
        kind=FindingKind.SCHEDULER_STARVATION_WEDGE,
        title="The VRAM budget held the next job back on an idle card",
        action=(
            "Relax the VRAM budget, or turn off `unload_models_from_vram_often` and `high_performance_mode` to "
            "reduce swapping. Either lets the next job in before the wait triggers a rebuild."
        ),
        detail=(
            "The budget refused to load the next job's model even though the card had plenty free. That "
            "usually happens when processes are cycling so fast that the budget never sees a settled baseline "
            "to size each process from, so it over-charges every load. When the wait runs long enough the "
            "worker rebuilds its processes and drops the queued jobs, which the horde counts as dropped."
        ),
    ),
    FindingSpec(
        kind=FindingKind.UNPRICED_SAMPLING_WINDOWS,
        title="Image generation started without a recorded memory grant",
        detail=(
            "An image process waits for a memory grant before it starts generating (the clearance lease). "
            "The worker logs a line when a process starts generating with no grant on record. "
            "For each such job, this finding measures the time from the job being handed to the process to that "
            "log line. "
            "A wait under 3 seconds means the process never waited for a grant. "
            "A wait of 30 seconds or more means the process waited out its 60 second limit for a grant that never "
            "came. That points at how the job's memory was priced or freed. "
            "For waits in between, check the surrounding log for the cause."
        ),
        see_also=FindingKind.SCHEDULER_STARVATION_WEDGE,
        reference_page="docs/explanation/admission_pipeline.md",
    ),
    FindingSpec(
        kind=FindingKind.STAGE_OUTLIVED_SAMPLE_GRANT,
        title="A job loaded its model early and got no grant to start in time",
        action=(
            "Set `gpu_sampling_lease_two_phase` to false. "
            "Then run `horde-log bundle` and report the log around the first occurrence."
        ),
        detail=(
            "With two-phase clearance a waiting job loads its model while another job generates. "
            "It then waits for a second memory grant before it starts generating. "
            "Here that second grant did not come within the 60 second limit, or the process started without it. "
            "The job then generated with memory nothing had priced, which can run the card out of memory. "
            "Turning the setting off returns the worker to one grant per job."
        ),
        see_also=FindingKind.UNPRICED_SAMPLING_WINDOWS,
        reference_page="docs/explanation/performance_and_backpressure.md",
    ),
    FindingSpec(
        kind=FindingKind.STAGE_REFUSALS,
        title="Jobs were refused an early model load",
        detail=(
            "With two-phase clearance the worker lets the next job load its model while another job generates. "
            "It does so only when the measured free memory holds the model beside the running job. "
            "A refused early load is not an error. "
            "That job loads at its normal turn, as it would with the setting off. "
            "On a card over 20 GB most jobs should load early, so frequent refusals there are worth a report."
        ),
        reference_page="docs/explanation/performance_and_backpressure.md",
    ),
    FindingSpec(
        kind=FindingKind.UNSATISFIABLE_HEAD_STARVATION,
        title="One model kept being held back on an idle card",
        # No fixed advice here. A model refused by the VRAM budget and one held behind another model's run of
        # jobs call for different fixes, so the detector supplies the advice with each finding.
        detail=(
            "The same model kept reaching the front of the queue and being refused a load while the card sat "
            "idle with memory to spare. Either the budget charges each process more than it costs, or the "
            "model cannot fit beside what the card holds. Over-charging happens when processes "
            "cycle so fast that no settled baseline exists to size them from. A bounded wait is meant to give "
            "up on such a job so the queue moves. When nothing ever cleared it, the queue was stuck behind it. "
            "A model can also wait behind a run of another model's jobs that keeps the card. That run ends once "
            "the waiting job passes a time limit, and the finding then names the run."
        ),
        see_also=FindingKind.SCHEDULER_STARVATION_WEDGE,
    ),
    FindingSpec(
        kind=FindingKind.RESIDENCY_RECONCILIATION_HOLDS,
        title="The worker paused to make room before running the next job",
        detail=(
            "The next job's model is loaded, but its working set will not fit beside an idle neighbour's "
            "model. The worker unloads that neighbour first and waits for the room to appear. Each pause is a "
            "swap paid for holding more models than the card fits at peak. A few are normal. Many are a "
            "throughput cost, and a pause that never clears means the room never came and something else "
            "had to break the stall. A pause with nothing left to free ends only when the card frees room by "
            "itself or the job moves to another card."
        ),
        see_also=FindingKind.HEAD_DISPATCH_STALL,
    ),
    FindingSpec(
        kind=FindingKind.WHOLE_CARD_CONVERGENCE_WEDGE,
        title="A model that needs the whole card could not get it",
        action=(
            "Capture the log around the stall and report it. As a stopgap, lower `queue_size`, or do not "
            "serve a whole-card model beside a deep queue of others."
        ),
        detail=(
            "A whole-card model, such as Flux, is loaded into a spare process while the worker clears the "
            "rest of the card for it. Here something never left: an idle process still holding a model that "
            "is queued behind it, or a service process blocking clearance. The card never emptied, the "
            "job was refused every cycle, and in the end the worker rebuilt its processes. The clearing is "
            "meant to stop exactly that neighbour, so here it did not engage."
        ),
        see_also=FindingKind.HEAD_DISPATCH_STALL,
    ),
    FindingSpec(
        kind=FindingKind.WHOLE_CARD_NONHEAD_RESIDENCY_STARVATION,
        title="The card was reserved for a job that was not next in line",
        action=(
            "Capture the log around the stall and report it. Reserving the card for a job that is not next is a "
            "worker fault."
        ),
        detail=(
            "Reserving the whole card tears down the neighbouring processes. Granting that to a job further "
            "back in the queue removes the processes serving the jobs ahead of it. The next job then has "
            "nowhere to run while the card is held for a turn that has not come. The queue stops, and if "
            "nothing breaks the stall the worker rebuilds its processes and drops the backlog."
        ),
        see_also=FindingKind.SCHEDULER_STARVATION_WEDGE,
    ),
    FindingSpec(
        kind=FindingKind.WHOLE_CARD_RESIDENCY_CHURN,
        title="The whole card was reserved and released over and over",
        detail=(
            "Reserving the whole card reduces the running processes and moves the safety check off the GPU. "
            "Releasing it reverses both. A few times a session is expected. Many times means the card is "
            "reserved and released over and over, and each cycle costs a model reload and a safety restart. "
            "On a large card that usually means a model that does not need the whole card is being given it, "
            "since each extra process was charged too much memory. When processes were also rebuilt or jobs "
            "dropped, the reservations are part of what stalled the queue."
        ),
        see_also=FindingKind.SCHEDULER_STARVATION_WEDGE,
    ),
    FindingSpec(
        kind=FindingKind.WHOLE_CARD_POP_CLAIM_EPISODES,
        title="The worker asked the horde for one model only while it held the card",
        action=(
            "Nothing to do if that is the heavy work this worker is for. If the claims are long and frequent "
            "for a model you did not mean to specialise in, trim the model list or lower "
            "`whole_card_residency_max_hold_seconds`."
        ),
        detail=(
            "While a whole-card model holds the card, the worker offers only that model to the horde so the "
            "loaded weights keep earning. The claim ends when the horde runs out of that model's jobs or when "
            "the hold cap is reached."
        ),
        see_also=FindingKind.WHOLE_CARD_POP_CLAIM_MONOPOLY,
    ),
    FindingSpec(
        kind=FindingKind.WHOLE_CARD_POP_CLAIM_MONOPOLY,
        title="Other jobs waited while the worker kept asking for one model",
        action=(
            "Decide whether this worker should specialise. If yes, remove the waiting models from its list. "
            "If it should serve a mix, lower `whole_card_residency_max_hold_seconds`, or drop the model that "
            "needs the whole card."
        ),
        detail=(
            "While a whole-card model holds the card, the worker requests jobs for that model only. That "
            "normally ends when the horde has no more jobs for the model. Here it ran until "
            "`whole_card_residency_max_hold_seconds` ended it, more than once. Jobs already "
            "accepted by the worker for other models stayed queued the whole time, because the card remained "
            "reserved for one model."
        ),
        see_also=FindingKind.WHOLE_CARD_POP_CLAIM_EPISODES,
    ),
    FindingSpec(
        kind=FindingKind.MODEL_CHURN,
        title="Models were loaded and unloaded far more often than jobs ran",
        action=(
            "Turn off `unload_models_from_vram_often` and serve fewer models, or use the model pool. "
            "Check system RAM pressure before changing `queue_size`."
        ),
        detail=(
            "A process that keeps its model runs the next job for it at no cost. Every swap costs a load from "
            "disk and the unload that made room for it, and a load cleared before it ran is that cost paid "
            "for nothing. On a multi-card host, work that will not spread across the cards forces the same few "
            "processes to serve every model in the queue, which shows up here as churn."
        ),
        see_also=FindingKind.MULTI_CARD_DISPATCH_SERIALIZATION,
    ),
    # --- Dispatch and throughput ---
    FindingSpec(
        kind=FindingKind.MULTI_CARD_DISPATCH_SERIALIZATION,
        title="Work is not spreading across the cards",
        action=(
            "Run `horde-log jobs` for the per-job split and the busy-cards histogram, then report it with the "
            "log. Lowering `max_power` or `queue_size` shrinks the queue without spreading it."
        ),
        detail=(
            "Jobs were waiting with their model already loaded on an idle process, while that process's card "
            "ran nothing. The time is lost waiting in the queue, and the cards are no slower. The scheduler "
            "decides how work spreads across cards, and per-card settings do not change that. The usual "
            "causes are an ordering that will not start a job behind the next one on a free card, a "
            "whole-card reservation, or a per-card lease."
        ),
        see_also=FindingKind.MODEL_CHURN,
    ),
    FindingSpec(
        kind=FindingKind.CARD_IDLE_BEHIND_OTHER_CARD_WORK,
        title="A card sat idle while jobs waited for another card",
        action=(
            "Update the worker if a newer version is available. If this still happens, run `horde-log duty` "
            "and report it with the log."
        ),
        detail=(
            "The worker limits how many jobs it holds at once. Jobs that only one card can run count toward "
            "that limit, so they can stop the worker from requesting jobs for another card. Older versions "
            "counted the jobs of every card together, in the queue limit and in the megapixelstep pause. "
            "The worker now counts them per card when the cards have different settings. "
            "The horde may also not have any jobs for the idle card's models. That is not a fault."
        ),
        see_also=FindingKind.MULTI_CARD_DISPATCH_SERIALIZATION,
    ),
    FindingSpec(
        kind=FindingKind.HEAD_DISPATCH_STALL,
        title="The next job kept being held back",
        detail=(
            "The scheduler reports the rule that held the next job each time: a concurrency cap, an overlap "
            "wait, or a load postponed by the VRAM budget. Repeated holds reduce throughput even when the worker "
            "is not stuck. A hold without a reported rule is different. The model was loaded on an idle process and "
            "nothing was in the way, so the scheduler is at fault."
        ),
    ),
    FindingSpec(
        kind=FindingKind.SLOW_GENERATION_DROP_SPIRAL,
        title="Jobs took too long and were dropped",
        detail=(
            "The horde gives each job a deadline. A job that misses it is dropped and counted against the "
            "worker, and enough drops put the worker into maintenance. Where the time went matters. Waiting "
            "to start is a scheduling problem, and generation itself is a settings problem. Waiting after "
            "generation means a stage behind inference, usually the safety check, cannot keep up. The worker "
            "stops taking new jobs while the safety backlog cannot clear within the deadline, which keeps the "
            "backlog from growing."
        ),
        see_also=FindingKind.FORCED_MAINTENANCE,
    ),
    FindingSpec(
        kind=FindingKind.POST_PROCESSING_DEFERRAL_STARVATION,
        title="Post-processing waited for room that never came",
        action=(
            "Report it with the log around the wait. As a stopgap, serve fewer models on that card or turn off "
            "post-processing on this worker."
        ),
        detail=(
            "Post-processing runs in a separate process, and the worker checks for room on the card before it "
            "starts each job there. A job with no room waits and is checked again, and the worker logs the wait. "
            "A current worker fails such a job after 90 seconds so the horde reissues it, and meanwhile starts "
            "later jobs that fit. Here one job was logged waiting far more often than that allows, so it was "
            "held much longer than post-processing takes."
        ),
        see_also=FindingKind.POST_PROCESSING_VRAM_STALL,
        reference_page="docs/explanation/process_lanes_and_chaining.md",
    ),
    FindingSpec(
        kind=FindingKind.SAFETY_STAGE_STALL,
        title="The safety check fell behind or lost results",
        detail=(
            "Every finished image goes through one safety process before it is sent back. When that process "
            "loses a result or stops answering, finished work piles up behind it. When the pile is deep enough "
            "the jobs pass their deadline and are dropped."
        ),
    ),
    FindingSpec(
        kind=FindingKind.SAFETY_STAGE_CAPACITY,
        title="One safety process cannot keep up with the cards",
        action=(
            "Turn on `safety_on_gpu` so a check takes a fraction of the time. Lowering `max_power` or "
            "`queue_size` will not help, because every image still goes through the same single checker."
        ),
        detail=(
            "Safety is one process for the whole worker, so its rate is fixed while the cards' finish rate "
            "grows with every card added. Results queue in front of it, and the wait between an image "
            "finishing and its safety result grows with the gap."
        ),
        see_also=FindingKind.SAFETY_STAGE_STALL,
        reference_page="docs/explanation/process_lanes_and_chaining.md",
    ),
    FindingSpec(
        kind=FindingKind.SAFETY_CHECK_CPU_FALLBACK,
        title="Safety checks reran on the CPU because the card was full",
        detail=(
            "A safety check needs about 2 GB more card memory while it runs than the safety process holds "
            "between checks. The worker sets that room aside before it sends a check. When the room is gone "
            "anyway, the check finds the card full. The worker reruns that one check on the CPU and keeps the "
            "safety process running. A rerun takes seconds where a check on the GPU takes a fraction of one, "
            "and the finished image waits for it. A few reruns are expected. Many mean the worker gave out "
            "more of the card than it had around the check, which lowers throughput."
        ),
        see_also=FindingKind.SAFETY_STAGE_STALL,
        reference_page="docs/explanation/resilience_and_recovery.md",
    ),
    FindingSpec(
        kind=FindingKind.POP_LIVENESS_FULL_QUEUE,
        title="The queue was full and nothing was moving",
        detail=(
            "The worker keeps a short queue of accepted jobs and requests more from the horde only when it has "
            "room. A full queue is normal while jobs are starting and finishing. Here the queue was full, and "
            "jobs did not start or finish. The worker was stalled. The log includes the next job's wait reason "
            "when that reason is available."
        ),
        see_also=FindingKind.WHOLE_CARD_RESIDENCY_CHURN,
    ),
    FindingSpec(
        kind=FindingKind.PARENT_LOOP_STALL,
        title="The main process stopped reading worker messages",
        action=(
            "Run `horde-log timeline` over the gap to see what the main process was doing just before it went "
            "quiet, then report it."
        ),
        detail=(
            "The main process reads messages from every worker process on one loop. A slow call on that "
            "loop blocks everything behind it, so nothing is started, finished or sent back until it returns. "
            "The usual causes are a model reference read, a disk scan or a network call without a timeout. "
            "The gaps below are bounded by the timestamps around them."
        ),
        see_also=FindingKind.MULTI_CARD_DISPATCH_SERIALIZATION,
    ),
    FindingSpec(
        kind=FindingKind.LANE_PLACEMENT,
        title="Helper processes moved to a different card",
        action=(
            "Compare that card's duty and free VRAM with the rest before reading its low duty as a GPU "
            "problem. If the move was not intended, set `safety_on_gpu` and the post-processing card so a "
            "restart puts them back."
        ),
        detail=(
            "The safety, post-processing and utilities processes are placed on a card when they start. A "
            "restart can land one on a different card, or stack several on one, and that card's spare "
            "memory and duty change with them."
        ),
        see_also=FindingKind.MULTI_CARD_DISPATCH_SERIALIZATION,
    ),
    FindingSpec(
        kind=FindingKind.UTILITIES_LANE_BRINGUP_TIMEOUT,
        title="Image utilities did not come up",
        action=(
            'Read the image utilities log, "bridge_utilities_<slot>.log", for what stopped it, or turn off '
            "`enable_image_utilities` to stop offering control map and background removal jobs."
        ),
        detail=(
            "Image utilities runs as a separate program and the worker waits for it to respond to a health "
            "check. It loads its whole image stack before it can respond. That is slow the first time after "
            "a reboot and quick once those files are cached. When the wait runs out the worker stops it and "
            "starts a new one, losing the loading already done. A program that exits moments after it starts "
            "never got that far: its own environment could not run it. Control map and background removal "
            "jobs cannot run until it responds."
        ),
    ),
    FindingSpec(
        kind=FindingKind.SUPERVISOR_CHANNEL_LOST,
        title="The worker lost its link to its supervisor",
        action=(
            "The supervisor is the dashboard or the attach runner that started the worker. It may now restart "
            "this worker as frozen even though it is healthy. Report it with `horde-log bundle` if it repeats."
        ),
        detail=(
            "A supervisor watches the worker through a local channel and restarts it if it stops reporting. "
            "Once that channel closes, the worker keeps serving jobs but sends no more reports. A supervisor "
            "still waiting for reports then sees a frozen worker. The evidence says whether system memory had "
            "run out just before."
        ),
    ),
    # --- Pops, faults, and the horde ---
    FindingSpec(
        kind=FindingKind.FORCED_MAINTENANCE,
        title="The horde put the worker into maintenance",
        detail=(
            "The horde refuses a worker's requests for work while the worker is in maintenance. The owner "
            "can set maintenance, and the horde sets it after a worker drops too many jobs. When the horde "
            "set it, clearing it without fixing the cause triggers it again."
        ),
    ),
    FindingSpec(
        kind=FindingKind.CONSECUTIVE_FAILURE_PAUSE,
        title="The worker paused after several failed jobs in a row",
        action=(
            "Find what is failing the jobs in the other findings. The pause clears on its own but comes back "
            "until the failures stop."
        ),
        detail=(
            "After three failed jobs in a row the worker stops asking for work for a short while, so a "
            "broken worker does not keep taking jobs it will drop. The pause is a symptom of whatever "
            "failed the jobs."
        ),
    ),
    FindingSpec(
        kind=FindingKind.TEXT_BACKEND_WEDGED,
        title="The text backend refused every job as busy while generating nothing",
        action=(
            'Look in the backend output for "find_slot" or "failed to find a memory slot". It is in '
            '"logs/text_backend.log" when the worker starts the backend. Parallel requests share one context, '
            "so size a backend you start yourself for `text_threads` times `max_context_length`."
        ),
        detail=(
            "With `text_threads` above one, koboldcpp runs that many generations at once from one shared "
            "context pool. The worker offers the full `max_context_length` on every job it takes, so several "
            "long jobs at once can exhaust the pool. The backend then refuses every request as busy and "
            "generates nothing. A current worker stops taking text jobs while this lasts, restarts a backend it "
            "launched, and launches it with context for every parallel request, which costs VRAM. Setting "
            "`text_threads` to 1 for a while confirms this cause. It is not the fix."
        ),
        see_also=FindingKind.FORCED_MAINTENANCE,
        reference_page="docs/explanation/text_generation.md",
    ),
    FindingSpec(
        kind=FindingKind.POP_API_ERROR_DOMINANCE,
        title="The horde kept refusing this worker's requests for work",
        detail=(
            "A worker that is refused work looks idle from every internal signal. The queue is empty and "
            "nothing misbehaves. The horde says why in the refusal itself, and that message is the only "
            "place the reason exists. The same message repeated is a standing condition."
        ),
        see_also=FindingKind.POP_GOVERNOR_DOMINANCE,
    ),
    FindingSpec(
        kind=FindingKind.POP_GOVERNOR_DOMINANCE,
        title="The worker held itself back for much of the session",
        action=(
            "Nothing to do if throughput was as expected. Otherwise this says where the time went, and the "
            "details say which setting each wait follows."
        ),
        detail=(
            "The worker holds back from asking for or starting jobs under several rules. The log calls each "
            "one a pop governor and records when it starts and ends. These waits are expected. They are not faults. "
            "The whole-card and large-model waits "
            "follow the model mix and `whole_card_residency_cooldown_seconds`, "
            "`large_model_switch_min_seconds` and `large_model_reentry_cooldown_seconds`. The safety wait "
            "means the safety check is slower than the cards. The unservable hold means an unsupported model "
            "stayed in this card's list."
        ),
    ),
    FindingSpec(
        kind=FindingKind.FAULTED_JOB_CENSUS,
        title="Jobs failed this session",
        action=(
            "Take the largest cause first. Each cause maps to one of the other findings, and a steady failure "
            "rate leads to forced maintenance."
        ),
        detail=(
            "The horde reissues each failed job and counts it against this worker. Jobs dropped when the worker "
            "gave up on its queue mean the scheduler stalled and the backlog was dropped to recover. Jobs the "
            "safety check could not complete had images that were made and could not be checked. A fault in the "
            "image process points at the process that ran the job. Jobs whose post-processing found no room on "
            "the card had their images made, then waited until the worker failed them."
        ),
        see_also=FindingKind.SCHEDULER_STARVATION_WEDGE,
    ),
    FindingSpec(
        kind=FindingKind.MODEL_REFERENCE_SAMPLE_FAULT,
        title="A job failed because the model list could not be read",
        action=(
            "The job is retried on its own and can still finish. If it repeats, report it as a worker bug, "
            "because the model list was being refreshed while the job ran. Check that nothing else is "
            "writing the model reference cache folder."
        ),
        detail=(
            "The model reference is loaded once and refreshed in the background when its files change on "
            "disk. A refresh that lands mid-job can cause a read of a file being "
            "rewritten by the cache. The job then fails on a read error unrelated to the model, card or prompt."
        ),
        see_also=FindingKind.FAULTED_JOB_CENSUS,
    ),
    FindingSpec(
        kind=FindingKind.ALCHEMY_ALREADY_SUBMITTED,
        title="Alchemy forms already submitted on the horde",
        action="No action needed.",
        detail=(
            "The horde already held a result for each of these forms. Either the response to an earlier submit "
            "was lost, or the horde settled the form before this submit. The response does not show which, so "
            "the worker counts each form as delivered and records no reward for it."
        ),
    ),
    # --- Session context ---
    FindingSpec(
        kind=FindingKind.MODEL_ECONOMICS,
        title="What each model earned per second",
        action=(
            "No action needed. Read it beside the findings on asking the horde for one model and on the card "
            "sitting idle."
        ),
        detail=(
            "A sampling second is a second the card spent generating a job's images. "
            "A wall second runs from when the horde handed the job over until the worker sent it back. "
            "Jobs overlap, so wall seconds add up to more than the session's length. "
            "Each row gives a model's jobs, its kudos and their share, kudos per sampling second and per wall "
            "second, and its share of all wall seconds. "
            "The rows are the eight models that earned most, plus any model with 20 or more jobs earning under "
            "half the session's rate per wall second. "
            "The horde sets each model's kudos price, so a model that pays little per second is not the "
            "worker's fault. "
            "The share of wall seconds a model takes is set by the worker's scheduling."
        ),
        see_also=FindingKind.WHOLE_CARD_POP_CLAIM_EPISODES,
    ),
    FindingSpec(
        kind=FindingKind.SESSION_SUMMARY,
        title="Session summary",
        action="Nothing to do here. The other findings are read against this session.",
        detail=(
            "Always present. It says how the session ended and how long it ran. The worker version, model "
            "count and process recovery counts are in the evidence, so the other findings are read against "
            "the right span of log."
        ),
    ),
    # --- Live dashboard (read from the running worker, not the log) ---
    FindingSpec(
        kind=FindingKind.FAULT_RATE,
        title="Many jobs are failing",
        action=(
            "Check the Logs tab for the cause. Drop the models that fail most, or lower `max_power` or `max_batch`."
        ),
        detail=(
            "The failed share is measured over this session's finished jobs. The horde reissues each failed "
            "job and counts it against the worker, and a steady rate leads to forced maintenance."
        ),
        see_also=FindingKind.FAULTED_JOB_CENSUS,
    ),
    FindingSpec(
        kind=FindingKind.VRAM_PRESSURE,
        title="A process is close to filling the card",
        action=(
            "Lower `max_batch` or `max_power`, or turn off `safety_on_gpu`, so the card keeps room and "
            "out-of-memory faults stay away."
        ),
        detail=(
            "The reading is the process's peak use against the card's total. Near the top, one larger job or "
            "a second model tips the card into an out-of-memory fault."
        ),
        see_also=FindingKind.OOM,
    ),
    FindingSpec(
        kind=FindingKind.LOW_DUTY_CYCLE,
        title="The GPU is idle between jobs",
        detail=(
            "Duty cycle is the percentage of time spent sampling on the card. With work waiting, a low share means "
            "jobs wait on model loads or on the stages before and after sampling rather than on the card."
        ),
        reference_page="docs/explanation/duty-cycle.md",
    ),
    FindingSpec(
        kind=FindingKind.LOW_DEMAND_IDLE,
        title="The worker has little work to do",
        action="Offer more models or raise `max_power` to be offered more jobs.",
        detail=(
            "Time with no jobs available is counted across the session. The horde offers jobs by what the "
            "worker can serve, so a wider model list or larger jobs bring more."
        ),
    ),
    FindingSpec(
        kind=FindingKind.EXTRA_SLOW_BATCHING,
        title="Batching on an extra-slow worker",
        action="Set `max_batch` to 1.",
        detail=(
            "`extra_slow_worker` lowers the advertised job limits. A `max_batch` above 1 still permits "
            "batches that run for a long time and risk the deadline."
        ),
    ),
    FindingSpec(
        kind=FindingKind.MODEL_POOL_OFF_SWAPS,
        title="Models keep swapping with the model pool off",
        action=(
            "Try the model pool or its demand-following preset. Leave it off if serving a wide variety of "
            "models is the point."
        ),
        detail=(
            "The session counter records loads that pushed another model out. The pool steers requests "
            "toward a small set of seated models, which cuts swaps while they stay loaded at the cost of "
            "variety."
        ),
        see_also=FindingKind.MODEL_CHURN,
    ),
    FindingSpec(
        kind=FindingKind.MODEL_POOL_STALE_DEMAND,
        title="The model pool's demand reading is stale",
        action=(
            "Check the worker's connection to the horde. Until a fresh reading arrives the pool keeps its "
            "current seats rather than re-ranking them."
        ),
        detail=(
            "The pool ranks models by horde demand, refreshed on a timer. An old reading means the ranker "
            "is working from out-of-date demand."
        ),
    ),
    FindingSpec(
        kind=FindingKind.MODEL_POOL_UNPRODUCTIVE_SEATS,
        title="Model pool seats are not getting work",
        action=(
            "Review the pinned models, or turn on the ranker in the `model_pool` settings so the seats go "
            "to models with demand."
        ),
        detail=(
            "A seat is charged when its requests come back empty or when it has matched nothing since "
            "seating, and enough charge demotes it. Persistent empties mean the horde has little demand "
            "for that model on this card."
        ),
    ),
    FindingSpec(
        kind=FindingKind.MODEL_POOL_RESIDENT_MATCHES,
        title="The model pool is matching jobs to loaded models",
        action="Nothing to do. The pool is working as intended.",
        detail=(
            "A match counted here was accepted while its model was already loaded, so no cold load was "
            "paid. Job completion is tracked separately."
        ),
    ),
    FindingSpec(
        kind=FindingKind.CLAIMED_MODEL_EARNS_BELOW_REST,
        title="A model that earns less had the card to itself",
        action=(
            "No action needed if you hold the card for this model on purpose. To stop, set "
            "`whole_card_claim_policy` back to its default, and remove the model from "
            "`whole_card_claim_always_models` and from the model pool's pinned seats. The worker then asks the "
            "horde for your other models while it holds the card."
        ),
        detail=(
            "The worker compares what a model earns per second of card time with the rest of the card's work. "
            "The model's 95% band lies wholly under the rest's band, so the gap is larger than the readings vary. "
            "The worker asked the horde only for this model while it held the card, and the card did not take "
            "better-paid work for other models then. A setting kept that hold. Either `whole_card_claim_policy` is "
            "always, or the model is in `whole_card_claim_always_models` or pinned to a model pool seat. A model "
            "the card fits only at a reduced size is also held. The Stats tab shows the figures for every model."
        ),
        reference_page="docs/how-to/use-the-dashboard.md",
    ),
    FindingSpec(
        kind=FindingKind.MODEL_EARNS_BELOW_REST,
        title="A model earns less than the rest of its card",
        action=(
            "No action needed if you serve this model on purpose. Otherwise remove it from your model list, or "
            "add it to `models_to_skip`, to stop serving it."
        ),
        detail=(
            "The worker compares what a model earns per second of card time with the rest of the card's work. "
            "The model's 95% band lies wholly under the rest's band, so the gap is larger than the readings vary. "
            "The worker did not ask the horde for this model alone. On a host with one card, the worker stops "
            "asking for it while it holds the card. It asks again once its jobs finish and "
            "`whole_card_low_earning_return_seconds` have passed. The horde sets what each job pays."
        ),
        reference_page="docs/how-to/use-the-dashboard.md",
    ),
    FindingSpec(
        kind=FindingKind.CARD_EARNING_RESTARTED,
        title="The earning figures started again",
        action="No action needed. This note clears once a model's earning is measured again.",
        detail=(
            "The worker keeps a day of figures on what each model earns per second of card time. "
            "A change to a capacity or workload setting drops them, because figures measured under one set of "
            "settings do not describe another. No model has a verdict until enough of its new jobs finish."
        ),
        reference_page="docs/how-to/use-the-dashboard.md",
    ),
    FindingSpec(
        kind=FindingKind.STARTUP_MEMORY_FIGURES_DISAGREE,
        title="The startup memory figures did not agree",
        action=(
            "Restart the worker while no other program is using the card. "
            "Or set `vram_per_process_overhead_mb` to the figure you know for this card. "
            "A value above 0 replaces the measured first-process figure on every card."
        ),
        detail=(
            "At startup the worker measures the memory a GPU process uses before it loads a model. "
            "It measures this for a first and a second process, and the two figures should agree. "
            "Another program using or freeing card memory during the measurement is the usual cause when they do not. "
            "The worker keeps the figure for the whole session. "
            "It subtracts the figure from the card's capacity when it checks what work fits. "
            "A figure that is too high holds back work that would fit. "
            "A figure that is too low lets work start that does not fit, and that work can fail or run slowly."
        ),
        reference_page="docs/how-to/use-the-dashboard.md",
    ),
)


@dataclass
class Finding:
    """A diagnosis for one session, including the headline, evidence and action.

    The kind defines the shared text in :data:`FINDING_SPECS`. The remaining fields describe
    measurements and events from the session. The headline is supplied when the finding is created
    and includes the measured numbers and names.
    """

    kind: FindingKind
    severity: Severity
    headline: str
    title_override: str | None = None
    """An alternative displayed title when severity changes the meaning of the finding."""
    action_addendum: str | None = None
    """The part of the fix that depends on what was measured, appended to the spec's invariant advice."""
    evidence: list[str] = field(default_factory=list)
    see_also: FindingKind | None = None
    """Cross-reference for this finding. Uses the spec's default when unset."""

    def __post_init__(self) -> None:
        """Use the kind's declared cross-reference when one is not supplied."""
        if self.see_also is None:
            self.see_also = self.spec.see_also

    @property
    def spec(self) -> FindingSpec:
        """The declared constants for this finding's kind."""
        return FINDING_SPECS[self.kind]

    @property
    def id(self) -> str:
        """The printed finding id: the handle the JSON output, the dashboard and the catalogue share."""
        return self.kind.value

    @property
    def title(self) -> str:
        """This emit's headline: its own wording where it has one, otherwise the catalogue name."""
        return self.title_override or self.spec.title

    @property
    def reference_page(self) -> str | None:
        """The docs page explaining this kind's subsystem, or None where the remediation stands alone."""
        return self.spec.reference_page

    @property
    def action(self) -> str:
        """The "Do this" line: the kind's invariant advice followed by whatever this emit added to it."""
        invariant = self.spec.action
        if not self.action_addendum:
            return invariant
        if not invariant:
            return self.action_addendum
        return f"{invariant} {self.action_addendum}"

    @property
    def detail(self) -> str:
        """The detail layer's prose for this kind, or an empty string where the plain layer says it all."""
        return self.spec.detail

    @property
    def badge(self) -> str:
        """The action word the reader sees for this finding's severity."""
        return SEVERITY_BADGE_WORDS[self.severity]
