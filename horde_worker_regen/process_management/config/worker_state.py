"""Mutable shared state container for cross-cutting worker flags.

All sub-components that need to read or write these flags receive a
reference to the same WorkerState instance, eliminating callback
lambdas and cross-component property writes.
"""

from __future__ import annotations

import dataclasses
import enum
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager

from horde_worker_regen.process_management.models.aux_download_backoff import AuxDownloadBackoff
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind


class PopGate(enum.StrEnum):
    """Every named condition that can end a job-pop cycle before it reaches the horde.

    The pop coroutine returns early at a dozen preconditions, and the name it stamps onto
    :attr:`WorkerState.last_pop_gate` is what the liveness sentinel, the recovery coordinator's pop-gate
    wedge, and the operator surfaces read. Enumerating the names here (rather than spelling them at each
    return) makes the set of holds a closed, inspectable surface: a new hold has to take a member, so it
    cannot reach production without a declared release path in the gate registry.
    """

    INTAKE_PAUSED = "intake_paused"
    """A worker-wide intake hold is in force (shutdown, operator or self pause, download-only, recovery park)."""
    RAM_PRESSURE = "ram_pressure"
    """The pre-floor host-RAM hold is set: system RAM is near its danger floor or a process is draining."""
    TORCH_UNUSABLE = "torch_unusable"
    """The installed torch build cannot serve image work on this host (no kernels for the GPU, or CPU-only)."""
    ACCELERATOR_FAULT = "accelerator_fault"
    """An inference child found the accelerator refuses work, which is a host driver fault."""
    CONSECUTIVE_FAILURE_PAUSE = "consecutive_failure_pause"
    """The consecutive-failure backoff is holding intake after a run of failed jobs."""
    QUEUE_FULL = "queue_full"
    """The local queue already holds its configured depth of accepted work."""
    SAFETY_BACKLOG = "safety_backlog"
    """The post-inference safety stage is backed up past its self-tuned cap."""
    SUBMIT_BACKLOG = "submit_backlog"
    """The submit stage is backed up, so accepted work would age past its ttl waiting to be delivered."""
    WARMUP_FIRST_JOB = "warmup_first_job"
    """No job has completed this session, so the queue is held at one job until the first one proves out."""
    NO_SAFETY_PROCESS = "no_safety_process"
    """No safety process is available to clear a generated result."""
    NO_INFERENCE_PROCESS = "no_inference_process"
    """No inference process is available to take work."""
    NO_MODELS_CONFIGURED = "no_models_configured"
    """The configuration names no image models to load, so no offer can be composed."""
    IMAGE_GENERATION_NOT_SERVED = "image_generation_not_served"
    """The dreamer role is off, so this worker serves no image jobs and the image popper stays quiet."""
    MEGAPIXELSTEP_WAIT = "megapixelstep_wait"
    """The megapixelstep governor is letting large in-flight work drain before more is accepted."""
    POP_FREQUENCY_GATE = "pop_frequency_gate"
    """The inter-pop cadence has not elapsed since the last request sent to the horde."""
    NO_ELIGIBLE_MODELS = "no_eligible_models"
    """Model selection produced no model this worker can currently serve."""
    LARGE_MODEL_LIMITS = "large_model_limits"
    """The large-model switch throttle and re-entry cooldown emptied the offer for this cycle."""
    WHOLE_CARD_POP_CLAIM = "whole_card_pop_claim"
    """A whole-card residency claims the offer and its model is not currently offerable, so nothing is left."""
    EMPTY_OFFER = "empty_offer"
    """The narrowing stages left no model to advertise; an empty offer is never sent, since the server matches
    it to unconstrained requests and can answer with a job carrying no model name."""


class PopPauseOwner(enum.StrEnum):
    """Which backstop armed the worker's self-throttle pop pause, so its cause and lapse can be attributed.

    Every arming backstop shares the single pop-pause deadline (:attr:`WorkerState.self_throttle_paused`
    with :attr:`WorkerState.self_throttle_paused_until`): the resource/OOM-fault self-maintenance backstop and
    the terminal-fault-rate breaker (both labelled ``FAULT_THROTTLE``, told apart by the pause reason they
    carry), the host-RAM-pressure governor, and the safety soft-pause. They do not each keep a private
    deadline. There is
    one effective deadline and whichever site sets the later one holds the pause, so the owner recorded here is
    the subsystem whose deadline is currently in force. No site shortens a deadline it does not own (each arming
    site writes only when its own deadline would be the later one), so the recorded owner tracks the standing
    deadline until it lapses.
    """

    FAULT_THROTTLE = "fault_throttle"
    """A fault backstop armed the pause: either the resource/OOM self-maintenance one or the terminal
    fault-rate breaker. Both answer the same hazard (the horde force-setting maintenance on a worker that
    drops too many jobs) with the same remedy, and the standing pause carries whichever tripped in its
    reason string."""
    RAM_PRESSURE = "ram_pressure"
    """The host-RAM-pressure governor armed the pause while system RAM was under its danger floor."""
    SAFETY = "safety"
    """The safety soft-pause armed the pause because a generated result could not be safety-checked."""


POP_NO_JOBS_EVIDENCE_WINDOW_SECONDS = 60.0
"""How recently a pop attempt must have concluded for its no-jobs verdict to still describe the present.

Comfortably longer than the pop loop's own cadence, so an ordinary worker's evidence never lapses between
attempts, and short enough that a popper which has stopped attempting stops excusing anything within one
recovery cycle."""


class RecoveryParkReason(enum.StrEnum):
    """Which exhausted escalation put the worker into a recovery park (see :attr:`WorkerState.recovery_parked`).

    Recorded so the operator-facing surfaces and the action ledger name the escalation that ran out of
    remedies, rather than reporting one generic cause for conditions with different remedies.
    """

    RUNAWAY_RECOVERIES = "runaway_recoveries"
    """Process recoveries breached the rolling-window ceiling: rebuilding is not stabilising the pool."""
    UNRECOVERABLE_POOL = "unrecoverable_pool"
    """The escalation spent its in-place remedies over a pool that still cannot serve accepted work."""


@dataclasses.dataclass
class WorkerState:
    """Cross-cutting mutable flags shared by all process-management sub-components."""

    shutting_down: bool = False
    shutting_down_time: float = 0.0
    shut_down: bool = False

    last_job_pop_time: float = 0.0
    """When the image popper last sent a pop request to the horde, or 0.0 before it has sent one.

    An attempt that ends at a pop gate does not move it. The deadlock detector clears its latches while it is
    recent, and an attempt held at a gate did not reach the horde and did not bring back a job."""
    last_pop_no_jobs_available: bool = False
    """Cadence and stickiness latch. API rejections also set this, so use pop_no_jobs_evidence_fresh for demand."""
    _empty_offer_times: dict[int, float] = dataclasses.field(default_factory=dict)
    _empty_coverage_since: float | None = None
    last_pop_maintenance_mode: bool = False

    last_pop_gate: str | None = None
    """Short stable name of the gate currently holding job pops, or None when the last cycle reached the API.

    The pop coroutine returns early at any of a dozen preconditions, most of them without a log line of their
    own, so a worker held at one of them looks exactly like a worker the horde has no work for. Naming the
    gate is what lets the liveness sentinel and the operator surfaces report which condition is in force."""

    last_pop_gate_since: float = 0.0
    """Wall-clock time :attr:`last_pop_gate` last changed to its current name.

    Stamped on the name change rather than every tick, so it measures how long this gate has held rather than
    when it was last observed."""

    last_pop_attempt_completed_at: float = 0.0
    """Wall-clock time the most recent pop attempt against the horde concluded, whether it returned work, no
    work, or an error.

    This is the worker's proof that its only intake path is still running end to end. Seeded when the pop
    loop starts, so a worker that never completes an attempt measures its silence from the loop's start
    rather than from the epoch."""

    server_maintenance_cleared_by_job_pop: bool = False
    """A real popped job proved the horde is sending work again, even if worker-details polling is stale."""

    server_maintenance_latched_at: float = 0.0
    """Wall-clock time ``last_pop_maintenance_mode`` engaged; 0 while the worker is not in horde maintenance.

    The pop rejection is logged once (edge-triggered) and the periodic status print is suppressed while the
    latch holds, so this timestamp is what lets the worker report the age of the episode instead of going
    silent for as long as the horde keeps rejecting its pops."""

    server_maintenance_forced_by_server: bool = False
    """The horde placed this worker in maintenance itself, rather than an operator asking for it.

    Read off the maintenance reason the horde returns on the rejected pop. The return code is the same
    whichever side set the flag, so the reason text is the only discriminator the API offers, and it is what
    the worker's bounded auto-clear keys off: a worker may rejoin from a server-forced pause once it is fit
    again, but must never undo a pause a human asked for."""

    server_maintenance_pop_rejections: int = 0
    """Pops the horde has rejected for maintenance since :attr:`server_maintenance_latched_at` engaged."""

    num_jobs_popped: int = 0
    """Image jobs popped this session, cumulative; a batch pop counts once, as one job."""

    server_maintenance_locally_intended_workloads: set[WorkloadKind] = dataclasses.field(default_factory=set)
    """The workloads whose horde worker a local surface (dashboard key, supervisor command, attach-supervisor
    guard) last set into maintenance; a local OFF for that worker removes it.

    Every deliberate set arrives as the same supervisor command, so recording the intent where that command
    is applied covers all of them. Kept per worker because each enabled role is its own worker on the horde
    and an operator may hold one while another keeps serving. While a worker is here the auto-clear leaves
    it alone: a human or a guard wanted it held back, and only the same surface releases that intent."""

    @property
    def server_maintenance_locally_intended(self) -> bool:
        """Whether the image worker's maintenance was set deliberately, the worker whose pops latch an episode."""
        return WorkloadKind.IMAGE_GENERATION in self.server_maintenance_locally_intended_workloads

    last_pop_skipped_reasons: dict[str, int] = dataclasses.field(default_factory=dict)
    """Why the last 'no job available' pop skipped work, per reason (models/nsfw/max_pixels/...).

    Surfaced to the TUI as a "why no work" breakdown so an operator can see a quiet worker is
    configured out of the available jobs (wrong models, too-low max_power, etc.) rather than idle. A pop the
    constrained lane sent at a reduced size records into ``last_reduced_pop_skipped_reasons`` instead.
    """
    last_reduced_pop_skipped_reasons: dict[str, int] = dataclasses.field(default_factory=dict)
    """Why the last reduced-size (constrained lane) 'no job available' pop skipped work, per reason."""
    last_reduced_pop_max_power: int | None = None
    """The ``max_power`` that reduced-size pop asked with, or None when no such pop is outstanding."""

    supervisor_paused: bool = False
    """Local pause requested by a supervising frontend (TUI). Stops new job/alchemy pops; in-flight work finishes."""

    downloads_only_hold: bool = False
    """The worker is in a download-only posture (pre-fetch models without committing the GPU): the
    download process runs but inference/safety are held and no jobs are popped. Lifted by GO_LIVE. Kept
    separate from ``supervisor_paused`` so leaving the hold never clobbers an operator's manual pause."""

    recovery_parked: bool = False
    """Save-our-ship escalation is held quiescent: the worker stays up but stops popping and stops rebuilding.

    Engaged when the escalation has spent every remedy it can perform in place and the exit rung was withheld
    (nothing is watching that would bring a fresh process back). Escalating further there only churns children
    and faults work the worker cannot serve, so the escalation stops and the worker waits for the underlying
    condition to change. The recovery coordinator lifts it after its re-probe interval so one fresh escalation
    attempt runs, which restores service by itself if the condition cleared (a co-tenant process freeing the
    card's VRAM, disk space returning).

    A hold rather than a timed pause, so it is kept off the shared ``self_throttle_paused`` deadline: that
    deadline is owned by whichever backstop set the latest expiry, and a hold with no expiry cannot share it
    without one lifetime clobbering the other. Modelled on ``downloads_only_hold`` for the same reason."""

    recovery_park_reason: RecoveryParkReason | None = None
    """Which exhausted escalation engaged ``recovery_parked``; None when the worker is not parked."""

    recovery_park_since: float = 0.0
    """Wall-clock time the recovery park engaged; 0 when the worker is not parked."""

    self_throttle_paused: bool = False
    """Worker-initiated local pop-pause: the self-throttle backstop engaged because resource/OOM faults
    accumulated fast enough to risk the horde forcing the worker into maintenance. Stops new pops (in-flight
    work finishes) until the cooldown elapses. Kept separate from ``supervisor_paused`` so the worker's own
    throttle never clobbers (or is clobbered by) an operator's manual pause."""

    self_throttle_paused_until: float = 0.0
    """Wall-clock time the self-throttle pop-pause auto-resumes; 0 when not throttling."""

    self_throttle_pause_owner: PopPauseOwner | None = None
    """Which backstop set the standing self-throttle deadline, or None when not paused.

    The arming subsystems share the single deadline above rather than each holding a private one: the
    owner recorded here is whichever set the deadline currently in force (the later of any overlapping arms).
    Used to attribute the pop-governor reading, the arm/lapse ledger records, and the resume log line to the
    subsystem that actually caused the pause, instead of reporting a single hardcoded reason for all three."""

    self_throttle_pause_reason: str = ""
    """The owning backstop's specific, human-readable cause for the standing pop pause; empty when not paused.

    Carries the owner's own explanation (e.g. the measured free/floor RAM for a RAM-pressure pause, the fault
    count for the resource-fault backstop) so the reading and logs describe the real cause rather than a shared
    placeholder."""

    ram_pressure_pop_hold: bool = False
    """Soft, pre-floor pop hold set while system RAM is *approaching* its danger floor (within the marginal
    RAM reserve of it) or while an over-ceiling process is being drained for reclaim. Distinct from the hard
    ``self_throttle_paused`` (which fires at/below the floor): this stops the popper starting a new job's ttl
    clock on work the degraded worker cannot promptly serve, so the job does not age past its ttl in-queue and
    get aborted by the horde as too slow. In-flight work is unaffected; cleared as soon as RAM recovers and no
    process is draining."""

    post_processing_disabled_by_breaker: bool = False
    """The post-processing fault breaker has stopped advertising post-processing.

    Over-commit faults on accepted post-processing work feed the breaker; the faults the latch itself issues to
    drain pending work do not. While true the job popper stops advertising post-processing and the orchestrator
    faults pending chains without images, ending the fault->forced-maintenance spiral. Whether it clears without
    a restart depends on ``post_processing_breaker_auto_recoverable``. Deliberately not cleared by a
    save-our-ship soft reset."""

    post_processing_breaker_auto_recoverable: bool = False
    """Whether the current ``post_processing_disabled_by_breaker`` latch clears on its own.

    True for the rolling-window fault-count breaker: it clears once the window holds no over-commit fault and
    the offer probe finds a driven card the arbiter does not rule the post-processing peak out on. A latch
    set without the marker holds until restart. A whole-card residency that pauses the lane restores it at
    release whatever this latch holds, since the latch withholds the offer by itself. Read only while
    ``post_processing_disabled_by_breaker`` is true."""

    post_processing_breaker_tripped_at: float = 0.0
    """Wall-clock time the post-processing breaker tripped; 0 when not tripped (for the operator advisory/TUI)."""

    post_processing_disabled_reason: str = ""
    """Operator-facing reason post-processing was session-disabled; empty when still enabled.

    Set with ``post_processing_disabled_by_breaker``; it tells the TUI and the logs what tripped the latch.
    """

    post_processing_withheld_for_headroom: bool = False
    """The VRAM arbiter denies the post-processing peak on every driven card, so the offer is withheld.

    Re-evaluated every control-loop tick against the arbiter's cycle. Only a DENY (the peak exceeds the card's
    achievable ceiling) sets it; a transient shortage is a DEFER the dispatch ladder resolves, so free-VRAM
    swings never close the offer. Independent of the fault breaker's latch, and forced false when the breaker's
    master switch is off."""

    post_processing_offered: bool | None = None
    """The ``allow_post_processing`` value the last built image pop request carried; None before the first.

    The wire value folds the config, per-card advertising, the self-protection latches, feature readiness and
    commitment depth, so it can be False while the configured flag is True."""

    post_processing_offer_withheld_reason: str = ""
    """Operator-facing reason the last image pop withheld post-processing; empty when it was offered."""

    lora_disk_exhausted: bool = False
    """The LoRA cache volume is below its free-space floor and eviction could not clear it.

    Set by the main loop's disk check after the ad-hoc cache has had a chance to evict to make room.
    While true the worker stops advertising LoRA support on job pops (see the job popper's
    ``_effective_allow_lora``) so it isn't handed jobs whose LoRAs it cannot download, and the TUI
    surfaces a prominent warning. Cleared automatically once free space recovers above the floor."""

    lora_download_backoff: AuxDownloadBackoff = dataclasses.field(default_factory=AuxDownloadBackoff)
    """Escalating suppression of LoRA pops after repeated ad-hoc download teardowns.

    The process lifecycle records a strike whenever it reaps an inference slot stuck downloading
    auxiliary models; while the resulting window is active the job popper stops advertising LoRA
    support (see ``_lora_disk_permits``) so the worker stops feeding jobs into a failing download
    path. Windows double per consecutive strike and reset after a healthy stretch."""

    ti_download_backoff: AuxDownloadBackoff = dataclasses.field(default_factory=AuxDownloadBackoff)
    """Escalating reaction to repeated ad-hoc textual-inversion download teardowns.

    Mirrors ``lora_download_backoff`` but for textual inversions, and influences fault classification only:
    the pop request has no per-request textual-inversion capability flag to withhold, so an active window
    cannot suppress that traffic at the pop. While it is in force a fresh textual-inversion prefetch failure
    is classified terminal rather than retryable, so a job is not requeued into the same failing path."""

    wants_idle_fill_candidate: bool = False
    """The queue head has sat on an unfed device past the idle-fill threshold while a sibling inference
    process is free, so the popper should over-pop a small no-LoRA "fill" job up the sd15->sdxl ladder. The
    device may be waiting for a main model or have only mapped auxiliary downloads in progress; a sampler or
    an unclassified in-progress job suppresses the arm. This drives the escalating ``idle_fill_rung`` ladder.
    Armed and cleared by the scheduler around head-starvation. The popper ignores it while a whole-card pop
    claim holds, so the claimed model's own work is still asked for."""

    idle_fill_rung: int = 0
    """Index into the idle-fill ladder (small sd15 -> large sd15 -> small sd15 and sdxl -> large sd15 and sdxl),
    advanced by one each time a fill pop returns no job so the offer widens to heavier quick-start work, and reset to 0
    when a fill job is obtained or the scheduler clears ``wants_idle_fill_candidate``. Clamped to the concrete
    rung count (which skips baselines the worker has no model for) at pop time."""

    gpu_torch_incompatible: bool = False
    """Session-latched: an inference child reported the installed PyTorch does not carry CUDA kernels for this GPU.

    Set from the child's ``TORCH_GPU_INCOMPATIBLE`` report (the child is the only process that touches
    torch; the parent learns of the mismatch through that torch-free signal). The wheel's compiled
    architectures do not include the device's compute capability, so every job would die at the first
    kernel launch. While true the job/alchemy poppers stop popping entirely (the GPU cannot serve any
    work) and the TUI surfaces the reason prominently. The mismatch is a build/hardware fact, so this
    never clears at runtime: it is fixed by reinstalling the matching backend (and restarting)."""

    gpu_torch_incompatible_reason: str = ""
    """Operator-facing explanation for ``gpu_torch_incompatible`` (the child's ``info`` string), relayed
    verbatim to the TUI. Empty until the flag latches."""

    accelerator_unusable: bool = False
    """Session-latched: an inference child reported the accelerator refused its first allocation.

    Set from the child's ``ACCELERATOR_UNUSABLE`` report. The torch build matches the card and the device
    still raises, so the fault is in the host's driver. While true the job and alchemy poppers stop popping,
    because every job would fault at its first move to the device and the horde counts each as a drop. It
    never clears at runtime. A reboot or a driver module reload repairs the host, and the worker is restarted
    after it."""

    accelerator_unusable_reason: str = ""
    """Operator-facing explanation for ``accelerator_unusable`` (the child's ``info`` string). Empty until the
    flag latches."""

    torch_build_cpu_only: bool = False
    """Session-latched: an inference child reported the installed PyTorch is a CPU-only build.

    Set from the child's ``TORCH_BUILD_CPU_ONLY`` report. Unlike ``gpu_torch_incompatible`` nothing is
    broken: the build simply has no GPU backend, so image generation is disabled (CPU inference is
    impractically slow) while alchemy keeps running. While true the *image* job popper stops popping
    (the alchemy popper is unaffected). This is the runtime counterpart of the ``bin/backend`` 'cpu'
    sentinel: it makes a CPU torch build prevent image generation even when the sentinel was never set
    (e.g. a manual CPU install). A build fact, so it never clears at runtime; fixed by installing a GPU
    build (and restarting)."""

    torch_build_cpu_only_reason: str = ""
    """Operator-facing explanation for ``torch_build_cpu_only`` (the child's ``info`` string), relayed
    verbatim to the TUI. Empty until the flag latches."""

    consecutive_failed_jobs: int = 0
    consecutive_failed_submit_attempts: int = 0
    """Run of failed submit attempts against the remote submit endpoint, the pop side's submit-health signal.

    The job submitter is the only writer: it increments this once per failed submit attempt (a network error,
    an endpoint stall, a server rejection) and resets it to zero on any successful submit or duplicate-delivery
    acknowledgement. The popper reads it to withhold pops while the endpoint is not draining finished work, so
    the worker stops deepening a backlog it cannot clear. Distinct from ``consecutive_failed_jobs``: a submit
    stall is remote and self-healing (the in-flight retries are the probes; their first success clears this),
    so it must not feed the consecutive-failure pause or the exit_on_unhandled_faults shutdown."""
    too_many_consecutive_failed_jobs: bool = False
    too_many_consecutive_failed_jobs_time: float = 0.0
    consecutive_failed_jobs_pause_count: int = 0
    """How many times the consecutive-failures backstop has armed a pop pause over this worker's run.

    Monotonic (never reset when a pause lapses), so an observer that samples it after a run can tell
    whether the backstop fired at all, and how often, without watching the transient
    :attr:`too_many_consecutive_failed_jobs` flag. A soak's acceptance rests on this staying zero:
    pop-time auxiliary prefetch is meant to keep unprepared-LoRA jobs from ever tripping it."""
    # Must match CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS in pop_throttler.py;
    # this field is used by the status reporter for display only.
    too_many_consecutive_failed_jobs_wait_time: float = 180

    kudos_generated_this_session: float = 0.0
    kudos_events: deque[tuple[float, float]] = dataclasses.field(default_factory=deque)

    first_kudos_event_time: float | None = None
    """Wall-clock of the first successful submit (image or alchemy), or None before any kudos land.

    The kudos/hr rate is undefined until this is set: a cold worker reads "warming up" rather than a
    misleadingly low number built on the process-start-to-first-job lead-in."""

    eligible_seconds_total: float = 0.0
    """Cumulative *productive* wall-seconds since :attr:`first_kudos_event_time`: time during which the
    worker held at least one job anywhere in its pipeline. This is the honest denominator for the kudos/hr
    rate.

    Time with an empty pipeline (server exhaustion, server maintenance, or an operator pause that has
    already drained the local queue) earns no kudos and is not counted, so the rate neither decays while
    idle nor charges the cold-start lead-in. A pause or maintenance while queued work is still draining *is*
    productive (kudos keep landing) and is counted, so the exclusion keys off actual pipeline occupancy
    rather than the pause/maintenance flags."""

    _eligible_last_tick_time: float | None = None
    """Internal marker: wall-clock of the last :meth:`tick_eligible_seconds` call, for delta accumulation."""

    capacity_pops_in_flight: int = 0
    """Image and alchemy intake attempts that can still deliver work after a pause."""

    alchemy_forms_in_flight: int = 0
    """Alchemy forms currently anywhere in the pop->dispatch->submit pipeline.

    Maintained by the AlchemyCoordinator loop so other components (e.g. the job popper's
    no-jobs idle tracking) can treat active alchemy work as the worker being busy.
    """

    text_jobs_in_flight: int = 0
    """Text jobs currently popped, generating, or awaiting submit.

    Maintained by the text-generation coordinator so shutdown waits for a generation running in the
    external backend to be submitted (or faulted) before the control loop decides the worker is done.
    """

    avg_safety_seconds: float = 0.0
    """Exponential moving average of the measured wall-clock per safety check (0 until first sample).

    The safety stage is a single (often CPU-bound) process downstream of inference, and nothing bounded
    its queue: when inference outruns safety the post-inference backlog grew until jobs aged past their
    horde ttl and were server-aborted as "too slow". The job popper reads this (with
    ``recent_job_ttl``) to apply post-inference backpressure: stop popping while the safety backlog
    can no longer clear within the deadline, so the pipeline self-limits to its slowest stage instead
    of spiralling into forced maintenance. See :meth:`record_safety_duration`."""
    avg_safety_cpu_seconds: float = 0.0
    """The measured cost (seconds) of a safety check that ran on the CPU, 0.0 until one has.

    While it is 0.0, a safety process that starts on the CPU times a CPU check and the dispatcher seeds it with
    :attr:`safety_cpu_check_warm_seconds`."""

    safety_cpu_check_cold_seconds: float = 0.0
    """The duration (seconds) of the first CPU check timed at a safety process start, 0.0 until one is timed.

    It includes building the CPU side of the text-feature caches, so it is what the first CPU check of a
    process costs."""
    safety_cpu_check_warm_seconds: float = 0.0
    """The duration (seconds) of the second CPU check timed at a safety process start, 0.0 until one is timed."""

    recent_job_ttl: float | None = None
    """The most recent horde-supplied job ttl (seconds before the horde aborts a job as stale), or None.

    Captured on each successful pop; the popper uses it to size the post-inference backpressure budget to
    the actual deadline. Falls back to a conservative constant when the horde does not supply one."""

    @contextmanager
    def track_capacity_pop(self) -> Iterator[None]:
        """Hold a drain through request and source preparation, including overlapping image and alchemy pops."""
        self.capacity_pops_in_flight += 1
        try:
            yield
        finally:
            self.capacity_pops_in_flight -= 1

    @property
    def workload_intake_paused(self) -> bool:
        """Return whether the worker-wide posture forbids every workload popper from accepting new work.

        Workload-specific gates (for example, a CPU-only torch build disabling image generation while alchemy
        remains viable) stay with their flow. These five states are global contracts: shutdown, either local
        pause, download-only operation, and terminal-recovery parking all require every current and future
        workload flow to drain or remain idle rather than deepen the worker's queue.
        """
        return (
            self.shutting_down
            or self.supervisor_paused
            or self.self_throttle_paused
            or self.downloads_only_hold
            or self.recovery_parked
        )

    def pop_gate_held_since(self) -> float | None:
        """Return when the gate named by :attr:`last_pop_gate` engaged, or None while no gate holds pops.

        The popper writes the gate name and this stamp together, so a held gate always has an engagement time.
        Every reading of the gate's age (the harness stage snapshot, the supervisor snapshot, the pop-liveness
        line, the recovery coordinator's held-gate wedge) goes through this one rule.
        """
        if self.last_pop_gate is None:
            return None
        return self.last_pop_gate_since

    def record_safety_duration(self, seconds: float) -> None:
        """Fold one measured safety-check wall-clock into the EMA used for post-inference backpressure."""
        if seconds <= 0:
            return
        alpha = 0.2
        if self.avg_safety_seconds <= 0:
            self.avg_safety_seconds = seconds
        else:
            self.avg_safety_seconds = (1 - alpha) * self.avg_safety_seconds + alpha * seconds

    def record_safety_cpu_duration(self, seconds: float) -> None:
        """Fold one safety check that ran on the CPU into the average a waiting check's patience is set from."""
        if seconds <= 0:
            return
        alpha = 0.2
        if self.avg_safety_cpu_seconds <= 0:
            self.avg_safety_cpu_seconds = seconds
        else:
            self.avg_safety_cpu_seconds = (1 - alpha) * self.avg_safety_cpu_seconds + alpha * seconds

    def note_first_kudos_event(self, now: float) -> None:
        """Record the first successful submit, which starts the kudos/hr measurement window (idempotent)."""
        if self.first_kudos_event_time is None:
            self.first_kudos_event_time = now

    def tick_eligible_seconds(self, now: float, *, has_pipeline_work: bool, max_dt: float) -> None:
        """Advance the productive-time clock that denominates the kudos/hr rate; call once per control tick.

        Before the first submit the clock does not run (only the last-tick marker is kept fresh so the first
        productive interval is not overcounted). After it, wall-time since the previous tick is added only
        while the pipeline holds work, so idle, maintenance, and drained-pause stretches never inflate the
        denominator. ``max_dt`` clamps a stalled-loop gap so a long pause between ticks cannot dump a
        spurious burst of "productive" time into the total.
        """
        previous = self._eligible_last_tick_time
        self._eligible_last_tick_time = now
        if self.first_kudos_event_time is None or previous is None:
            return
        if has_pipeline_work:
            dt = now - previous
            if dt > 0:
                self.eligible_seconds_total += min(dt, max_dt)

    def initiate_shutdown(self) -> None:
        """Mark the worker as shutting down (idempotent)."""
        if not self.shutting_down:
            self.shutting_down = True
            self.shutting_down_time = time.time()

    def conclude_image_pop(
        self, now: float, *, empty: bool = False, card: int | None = None, cards: set[int] | None = None
    ) -> None:
        """Record intake progress. Only empty answers covering the fleet can excuse idle slots.

        A job or failure ends the sequence. For rotating requests use the oldest answer needed
        to cover every card, so one frequently queried device cannot refresh another's result.
        """
        self.last_pop_attempt_completed_at = now
        if not empty:
            self._empty_offer_times.clear()
            self._empty_coverage_since = None
            return
        self.last_pop_no_jobs_available = True
        if card is None:
            self._empty_offer_times.clear()
            self._empty_coverage_since = now
            return
        self._empty_offer_times[card] = now
        self._empty_coverage_since = (
            min(self._empty_offer_times[c] for c in cards)
            if cards and cards <= self._empty_offer_times.keys()
            else None
        )

    def pop_no_jobs_evidence_fresh(
        self,
        now: float,
        *,
        window_seconds: float = POP_NO_JOBS_EVIDENCE_WINDOW_SECONDS,
    ) -> bool:
        """Whether recent successful empty offers cover the worker and no local gate invalidated them."""
        stamp = self._empty_coverage_since
        return self.last_pop_no_jobs_available and stamp is not None and 0 <= now - stamp <= window_seconds

    def last_pop_recently(self) -> bool:
        """Return True if a pop request was sent to the horde within the last 10 seconds."""
        return (time.time() - self.last_job_pop_time) < 10
