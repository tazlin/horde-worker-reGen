"""Unified, ID-keyed job state management.

Every tracked job is exactly one ``TrackedJob`` in a single
``dict[GenerationID, TrackedJob]``, with an explicit :class:`JobStage`. All
stage changes funnel through one transition method that validates legality,
so "a job is in exactly one stage" is structural rather than emergent.

Stage collections that callers previously manipulated directly
(``jobs_pending_inference``, ``jobs_in_progress``, etc.) are now derived,
read-only views. The mutation API is unchanged in name and signature (the
methods remain ``async`` for interface stability) but mutations are plain
synchronous dict operations on the event-loop thread; sequences of awaits
can no longer interleave a partially-applied transition.

Notes on intentional semantics preserved from the previous implementation:

- A job remains visible in ``jobs_pending_inference`` while inference is in
  progress; it leaves that view only when the inference result (or a fault)
  arrives. Queue-size accounting depends on this.
- ``job_faults`` entries are kept independent of job lifetime; they are
  cleared explicitly via :meth:`clear_faults_for_job`, not by finalize/purge.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import auto

from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import (
    GenMetadataEntry,
    ImageGenerateJobPopResponse,
    LorasPayloadEntry,
)
from horde_sdk.ai_horde_api.consts import METADATA_TYPE, METADATA_VALUE
from horde_sdk.ai_horde_api.fields import GenerationID
from horde_sdk.worker.chaining import (
    CHAIN_NODE_STATE,
    POST_PROCESS_STAGE_NAME,
    SAFETY_CHECK_STAGE_NAME,
    ChainConsistencyError,
    ChainExecutionContext,
    image_generation_flow,
)
from horde_sdk.worker.consts import GENERATION_PROGRESS
from loguru import logger

from horde_worker_regen.process_management.ipc.messages import AuxModelKind, AuxModelRef, HordeImageResult
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.resources.hysteresis import HysteresisLatch
from horde_worker_regen.utils.job_queue_analyzer import JobQueueAnalyzer


class JobStage(enum.Enum):
    """The lifecycle stage a tracked job is currently in.

    A job is in exactly one stage at any instant. ``DETACHED`` is a transient
    hand-off stage: the job is tracked (still in lookup) but enqueued nowhere,
    e.g. between an inference result arriving and the job being queued for
    safety. Jobs must not remain ``DETACHED`` across loop iterations.
    """

    PENDING_INFERENCE = auto()
    """Popped and waiting for (or undergoing dispatch to) an inference process."""
    PENDING_ANNOTATION = auto()
    """A ControlNet generation job whose control map the image-utilities lane is deriving off-GPU.

    Entered from ``PENDING_INFERENCE`` when the lane is healthy and can serve the job's control type, so
    the job is held out of the inference-eligible set until its control map arrives. It returns to
    ``PENDING_INFERENCE`` on success (carrying the map) or on any fallthrough (annotation fault, age-out,
    or the lane dying), so a job here always resolves back into the normal generation flow and is never
    lost. This stage precedes the generation chain, so it drives no chain milestone."""
    INFERENCE_IN_PROGRESS = auto()
    """Sent to an inference process which has not yet returned a result."""
    DISAGGREGATION_DECODING = auto()
    """A disaggregated job whose sampling finished; its latent is being decoded to raw images on the VAE
    lane while the sampler slot has been released for the next job. On completion the job routes to the
    dedicated post-processing lane (if it requested post-processing) or straight to safety, the same as a
    monolithic inference completion.

    Deliberately not counted in ``jobs_in_progress`` (the inference concurrency cap), so the freed sampler is
    schedulable again, yet the job is still tracked and in-flight: the disaggregation orchestrator holds its
    decode state and hands off the images (or a fault) on completion. Unlike ``DETACHED`` this is a durable
    stage a job legitimately occupies across many loop iterations while the decode runs."""
    DETACHED = auto()
    """Tracked but not in any queue; a transient hand-off state."""
    PENDING_POST_PROCESSING = auto()
    """Inference finished and the job requested post-processing; waiting for the post-processing lane."""
    POST_PROCESSING = auto()
    """Sent to the post-processing process; awaiting the post-processed images."""
    PENDING_STRIP = auto()
    """A generation job whose post-processing includes background removal, awaiting its strip pass off-GPU.

    Background removal runs on the image-utilities lane (its ``rembg`` stack never enters the main venv), as
    the last image transform after any upscale or face-fix on the post-processing lane. Entered after
    inference (a strip-only job skips the post-processing lane) or after the post-processing lane finishes
    the other transforms; it advances to ``PENDING_SAFETY_CHECK`` on success. Background removal has no
    in-graph fallback, so a fault, age-out, or lane death here is a no-image fault (the job is reissued),
    matching the post-processing lane's policy."""
    PENDING_SAFETY_CHECK = auto()
    """Inference (and any post-processing) finished; waiting for a safety process slot."""
    SAFETY_CHECKING = auto()
    """Sent to the safety process; awaiting its verdict."""
    PENDING_SUBMIT = auto()
    """Ready to be submitted to the API (success or fault)."""


class InferenceFailureResolution(enum.Enum):
    """What the tracker decided to do with a job whose inference attempt failed.

    The two ``RETRY*`` outcomes leave the job in :attr:`JobStage.PENDING_INFERENCE` for another
    dispatch; ``FAULTED`` is terminal (the job has been moved to :attr:`JobStage.PENDING_SUBMIT` as a
    fault and counted once). Callers branch on this to log, audit, and (for ``RETRY_DEGRADED``) drive a
    more conservative re-dispatch.
    """

    RETRY = auto()
    """Requeued to ``PENDING_INFERENCE`` for a fresh, normal attempt (a crash/hang/transient failure)."""
    RETRY_DEGRADED = auto()
    """Requeued for one degraded, isolated attempt after a resource (out-of-memory) failure."""
    FAULTED = auto()
    """Attempts exhausted or the failure is non-retryable; moved to ``PENDING_SUBMIT`` as a terminal fault."""


_ALLOWED_TRANSITIONS: dict[JobStage, frozenset[JobStage]] = {
    JobStage.PENDING_INFERENCE: frozenset(
        {
            JobStage.PENDING_ANNOTATION,
            JobStage.INFERENCE_IN_PROGRESS,
            JobStage.DETACHED,
            JobStage.PENDING_POST_PROCESSING,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.PENDING_SUBMIT,
        },
    ),
    JobStage.PENDING_ANNOTATION: frozenset(
        {
            JobStage.PENDING_INFERENCE,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.DETACHED,
            JobStage.PENDING_SUBMIT,
        },
    ),
    JobStage.INFERENCE_IN_PROGRESS: frozenset(
        {
            JobStage.PENDING_INFERENCE,
            JobStage.DISAGGREGATION_DECODING,
            JobStage.DETACHED,
            JobStage.PENDING_POST_PROCESSING,
            JobStage.PENDING_STRIP,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.PENDING_SUBMIT,
        },
    ),
    JobStage.DISAGGREGATION_DECODING: frozenset(
        {
            JobStage.PENDING_INFERENCE,
            JobStage.DETACHED,
            JobStage.PENDING_POST_PROCESSING,
            JobStage.PENDING_STRIP,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.PENDING_SUBMIT,
        },
    ),
    JobStage.DETACHED: frozenset(
        {
            JobStage.PENDING_POST_PROCESSING,
            JobStage.PENDING_STRIP,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.PENDING_SUBMIT,
            JobStage.PENDING_INFERENCE,
        },
    ),
    JobStage.PENDING_POST_PROCESSING: frozenset(
        {JobStage.POST_PROCESSING, JobStage.PENDING_SAFETY_CHECK, JobStage.PENDING_SUBMIT, JobStage.DETACHED},
    ),
    JobStage.POST_PROCESSING: frozenset(
        {
            JobStage.DETACHED,
            JobStage.PENDING_POST_PROCESSING,
            JobStage.PENDING_STRIP,
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.PENDING_SUBMIT,
        },
    ),
    JobStage.PENDING_STRIP: frozenset(
        {
            JobStage.PENDING_SAFETY_CHECK,
            JobStage.PENDING_SUBMIT,
            JobStage.DETACHED,
        },
    ),
    JobStage.PENDING_SAFETY_CHECK: frozenset(
        {JobStage.SAFETY_CHECKING, JobStage.PENDING_SUBMIT, JobStage.DETACHED},
    ),
    JobStage.SAFETY_CHECKING: frozenset(
        {JobStage.DETACHED, JobStage.PENDING_SAFETY_CHECK, JobStage.PENDING_SUBMIT},
    ),
    JobStage.PENDING_SUBMIT: frozenset(),
}
"""Legal stage transitions. ``PENDING_SUBMIT`` is terminal; jobs leave it only by removal.

Terminality is what keeps a stale or duplicate result from resurrecting a job whose outcome is settled, so
the one path that may re-open a job (:meth:`JobTracker.readopt_post_inference_result`, adopting finished
work the worker had written off) asks for that permission explicitly rather than being granted it here."""

_POST_INFERENCE_FAULT_REF_PREFIX = "faulted after inference: "

MAX_HOST_COMMIT_REQUEUES: int = 3
"""How many times one job is requeued after the host refuses to commit a checkpoint mapping during its run.

The refusal after the last requeue faults the job for the horde to reissue. A refusal costs one dispatch and a
mapping attempt that fails before any weight is adopted, and the RAM admission re-judges the job before each
redispatch. Three re-judgements let a transient commit peak (a sibling's load, another lane's decode) drain, and
a job this host can never commit still leaves within four short attempts, well inside the horde's job timeout."""
"""Prefix of the metadata note :meth:`JobTracker.fault_post_inference_job` records.

Matched by :meth:`JobTracker.readopt_post_inference_result` to withdraw the note when the work that was
written off arrives after all, so a job delivered with its images does not also have a fault report."""


class JobFaultOrigin(enum.StrEnum):
    """What kind of action terminally faulted a job.

    A terminal fault reported by the worker's generation flow (an inference failure exhausting its retries,
    an un-submittable result) is a verdict on the work itself and feeds the consecutive-failure pop pause. A
    fault issued by scheduling recovery (the save-our-ship give-up faulting a wedged backlog so the horde
    reissues it) or by the auxiliary-prefetch pipeline (a job whose LoRA/TI could not be placed on disk before
    any generation ran) is not a generation outcome: the submit path must not let either manufacture the
    consecutive-failure pause.
    """

    GENERATION = enum.auto()
    """The default: a fault arising from generating, post-processing, safety-checking, or submitting the job."""
    SCHEDULING_RECOVERY = enum.auto()
    """A fault issued by a scheduling-recovery action, excluded from the failure pause. Covers the
    save-our-ship give-up faulting a wedged backlog and the scheduler proactively faulting an unroutable head
    (a model whose measured demand exceeds every card's achievable ceiling): both are card-fit/recovery
    verdicts the scheduling path owns, not generation outcomes, so neither may manufacture the pause."""
    AUX_PREFETCH = enum.auto()
    """A fault issued by the auxiliary-prefetch pipeline, excluded from the failure pause. A job faulted because
    a LoRA or textual inversion it references could never be placed on disk was never generated for, so a fetch
    the worker cannot satisfy is not a generation verdict and must not silence intake of unrelated work."""
    MALFORMED_POP = enum.auto()
    """A fault issued at the pop boundary for a job the worker refuses to accept (a pop carrying no usable model
    identity), excluded from the failure pause. Nothing was generated and no model can be blamed, so it is not a
    generation verdict. It does still reach the fault-rate breaker, because the horde counts the returned job as
    dropped exactly like any other fault, and a stream of them is a condition intake must back off from."""
    REMOTE_SUBMIT = enum.auto()
    """A fault the remote submit endpoint imposed, excluded from the failure pause. A generation whose result the
    worker produced but could not deliver (the endpoint stalled, force-faulted it as too slow, or its pop deadline
    lapsed before delivery) failed remotely, not at generating the work. Counting a run of these would let a
    remote outage manufacture the consecutive-failure pause and, under exit_on_unhandled_faults, a shutdown, so a
    condition the worker cannot influence would compound into a longer local outage."""


class PostProcessingFaultCause(enum.StrEnum):
    """Why a job that needed post-processing or a background strip was faulted without images.

    The post-processing fault breaker withholds the post-processing offer when the card cannot host the
    post-processing peak, and the breaker clears on a VRAM probe. Only :attr:`VRAM_OVERCOMMIT` is evidence of
    that, so it is the only cause :meth:`JobTracker.note_post_processing_overcommit_fault` counts. The other
    causes are faults the breaker's clear condition cannot observe, and withholding the single
    ``allow_post_processing`` flag for them would also withhold the upscales and face fixes the
    post-processing lane can serve.
    """

    VRAM_OVERCOMMIT = enum.auto()
    """The post-processing peak could not be hosted on the card. A chain faulted with a resource-class failure,
    a chain whose peak never fit the card's free VRAM within the admission patience, a post-processing lane
    reaped silent mid-pass, and a chain whose result never returned after its requeues all report this."""
    POST_PROCESSING_LANE_DISABLED = enum.auto()
    """A job requested upscaling or face fixing while the dedicated post-processing lane is disabled."""
    STRIP_LATENCY = enum.auto()
    """A background strip outlived its execution budget, its wait at the head of the strip queue, or the
    strip stage cap."""
    STRIP_SERVICE_FAILURE = enum.auto()
    """The image-utilities service returned a failed background strip."""
    STRIP_LANE_GONE = enum.auto()
    """A background strip's image-utilities lane went away after the job had spent its dispatch attempts."""
    UTILITIES_LANE_DISABLED = enum.auto()
    """A job requested background removal while the image-utilities lane is disabled."""


@dataclass
class TrackedJob:
    """A single job known to the worker, with its current lifecycle stage."""

    job_id: GenerationID
    """The generation ID this job is keyed by."""
    sdk_api_job_info: ImageGenerateJobPopResponse
    """The pop response for this job, as last seen."""
    stage: JobStage
    """The current lifecycle stage."""
    job_info: HordeJobInfo | None = None
    """Result-carrying job info. None only for jobs registered outside the normal pop path."""
    time_popped: float | None = None
    """Epoch time the job was popped, or None if it was never formally popped."""
    kudos_reward: float | None = None
    """What the horde's submit responses paid for this job in total, or None while no figure is known.

    Written by the submitter once every generation of the job has been delivered and read by the finalize
    observers, which is the only point where the reward and the job's timings are both available. Stays
    None for a job that faulted, was never delivered, or ran without contacting the horde."""
    pop_order: int = 0
    """Monotonic sequence assigned at registration; preserves pop/queue order."""
    stage_sequence: int = 0
    """Monotonic sequence assigned on each stage change; preserves FIFO order within a stage."""
    stage_timestamps: dict[str, float] = field(default_factory=dict)
    """Epoch time of the first entry into each stage, keyed by ``JobStage.name``.

    Together with ``time_popped`` this gives per-job latency breakdowns
    (queue wait, inference, safety, submit)."""
    current_stage_since: float = 0.0
    """Epoch time the job entered its *current* stage (updated on every transition).

    Unlike ``stage_timestamps`` (which records only the *first* entry into each stage), this tracks the
    latest entry, so a job's true time-in-stage is accurate even after it cycles back through a stage (e.g.
    a safety re-check). Drives the status dump's per-stage aging so a stuck stage shows a growing age."""
    inference_attempts: int = 0
    """How many inference attempts have failed for this job; bounds retry against ``max_inference_attempts``."""
    resource_failures: int = 0
    """How many failed inference attempts were classified as resource failures, retained through retries."""
    fault_reason: str | None = None
    """Why this job faulted, or None while it has not.

    Retain the text sent to the Horde so finalization observers can include it in the job's metrics.
    Without this field, diagnosing a fault from the metrics requires reconstructing the cause from logs.
    Clear it when a post-inference fault is withdrawn so an accepted result does not retain an obsolete reason."""
    fault_counted: bool = False
    """Whether this job has already been counted in the worker's faulted-job total.

    A job can be marked faulted at the moment its fate is decided (a terminal inference or scheduling fault)
    and again when its fault report is delivered to the horde. Both paths count through the same latch so the
    total counts a faulted job exactly once, whichever path reaches it first and however many generations the
    job would otherwise have submitted."""
    degraded_retry_used: bool = False
    """Whether this job has already spent its one degraded (isolated) retry for a resource failure."""
    host_commit_refusals: int = 0
    """How many of this job's runs the host refused to commit a checkpoint mapping for.

    Bounded by :data:`MAX_HOST_COMMIT_REQUEUES` and kept apart from ``inference_attempts``, since a refusal is a
    host memory condition and no verdict on the job."""
    aux_resolve_requeued: bool = False
    """Whether an inference child has returned this job because its auxiliary files did not resolve.

    Such a requeue does not spend an inference attempt. The prefetch coordinator bounds the job's later auxiliary holds
    from its pop instead, so a file the download process keeps reporting present while the child cannot read it
    does not cycle the job forever."""
    needs_degraded_dispatch: bool = False
    """Set when this job's next dispatch should run degraded/isolated (consumed by the scheduler)."""
    admitted_over_budget: bool = False
    """Set when the scheduler admitted this job despite the VRAM budget judging it does not fit.

    Such a job was knowingly over-committed onto a contended device, so a crash/hang of its slot is a
    resource failure even though the dead slot leaves no message to classify. Carrying the signal on the
    job lets the fault path route it to the bounded degraded/isolated retry instead of a plain
    re-dispatch onto another equally-over-committed slot, which would only kill a second process."""
    admitted_exclusive: bool = False
    """Set with ``admitted_over_budget`` when ``overbudget_exclusive_mode`` is on: this heavy job must run
    with its planned device to itself. While such a job is pending or in progress the scheduler suppresses
    concurrent pre-staging/dispatch of other models on that card so a second resident model cannot push free
    VRAM to ~0 and spill this job's weights to system RAM. It also earns a per-step hang grace
    (``overbudget_step_timeout``) so its legitimately slow steps are not killed as a hang."""
    admitted_exclusive_device_index: int | None = None
    """The card planned for an exclusive admit, or None when the admit could not yet be attributed.

    An unattributed exclusive job suppresses work worker-wide. This conservative fallback preserves the
    single-GPU contract and prevents a cold-start or pre-routing admit from being treated as safe on every
    card merely because its destination is not known yet.
    """
    last_dispatched_device_index: int | None = None
    """The card this job was last dispatched to, or None on a single-GPU host (no card attribution).

    Keys this model's over-budget fault streak per card so a model unservable on a small card can still be
    advertised and run on a larger one. None on single-GPU keeps the streak worker-wide, exactly as before."""
    measured_attempt: bool = False
    """Set when the scheduler admitted this job through the arbiter's measured-load escape hatch: a starved head
    at a converged-empty card whose demand missed the instantaneous reading by a within-band shortfall, admitted
    for one real load so measured reality decides rather than the conservative static prediction.

    A resource (OOM) fault of such a job is not the ordinary transient over-commit that earns a degraded retry:
    it is the real attempt failing, the strongest possible evidence the demand does not fit this card now. The
    fault path arms the model's conditional ceiling hold with the attempted demand, so the model is not offered
    into the same wall until the ceiling recedes. Subject to the ordinary attempt cap, the job may retry on a
    different eligible card, but cannot spend the exceptional attempt twice on one card. A success clears
    naturally when the job leaves the tracker and the learned-peak machinery records the true figure."""
    measured_attempt_candidate_mb: float = 0.0
    """The candidate demand (MB) the measured-load attempt was admitted under, recorded so a failing attempt
    arms the ceiling hold against the demand the real load actually failed at rather than a re-derived estimate."""
    measured_attempt_device_index: int | None = None
    """The card owning the active measured attempt; None is also the single-card scope.

    ``measured_attempt`` distinguishes an active single-card attempt from no active attempt. The device value
    prevents a retry routed to another card from inheriting the prior card's continuation admit.
    """
    measured_attempted_device_indices: set[int | None] = field(default_factory=set)
    """Cards on which this job has already spent its one exceptional measured attempt."""
    premade_control_map_bytes: bytes | None = None
    """The ControlNet control map (PNG bytes) the image-utilities lane annotated ahead of dispatch, or None.

    Set for a ControlNet job whose source image is not already a control map and which did not request the
    control map as its output: the utilities lane derives the map before the job is eligible for inference
    dispatch, and the scheduler carries these bytes on the inference control message so the child injects
    them instead of re-annotating in the main venv. None for every other job. See the image-utilities lane
    explanation doc for the pre-annotation flow."""
    annotation_attempted: bool = False
    """Set once the image-utilities lane has been asked to pre-annotate this job's control map.

    Latched at the moment the job is parked in ``PENDING_ANNOTATION`` and never cleared, so a job released
    back to ``PENDING_INFERENCE`` by success, annotation fault, age-out, or lane death is dispatched exactly
    once as decided and can never be re-parked by a later control-loop scan. This is the anti-ping-pong
    guard: without it a job that fell through to in-graph annotation would be re-selected for the lane on
    the next tick and oscillate."""
    annotation_process_id: int | None = None
    """The image-utilities process id that owns this job's in-flight annotation, or None.

    Set when the job is parked in ``PENDING_ANNOTATION`` and dispatched, so the orphan reconcile can
    release the job to in-graph the instant that specific lane process is gone (died or was replaced),
    rather than waiting for the age-out backstop. Cleared implicitly when the job leaves the stage."""
    strip_process_id: int | None = None
    """The image-utilities process id that owns this job's in-flight background strip, or None.

    None while the job waits in ``PENDING_STRIP`` for a free lane; set when the strip is dispatched, so the
    orphan reconcile can act the instant that specific lane process is gone (died or was replaced) rather
    than waiting for the age-out backstop. Cleared implicitly when the job leaves the stage."""
    strip_dispatched_at: float | None = None
    """Epoch time this job's background strip was handed to a lane, or None while it is still queued.

    The strip execution budget is measured from here, never from stage entry: the lane is single-serial, so a
    job can sit legitimately queued behind other strips for far longer than any one strip may take. Cleared
    when the job is re-queued for another lane, so the replacement gets the full budget rather than inheriting
    the dead lane's elapsed time."""
    strip_head_since: float | None = None
    """Epoch time this queued strip reached the head of the strip queue, or None while it is not there.

    The head is the first queued strip with no dispatched strip ahead of it. The queue-wait budget is measured
    from here, because a strip behind a running pass is waiting for the lane to finish that pass. The parent
    stamps it on the first tick the job is at the head and clears it on dispatch, on requeue after a lost lane,
    and whenever a strip ahead takes the head back."""
    strip_dispatch_attempts: int = 0
    """How many times this job's background strip has been dispatched to a lane.

    Bounds re-dispatch after a lane replacement so a job whose images reliably kill the lane cannot cycle
    through replacements indefinitely; past the cap it is faulted like any other unservable strip."""
    post_process_process_id: int | None = None
    """The post-processing process id that owns the current post-processing attempt, if any."""
    post_process_launch_identifier: int | None = None
    """The process-launch identifier that owns the current post-processing attempt, if any."""
    safety_process_id: int | None = None
    """The safety process id that owns the current safety-check attempt, if any."""
    safety_launch_identifier: int | None = None
    """The process-launch identifier that owns the current safety-check attempt, if any."""
    safety_cpu_requested: bool = False
    """Whether this attempt explicitly requested a CPU check on the safety process."""
    disaggregation_declined: bool = False
    """Set when this job was pulled back out of the disaggregated pipeline to run monolithically instead.

    Latched when the orchestrator re-routes a job whose disaggregated stage kept failing resource-class (device
    out-of-memory) past the defer window. While set, the disaggregation-eligibility predicate treats the job as
    monolithic (so it is charged its full footprint and never re-claimed into the pipeline). Cleared naturally
    when the job leaves the tracker. See :meth:`requeue_disaggregated_for_monolithic`."""
    aux_models_prepared: bool = False
    """Whether every auxiliary file (LoRA/TI) this job references is known present on disk.

    Set by the prefetch pipeline once the job's full auxiliary set has been placed by the download
    process; until then the job is invisible to dispatch and holds no sampling lane or sampling-peak
    reservation. Its checkpoint may still preload into a wholly empty slot when no runnable job competes.
    Withdrawn (see :meth:`JobTracker.invalidate_job_aux_preparation`) when an inference child later fails
    to resolve one of the files, so the prefetch is re-armed instead of the job being re-dispatched into
    the same failure. Also withdrawn at dispatch when a skip verdict the readiness relied on has lapsed
    (:meth:`JobTracker.confirm_aux_preparation_at_dispatch`).
    """
    aux_models_prepared_at: float | None = None
    """Epoch time :attr:`aux_models_prepared` last became true, or None while the job is still gated.

    With :attr:`time_popped` this measures the wall time a job spent blocked on its auxiliary files being
    placed on disk, which is the part of its queue wait attributable to LoRA/TI fetching rather than to
    scheduling. A job whose files were already on disk stamps this when the download process's presence result
    arrives, so its wait reads as that round trip rather than as unknown."""
    aux_present_lora_keys: set[str] = field(default_factory=set)
    """The LoRAs the download process reported present for this job, keyed like the LoRA skip verdicts.

    The download process applies the eviction pins a request carries before it responds, and the pins cover every
    tracked job that still needs its files, so a LoRA reported present for this job stays on disk while the job
    is tracked. The set belongs to this job alone. Another job referencing the same LoRA requests it from the download
    process itself, because the file may have been evicted once this job's pin lapsed. Cleared by
    :meth:`JobTracker.invalidate_job_aux_preparation` when an inference child fails to resolve one of the files.
    """
    aux_present_ti_keys: set[str] = field(default_factory=set)
    """The textual inversions the download process reported present for this job, on the terms of
    :attr:`aux_present_lora_keys`."""
    queue_depth_at_dispatch: int | None = None
    """How many other jobs were queued for or running inference when this job was last dispatched.

    Counts tracked jobs in ``PENDING_INFERENCE`` and ``INFERENCE_IN_PROGRESS`` other than this one, taken at
    the dispatch that moved this job into inference. None for a job that never reached dispatch."""
    post_processing_depth_at_dispatch: int | None = None
    """How many other jobs were queued for or running post-processing when this job was last dispatched.

    Counts tracked jobs in ``PENDING_POST_PROCESSING`` and ``POST_PROCESSING`` other than this one. A job
    that requests post-processing behind a busy lane pays a tail its own generation did not cause."""
    post_processing_chain_seconds: float | None = None
    """Seconds the lane spent inside the post-processing chain for this job, summed over its images."""
    post_processing_encode_seconds: float | None = None
    """Seconds the lane spent encoding this job's post-processed images for upload."""
    post_processing_output_width: int | None = None
    """Width of this job's first post-processed image."""
    post_processing_output_height: int | None = None
    """Height of this job's first post-processed image."""
    dispatch_hold_seconds: float | None = None
    """Seconds this job's dispatch was held by the residency-reconciliation gate before it was admitted;
    None when it was never held. Recorded by the scheduler on the release so the job record can carry
    it and the queue wait can be attributed."""
    served_whole_card: bool | None = None
    """Whether a whole-card exclusive residency for this job's model was held on its card at dispatch.

    Such a job runs with the card to itself and is charged the amortized cost of establishing that residency,
    so it is not comparable to a co-resident job of the same shape. None until the job is dispatched."""
    serving_process_age_seconds: float | None = None
    """How long the inference process serving this job had been alive at dispatch, in seconds.

    A freshly spawned process has cold component/RAM caches, so its first jobs pay loads a long-lived
    process would not. None when the dispatch site did not attribute a process."""
    chain_context: ChainExecutionContext | None = None
    """The chain-stage state for this job's unit of work, or None for jobs registered outside the pop path.

    Built at registration from the job's requested stages (generate, optional post-processing, safety,
    submit) and advanced in lockstep with :class:`JobStage` transitions, so any observer can read which
    stage of the routing plan the job is in without re-deriving it from queue membership."""
    retry_granted_by_recovery: bool = False
    """Set when a pool-rebuild requeued this job to ``PENDING_INFERENCE`` as part of a save-our-ship soft reset.

    A rebuild grants the in-flight job another attempt, but a blanket give-up firing before the rebuilt pool
    has had a chance to dispatch it would terminally fault the very retry the rebuild just granted. While this
    is set the non-terminal give-up leaves the job queued so it gets a dispatch opportunity first; a dispatch
    (``mark_inference_started``) clears it, and a terminal give-up faults it regardless (the wedge outlived the
    continuation cycle)."""
    fault_origin: JobFaultOrigin = JobFaultOrigin.GENERATION
    """Which kind of action terminally faulted this job; see :class:`JobFaultOrigin`.

    Read by the submit path to decide whether the fault counts toward the consecutive-failure pop pause: a
    scheduling-recovery give-up is excluded, a generation/submit fault is not."""
    submit_in_flight: bool = False
    """Whether the submitter has taken this job and its delivery to the horde has begun.

    The point of no return for any late result that would otherwise re-open a finished job: once set, the
    job's outcome is being reported and only the submit path may change it. Latched, never cleared, because
    the submitter drives every taken job to finalization (delivered or punted)."""


@dataclass(frozen=True)
class JobTrackerSnapshot:
    """Immutable snapshot of the job tracker state."""

    jobs_lookup: dict[ImageGenerateJobPopResponse, HordeJobInfo]
    jobs_in_progress: tuple[ImageGenerateJobPopResponse, ...]
    job_faults: dict[GenerationID, list[GenMetadataEntry]]
    jobs_pending_safety_check: tuple[HordeJobInfo, ...]
    jobs_being_safety_checked: tuple[HordeJobInfo, ...]
    jobs_pending_post_processing: tuple[HordeJobInfo, ...]
    jobs_being_post_processed: tuple[HordeJobInfo, ...]
    jobs_pending_submit: tuple[HordeJobInfo, ...]
    jobs_pending_inference: tuple[ImageGenerateJobPopResponse, ...]
    job_pop_timestamps: dict[ImageGenerateJobPopResponse, float]

    num_jobs_faulted: int
    total_num_completed_jobs: int
    total_num_inference_starts: int
    total_num_post_processing_progress: int
    max_pending_megapixelsteps: int
    triggered_max_pending_megapixelsteps: bool
    triggered_max_pending_megapixelsteps_time: float
    last_job_submitted_time: float


class JobTracker:
    """Owner of all job lifecycle state, keyed by ``GenerationID``.

    The mutation methods are ``async def`` so existing call sites (and any
    future cross-loop implementation) keep working, but each mutation is a
    single synchronous operation; there is no internal actor or queue.
    """

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        """Initialize the job tracker.

        Args:
            clock: Injectable time source (defaults to the wall clock); read for time-scoped auxiliary skip
                verdicts so a caller driving the tracker on a synthetic clock stays deterministic.
        """
        self._clock = clock
        self._jobs: dict[GenerationID, TrackedJob] = {}
        self._job_faults: dict[GenerationID, list[GenMetadataEntry]] = {}

        self._num_jobs_faulted = 0
        self._total_num_completed_jobs = 0
        self._total_num_successful_submits = 0
        self._total_num_inference_starts = 0
        self._total_num_post_processing_progress = 0
        self._max_pending_megapixelsteps = 25
        self._card_megapixelstep_budgets: dict[int, int] = {}
        self._triggered_max_pending_megapixelsteps_flag = False
        self._triggered_max_pending_megapixelsteps_time_value = 0.0
        self._last_job_submitted_time = time.time()

        self._sequence_counter = 0
        self._finalize_observer: Callable[[TrackedJob, HordeJobInfo], None] | None = None
        self._inference_failure_release_observer: Callable[[GenerationID], None] | None = None
        self._terminal_fault_observer: Callable[[str | None], None] | None = None

        # Circuit-breaker / self-throttle bookkeeping (raw counts + timestamps; the scheduler and process
        # manager apply the configured thresholds). A model the device genuinely cannot run faults every
        # attempt no matter how it is isolated; tracked here so the worker can stop popping/admitting it
        # before the horde server forces maintenance for "dropping too many jobs".
        # Keyed by (model, device_index): the over-budget fault streak is per card, so a model unservable on
        # a small card is still advertised/run on a larger one. device_index is None on a single-GPU host, so
        # the keying collapses to one entry per model, behaviourally identical to the prior model-only keys.
        self._model_overbudget_fault_counts: dict[tuple[str, int | None], int] = {}
        self._model_last_overbudget_fault_time: dict[tuple[str, int | None], float] = {}
        # Models that have produced at least one inference result this session. A measured resident footprint
        # is only allowed to override a model's seed once the model has shown it runs here at all.
        self._models_with_results: set[str] = set()
        # Models on a conditional ceiling hold: the measured arbiter found their predicted demand above the
        # card's current achievable ceiling (total net of the noise buffer and the sustained foreign floor), so
        # it is not servable *while that ceiling holds*. Keyed by (model, device_index) to the candidate demand
        # (MB) recorded at hold time; consulted by is_model_locally_unservable_for so pop advertising and
        # dispatch both stop offering the model. The hold is not permanent: is_model_held_by_ceiling re-reads
        # the *current* ceiling via the injected provider and lifts the hold once the ceiling has receded past
        # the hysteresis margin (the foreign floor dropped, e.g. the operator freed other-process VRAM), so the
        # model becomes advertisable again with no operator action; a later shortfall re-arms it.
        self._ceiling_held_models: dict[tuple[str, int | None], float] = {}
        # Count of measured-load attempts that ended in a resource (OOM) fault: the real load the arbiter's
        # escape hatch admitted failed, arming the ceiling hold on the strongest possible evidence. Counted here
        # (where the OOM is observed) rather than on the arbiter, which is a pure per-cycle function that never
        # sees a job's outcome; the arbiter counts attempts started. A successful attempt needs no counter: the
        # job completes and the learned-peak machinery records the true figure.
        self.measured_attempt_faults = 0
        # Reads the current achievable ceiling (MB) for a card, injected at wiring time so the live predicate
        # need not reach into the scheduler that owns the foreign-floor tracker. None until wired (or on a card
        # with no ceiling read yet), in which case a hold cannot be proven lifted and is kept.
        self._achievable_ceiling_provider: Callable[[int | None], float | None] | None = None
        self._recent_resource_fault_times: list[float] = []
        # Post-processing over-commit faults (the planner's unhostable-peak faults and watchdog-reaped
        # post-processing-stage stalls), for the feature-level circuit breaker that disables post-processing
        # after a run of them. Feature-level, not per-model, so a flat timestamp list suffices.
        self._recent_post_processing_fault_times: list[float] = []

        # Cumulative completed inference results per card, for the dashboard's per-card jobs/hr trend. Keyed
        # like the fault streaks (device_index, None on a single-GPU host); monotonic across the session.
        self._card_inference_results: dict[int | None, int] = {}

        # The tracker does not keep a worker-wide record of which LoRAs or TIs are on disk. The download process
        # holds the files and runs every evictor, so presence is its report, recorded per job on the tracked job
        # (TrackedJob.aux_present_lora_keys and aux_present_ti_keys).

        # LoRA/TI files a job references whose ad-hoc download was ruled out. A skipped file is not on disk, but
        # a job's aux set counts as ready once every file is reported present for the job or skipped, letting a
        # bad LoRA's job dispatch (the generator skips it and records a fault)
        # instead of faulting the job. The value is the verdict's expiry: None for a permanent verdict (a
        # surfaced rejection such as invalid, too large, or NSFW on an SFW-only worker; the file will never
        # be usable) and an absolute timestamp for an incident-scoped verdict (a terminal plain download
        # failure; the file may become fetchable again once the incident passes).
        self._skipped_lora_keys: dict[str, float | None] = {}
        self._skipped_ti_keys: dict[str, float | None] = {}

        # Defaults to one attempt (no retry: the pre-resiliency behaviour) so a directly-constructed
        # tracker faults terminally; the worker opts into bounded retry via set_retry_policy().
        self._max_inference_attempts = 1

    def set_retry_policy(self, max_inference_attempts: int) -> None:
        """Set how many inference attempts a job may have before it is reported faulted (clamped to >= 1)."""
        self._max_inference_attempts = max(1, max_inference_attempts)

    # region circuit-breaker / self-throttle accounting

    _RESOURCE_FAULT_RETENTION_SECONDS = 3600.0
    """How long resource-fault timestamps are retained for the self-throttle window query."""

    def _record_resource_fault(self, model: str | None, *, device_index: int | None = None) -> None:
        """Record a terminal resource/OOM fault (per-(model, card) streak + global timestamp for throttle).

        Args:
            model: The faulting job's model, or None (no per-model streak then).
            device_index: The card the job ran on, or None on a single-GPU host (worker-wide streak).
        """
        now = time.time()
        self._recent_resource_fault_times.append(now)
        cutoff = now - self._RESOURCE_FAULT_RETENTION_SECONDS
        self._recent_resource_fault_times = [t for t in self._recent_resource_fault_times if t >= cutoff]
        if model is None:
            return
        key = (model, device_index)
        self._model_overbudget_fault_counts[key] = self._model_overbudget_fault_counts.get(key, 0) + 1
        self._model_last_overbudget_fault_time[key] = now

    def record_model_inference_success(self, model: str | None, *, device_index: int | None = None) -> None:
        """Clear a model's over-budget fault streak after it produces a result on the card it ran on.

        Args:
            model: The succeeding job's model.
            device_index: The card it ran on (clears just that card's streak); None clears every card's
                streak for the model (a single-GPU success, or an unattributed one).
        """
        if model is None:
            return
        self._models_with_results.add(model)
        if device_index is None:
            keys_to_clear = [key for key in self._model_overbudget_fault_counts if key[0] == model]
            keys_to_clear += [
                key for key in self._model_last_overbudget_fault_time if key[0] == model and key not in keys_to_clear
            ]
        else:
            keys_to_clear = [(model, device_index)]
        cleared = False
        for key in keys_to_clear:
            if self._model_overbudget_fault_counts.pop(key, None) is not None:
                cleared = True
            self._model_last_overbudget_fault_time.pop(key, None)
        if cleared:
            logger.debug(f"Model {model} produced a result; clearing its over-budget fault streak.")

    def has_model_produced_result(self, model: str | None) -> bool:
        """Whether ``model`` has completed at least one inference on this worker since it started."""
        return model is not None and model in self._models_with_results

    _CEILING_HOLD_LIFT_MARGIN_MB = 256.0
    """Hysteresis margin (MB): a ceiling hold lifts only once the candidate fits the current ceiling with this
    much to spare, so a ceiling hovering at the candidate's demand does not flap the hold on and off."""

    def set_achievable_ceiling_provider(self, provider: Callable[[int | None], float | None]) -> None:
        """Inject the reader of a card's current achievable ceiling (MB), used to lift ceiling holds live."""
        self._achievable_ceiling_provider = provider

    def hold_model_by_ceiling(
        self,
        model: str | None,
        *,
        device_index: int | None = None,
        candidate_mb: float,
    ) -> bool:
        """Place (or refresh) a conditional ceiling hold on a model; return True when newly armed.

        Records the candidate demand (MB) the hold was taken under, so :meth:`is_model_held_by_ceiling` can lift
        it once the current ceiling recedes past the hysteresis margin. Returns True only when the hold was not
        already present (a fresh arm, or a re-arm after an earlier lift), so a caller can edge-trigger its one
        operator warning on each arm rather than on every evaluation. ``device_index`` is None on a single-GPU
        host and the card index on a multi-GPU host.
        """
        if model is None:
            return False
        key = (model, device_index)
        newly_armed = key not in self._ceiling_held_models
        self._ceiling_held_models[key] = candidate_mb
        return newly_armed

    def is_model_held_by_ceiling(self, model: str | None, *, device_index: int | None = None) -> bool:
        """Return whether ``model`` is currently held below a card's achievable ceiling, lifting stale holds.

        A live predicate, not a latch: each matching hold is re-checked against the *current* achievable ceiling
        read through the injected provider. A hold is lifted (and forgotten, so a later shortfall re-arms and may
        re-warn) once the candidate fits the current ceiling with the hysteresis margin to spare
        (``candidate <= ceiling - margin``); until then it stays held. When no current ceiling can be read (no
        provider wired, or the card has no reading yet) the hold cannot be proven lifted and is kept. With
        ``device_index`` given, the card's own hold and any worker-wide (None-keyed) hold are considered; with
        None, every card's hold for the model is (so a single-GPU query, with one None-keyed entry, is
        unchanged).
        """
        if model is None:
            return False
        if device_index is None:
            candidate_keys = [key for key in self._ceiling_held_models if key[0] == model]
        else:
            candidate_keys = [
                key for key in ((model, device_index), (model, None)) if key in self._ceiling_held_models
            ]
        held = False
        for key in candidate_keys:
            candidate_mb = self._ceiling_held_models[key]
            current_ceiling_mb = (
                self._achievable_ceiling_provider(key[1]) if self._achievable_ceiling_provider is not None else None
            )
            if current_ceiling_mb is None:
                held = True
                continue
            if HysteresisLatch(active=True).update(
                candidate_mb - current_ceiling_mb,
                engage_at=0.0,
                release_at=-self._CEILING_HOLD_LIFT_MARGIN_MB,
            ):
                held = True
            else:
                del self._ceiling_held_models[key]
        return held

    def get_model_overbudget_fault_count(self, model: str | None, *, device_index: int | None = None) -> int:
        """Return the consecutive terminal over-budget fault count for ``model`` (0 if none).

        With ``device_index`` given, the streak for that card; with None, the worst (max) streak across every
        card (so the single-GPU worker-wide reading, where there is one entry, is unchanged).
        """
        if model is None:
            return 0
        if device_index is not None:
            return self._model_overbudget_fault_counts.get((model, device_index), 0)
        counts = [
            count for (key_model, _device), count in self._model_overbudget_fault_counts.items() if key_model == model
        ]
        return max(counts) if counts else 0

    def model_last_overbudget_fault_time(self, model: str | None, *, device_index: int | None = None) -> float | None:
        """Return the wall-clock time of ``model``'s last terminal over-budget fault, or None.

        With ``device_index`` given, the time for that card; with None, the most recent across every card.
        """
        if model is None:
            return None
        if device_index is not None:
            return self._model_last_overbudget_fault_time.get((model, device_index))
        times = [t for (key_model, _device), t in self._model_last_overbudget_fault_time.items() if key_model == model]
        return max(times) if times else None

    def count_recent_resource_faults(self, window_seconds: float, now: float | None = None) -> int:
        """Return how many terminal resource/OOM faults occurred within the last ``window_seconds``."""
        current = time.time() if now is None else now
        cutoff = current - window_seconds
        return sum(1 for t in self._recent_resource_fault_times if t >= cutoff)

    def note_post_processing_overcommit_fault(self, cause: PostProcessingFaultCause) -> None:
        """Record a post-processing fault for the feature-level circuit breaker when it is a VRAM over-commit.

        Every site that faults a job's post-processing or background strip reports here with its cause, so the
        classification is made in one place. Only :attr:`PostProcessingFaultCause.VRAM_OVERCOMMIT` is counted,
        because the breaker's clear condition is a VRAM probe and nothing else the breaker can do helps the
        other causes. Feature-level, so no per-model streak is kept.

        Args:
            cause: Why the job was faulted.
        """
        if cause is not PostProcessingFaultCause.VRAM_OVERCOMMIT:
            return
        now = time.time()
        self._recent_post_processing_fault_times.append(now)
        cutoff = now - self._RESOURCE_FAULT_RETENTION_SECONDS
        self._recent_post_processing_fault_times = [t for t in self._recent_post_processing_fault_times if t >= cutoff]

    def count_recent_post_processing_faults(self, window_seconds: float, now: float | None = None) -> int:
        """Return how many post-processing over-commit faults occurred within the last ``window_seconds``."""
        current = time.time() if now is None else now
        cutoff = current - window_seconds
        return sum(1 for t in self._recent_post_processing_fault_times if t >= cutoff)

    def note_card_inference_result(self, device_index: int | None) -> None:
        """Count one completed inference result against the card it ran on (the per-card jobs/hr source)."""
        self._card_inference_results[device_index] = self._card_inference_results.get(device_index, 0) + 1

    def get_card_inference_results(self, device_index: int | None) -> int:
        """Return cumulative completed inference results on ``device_index`` this session (0 if none)."""
        return self._card_inference_results.get(device_index, 0)

    # endregion

    def set_finalize_observer(self, observer: Callable[[TrackedJob, HordeJobInfo], None]) -> None:
        """Register a callback invoked with each job's final tracked state at finalize time.

        Used by the run-metrics aggregator to fold per-job stage latencies into the
        worker-wide metrics snapshot without wrapping tracker methods.
        """
        self._finalize_observer = observer

    def set_inference_failure_release_observer(self, observer: Callable[[GenerationID], None]) -> None:
        """Register a callback invoked with each job id whose inference failure this tracker resolves.

        The disaggregation orchestrator holds per-job pipeline state (pin, reservation, held intermediates)
        that a crash-path resolution here bypasses entirely: on a requeue the orchestrator would otherwise
        re-dispatch its held copy in parallel with the tracker's fresh attempt (the pending head then parks
        behind its own duplicate's sampler pin), and on a terminal fault the held state becomes a zombie that
        can re-dispatch a job that is no longer tracked. The manager registers the orchestrator's
        ``release_job`` here so both branches drop that state first; it is idempotent and a no-op for jobs
        the orchestrator does not hold, so calling it for monolithic jobs is safe.
        """
        self._inference_failure_release_observer = observer

    def set_terminal_fault_observer(self, observer: Callable[[str | None], None]) -> None:
        """Register a callback invoked with the model of every job this tracker faults terminally.

        Called at the fault decision, not at submit time. The session's faulted counter is only incremented
        when a faulted result is delivered, so a rate breaker reading that counter would learn of a burst
        well after the horde had already counted the drops against the worker.

        Only :attr:`JobFaultOrigin.GENERATION` faults are reported. A scheduling-recovery fault, an
        auxiliary-prefetch give-up, and a remote-submit failure are each a verdict on something other than
        the worker's ability to generate (see :class:`JobFaultOrigin`), so none of them may drive a
        worker-wide intake pause; a quarantine sweep's non-retryable faults are generation faults and are
        reported.
        """
        self._terminal_fault_observer = observer

    # region internal helpers

    def _next_sequence(self) -> int:
        self._sequence_counter += 1
        return self._sequence_counter

    def _tracked_by_id(self, job_id: GenerationID | None) -> TrackedJob | None:
        if job_id is None:
            return None
        return self._jobs.get(job_id)

    def _tracked_for(self, job: ImageGenerateJobPopResponse) -> TrackedJob | None:
        return self._tracked_by_id(job.id_)

    def _set_stage(self, tracked: TrackedJob, new_stage: JobStage, *, reopening_from_submit: bool = False) -> bool:
        """Move a job to a new stage, validating the transition.

        Args:
            tracked: The job to move.
            new_stage: The stage to move it into.
            reopening_from_submit: Permit the one transition the table deliberately withholds, a job at rest
                in ``PENDING_SUBMIT`` returning to the safety tail. Only :meth:`readopt_post_inference_result`
                passes this, and only for a job whose delivery has not begun; every other caller must keep
                ``PENDING_SUBMIT`` terminal so a stale result cannot resurrect a settled job.

        Returns:
            True if the transition was applied, False if it was illegal (and logged).
        """
        if tracked.stage == new_stage:
            return True
        allowed = _ALLOWED_TRANSITIONS[tracked.stage]
        if reopening_from_submit and tracked.stage == JobStage.PENDING_SUBMIT:
            allowed = frozenset({JobStage.PENDING_SAFETY_CHECK})
        if new_stage not in allowed:
            logger.error(
                f"Illegal job stage transition for job {tracked.job_id}: "
                f"{tracked.stage.name} -> {new_stage.name}. Transition refused.",
            )
            return False
        old_stage = tracked.stage
        if old_stage == JobStage.SAFETY_CHECKING:
            tracked.safety_cpu_requested = False
        tracked.stage = new_stage
        tracked.stage_sequence = self._next_sequence()
        now = time.time()
        tracked.stage_timestamps.setdefault(new_stage.name, now)
        tracked.current_stage_since = now
        self._sync_chain_with_stage(tracked, old_stage, new_stage)
        return True

    def _advance_chain(self, tracked: TrackedJob, progress: GENERATION_PROGRESS) -> None:
        """Advance a job's chain context from a generation-progress observation, tolerating refusals.

        A refusal means the chain's routing plan and the worker's queue bookkeeping disagree (e.g. a
        recovery path re-entered a stage the chain considers finished); the queue bookkeeping remains
        authoritative, so the disagreement is logged rather than raised.
        """
        context = tracked.chain_context
        if context is None:
            return
        try:
            context.advance_for_progress(progress)
        except ChainConsistencyError as e:
            logger.warning(f"Chain state for job {tracked.job_id} refused progress {progress}: {e}")

    def _sync_chain_with_stage(self, tracked: TrackedJob, old_stage: JobStage, new_stage: JobStage) -> None:
        """Mirror a queue-stage transition into the job's chain context.

        The chain is the descriptive routing plan; :class:`JobStage` (queue membership) remains the
        executor of record. Milestone progress values are derived from the transition: entering a working
        stage marks its node executing, and entering the next queue marks the preceding node's completion
        milestone. Fault paths that jump to ``PENDING_SUBMIT`` are recognized by the safety node not being
        mid-execution, leaving the chain to record only the stages that genuinely ran.
        """
        if tracked.chain_context is None:
            return
        snapshot = tracked.chain_context.snapshot()

        if new_stage == JobStage.INFERENCE_IN_PROGRESS:
            self._advance_chain(tracked, GENERATION_PROGRESS.GENERATING)
            return

        if new_stage == JobStage.PENDING_POST_PROCESSING and old_stage != JobStage.POST_PROCESSING:
            self._advance_chain(tracked, GENERATION_PROGRESS.GENERATION_COMPLETE)
            return

        if new_stage == JobStage.POST_PROCESSING:
            self._advance_chain(tracked, GENERATION_PROGRESS.POST_PROCESSING)
            return

        if new_stage == JobStage.PENDING_STRIP:
            # Background strip is the last post-processing transform. Coming straight from generation
            # (a strip-only job) the generate node has not been closed yet; coming from the post-processing
            # lane the post-processing node is already executing.
            if old_stage in (JobStage.INFERENCE_IN_PROGRESS, JobStage.DISAGGREGATION_DECODING):
                self._advance_chain(tracked, GENERATION_PROGRESS.GENERATION_COMPLETE)
            self._advance_chain(tracked, GENERATION_PROGRESS.POST_PROCESSING)
            return

        if new_stage == JobStage.PENDING_SAFETY_CHECK and old_stage in (
            JobStage.PENDING_STRIP,
            # A strip result adopted after the job had already been written off comes back from
            # PENDING_SUBMIT with the post-processing node still executing, so it closes the same node the
            # in-stage result would have.
            JobStage.PENDING_SUBMIT,
        ):
            self._advance_chain(tracked, GENERATION_PROGRESS.POST_PROCESSING_COMPLETE)
            return

        if new_stage == JobStage.PENDING_SAFETY_CHECK and old_stage == JobStage.PENDING_ANNOTATION:
            # A return_control_map job's deliverable was produced by the annotation lane in place of a
            # generation, so mark the generate node run-and-complete before entering safety.
            self._advance_chain(tracked, GENERATION_PROGRESS.GENERATING)
            self._advance_chain(tracked, GENERATION_PROGRESS.GENERATION_COMPLETE)
            return

        if new_stage == JobStage.PENDING_SAFETY_CHECK:
            self._advance_chain(tracked, GENERATION_PROGRESS.GENERATION_COMPLETE)
            if snapshot.get(POST_PROCESS_STAGE_NAME) == CHAIN_NODE_STATE.EXECUTING:
                self._advance_chain(tracked, GENERATION_PROGRESS.POST_PROCESSING_COMPLETE)
            return

        if new_stage == JobStage.SAFETY_CHECKING:
            self._advance_chain(tracked, GENERATION_PROGRESS.SAFETY_CHECKING)
            return

        if (
            new_stage == JobStage.PENDING_SUBMIT
            and snapshot.get(SAFETY_CHECK_STAGE_NAME) == CHAIN_NODE_STATE.EXECUTING
        ):
            self._advance_chain(tracked, GENERATION_PROGRESS.SAFETY_CHECK_COMPLETE)
            return

    def _register(
        self,
        *,
        job_id: GenerationID,
        sdk_api_job_info: ImageGenerateJobPopResponse,
        stage: JobStage,
        job_info: HordeJobInfo | None,
        time_popped: float | None,
    ) -> TrackedJob:
        """Register a new tracked job, replacing (with a warning) any entry with the same ID."""
        existing = self._jobs.get(job_id)
        if existing is not None:
            logger.warning(
                f"Job {job_id} is already tracked (stage {existing.stage.name}); replacing the old entry. "
                "This can happen when a canned scenario recycles job IDs.",
            )
            del self._jobs[job_id]

        # A chain context is only meaningful when the job enters at the start of its routing plan; a job
        # re-registered mid-flow (orphan recovery) would have to fake the stages it never traversed here.
        chain_context: ChainExecutionContext | None = None
        if stage == JobStage.PENDING_INFERENCE:
            chain_context = ChainExecutionContext(
                image_generation_flow(
                    post_processing=bool(sdk_api_job_info.payload.post_processing),
                    safety_check=True,
                ),
            )

        tracked = TrackedJob(
            job_id=job_id,
            sdk_api_job_info=sdk_api_job_info,
            stage=stage,
            job_info=job_info,
            time_popped=time_popped,
            pop_order=self._next_sequence(),
            stage_sequence=self._next_sequence(),
            chain_context=chain_context,
        )
        now = time.time()
        tracked.stage_timestamps[stage.name] = now
        tracked.current_stage_since = now
        self._jobs[job_id] = tracked
        return tracked

    def _jobs_in_stage(self, *stages: JobStage) -> list[TrackedJob]:
        """Return tracked jobs in the given stage(s), in stage-entry (FIFO) order."""
        return sorted(
            (t for t in self._jobs.values() if t.stage in stages),
            key=lambda t: t.stage_sequence,
        )

    # endregion

    # region read-only views

    def get_tracked_job(self, job_id: GenerationID) -> TrackedJob | None:
        """Return the TrackedJob for an ID, or None if it is not tracked."""
        return self._tracked_by_id(job_id)

    def get_stage(self, job_id: GenerationID) -> JobStage | None:
        """Return the current stage of a job, or None if it is not tracked."""
        tracked = self._tracked_by_id(job_id)
        return tracked.stage if tracked is not None else None

    def retry_granted_by_recovery(self, job_id: GenerationID) -> bool:
        """Return whether a save-our-ship pool rebuild granted this job a retry it has not yet been able to run."""
        tracked = self._tracked_by_id(job_id)
        return tracked is not None and tracked.retry_granted_by_recovery

    def was_faulted_by_scheduling_recovery(self, job_id: GenerationID) -> bool:
        """Return whether this job's terminal fault was issued by a scheduling-recovery action (give-up)."""
        tracked = self._tracked_by_id(job_id)
        return tracked is not None and tracked.fault_origin is JobFaultOrigin.SCHEDULING_RECOVERY

    def was_faulted_by_non_generation_action(self, job_id: GenerationID) -> bool:
        """Return whether this job's terminal fault came from an action other than the generation flow.

        True for a scheduling-recovery give-up, an auxiliary-prefetch failure, a malformed-pop rejection, and a
        remote-submit fault: none is a verdict on generating the work, so the submit path excludes all of them
        from the consecutive-failure pop pause.
        """
        tracked = self._tracked_by_id(job_id)
        return tracked is not None and tracked.fault_origin in (
            JobFaultOrigin.SCHEDULING_RECOVERY,
            JobFaultOrigin.AUX_PREFETCH,
            JobFaultOrigin.MALFORMED_POP,
            JobFaultOrigin.REMOTE_SUBMIT,
        )

    def note_remote_submit_fault(self, job_id: GenerationID) -> None:
        """Tag a job's terminal fault as imposed by the remote submit endpoint.

        Read back through :meth:`was_faulted_by_non_generation_action`, this keeps a delivery failure the worker
        cannot influence (a stalled endpoint, a server "too slow" force-fault, or a lapsed pop deadline) out of
        the consecutive-failure pop pause. Idempotent; a no-op for a job the tracker no longer holds.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is not None:
            tracked.fault_origin = JobFaultOrigin.REMOTE_SUBMIT

    def tracked_jobs(self) -> tuple[TrackedJob, ...]:
        """Return active tracked jobs in lifecycle order for read-only observers."""
        return tuple(sorted(self._jobs.values(), key=lambda tracked: (tracked.stage_sequence, tracked.pop_order)))

    def stage_age_summary(self, *, now: float | None = None) -> dict[JobStage, tuple[int, float]]:
        """Return per-stage ``(count, oldest_age_seconds)`` for every non-empty stage.

        The age is measured from :attr:`TrackedJob.current_stage_since` (the latest entry into the stage),
        so a job that genuinely sits in a stage shows a growing age while normal throughput stays near
        zero. Surfaced in the periodic status dump so a downstream stall (e.g. jobs aging in
        ``SAFETY_CHECKING`` while inference keeps finishing) is visible at a glance instead of having to be
        reconstructed from raw counts after the fact.
        """
        reference = time.time() if now is None else now
        summary: dict[JobStage, tuple[int, float]] = {}
        for tracked in self._jobs.values():
            if tracked.stage == JobStage.DETACHED:
                continue
            age = max(0.0, reference - tracked.current_stage_since) if tracked.current_stage_since else 0.0
            count, oldest = summary.get(tracked.stage, (0, 0.0))
            summary[tracked.stage] = (count + 1, max(oldest, age))
        return summary

    @property
    def jobs_lookup(self) -> dict[ImageGenerateJobPopResponse, HordeJobInfo]:
        """Return a mapping of pop responses to job info for all tracked jobs that carry job info."""
        return {t.sdk_api_job_info: t.job_info for t in self._jobs.values() if t.job_info is not None}

    @property
    def jobs_in_progress(self) -> tuple[ImageGenerateJobPopResponse, ...]:
        """Return the pop responses for jobs currently being inferred."""
        return tuple(t.sdk_api_job_info for t in self._jobs_in_stage(JobStage.INFERENCE_IN_PROGRESS))

    @property
    def jobs_disaggregation_decoding(self) -> tuple[ImageGenerateJobPopResponse, ...]:
        """Return the pop responses for disaggregated jobs whose latent is being decoded on the VAE lane.

        Deliberately separate from :attr:`jobs_in_progress`, which sizes the inference concurrency cap and so
        must exclude a job that has already released its sampler. A caller asking whether any accepted work is
        still in flight (rather than how many samplers are busy) has to count this stage too: the decode owns
        the job's only copy of its images, so a lane torn down here loses them.
        """
        return tuple(t.sdk_api_job_info for t in self._jobs_in_stage(JobStage.DISAGGREGATION_DECODING))

    @property
    def job_faults(self) -> dict[GenerationID, list[GenMetadataEntry]]:
        """Return a copy of the job faults dictionary."""
        return {k: list(v) for k, v in self._job_faults.items()}

    @property
    def jobs_pending_safety_check(self) -> tuple[HordeJobInfo, ...]:
        """Return the `HordeJobInfo` objects for jobs pending safety check."""
        return tuple(t.job_info for t in self._jobs_in_stage(JobStage.PENDING_SAFETY_CHECK) if t.job_info is not None)

    @property
    def jobs_being_safety_checked(self) -> tuple[HordeJobInfo, ...]:
        """Return the `HordeJobInfo` objects for jobs currently being safety checked."""
        return tuple(t.job_info for t in self._jobs_in_stage(JobStage.SAFETY_CHECKING) if t.job_info is not None)

    @property
    def jobs_pending_post_processing(self) -> tuple[HordeJobInfo, ...]:
        """Return the `HordeJobInfo` objects for jobs pending the dedicated post-processing lane."""
        return tuple(
            t.job_info for t in self._jobs_in_stage(JobStage.PENDING_POST_PROCESSING) if t.job_info is not None
        )

    @property
    def jobs_being_post_processed(self) -> tuple[HordeJobInfo, ...]:
        """Return the `HordeJobInfo` objects for jobs currently being post-processed."""
        return tuple(t.job_info for t in self._jobs_in_stage(JobStage.POST_PROCESSING) if t.job_info is not None)

    @property
    def safety_backlog_depth(self) -> int:
        """How many jobs are waiting for or undergoing a safety check."""
        return len(self.jobs_pending_safety_check) + len(self.jobs_being_safety_checked)

    @property
    def post_processing_backlog_depth(self) -> int:
        """How many jobs are waiting for or on the dedicated post-processing lane."""
        return len(self.jobs_pending_post_processing) + len(self.jobs_being_post_processed)

    def job_awaits_post_processing(self, job_id: str) -> bool:
        """Whether a job is waiting for or on the dedicated post-processing lane.

        The restore evidence for a lane pause booked for that job's chain: the paused lane's context and the
        chain do not fit together on a card the arbiter had to clear, and the pause is owed back once the chain
        has left the lane, which is when the job leaves these two stages.
        """
        return any(
            str(job_info.sdk_api_job_info.id_) == job_id
            for job_info in (*self.jobs_pending_post_processing, *self.jobs_being_post_processed)
        )

    @property
    def jobs_pending_submit(self) -> tuple[HordeJobInfo, ...]:
        """Return the `HordeJobInfo` objects for jobs pending submit."""
        return tuple(t.job_info for t in self._jobs_in_stage(JobStage.PENDING_SUBMIT) if t.job_info is not None)

    @property
    def image_jobs_undispatched(self) -> int:
        """Count queued images without running inference, text or other workloads."""
        return sum(t.stage is JobStage.PENDING_INFERENCE and t.time_popped is not None for t in self._jobs.values())

    @property
    def jobs_pending_inference(self) -> tuple[ImageGenerateJobPopResponse, ...]:
        """Return the pop responses for queued jobs, in pop order.

        This intentionally includes jobs whose inference is in progress; a job
        leaves this view only when its result (or fault) arrives. Queue-size
        accounting and scheduling look-ahead rely on this.
        """
        queued = [
            t
            for t in self._jobs.values()
            if t.stage in (JobStage.PENDING_INFERENCE, JobStage.INFERENCE_IN_PROGRESS) and t.time_popped is not None
        ]
        queued.sort(key=lambda t: t.pop_order)
        return tuple(t.sdk_api_job_info for t in queued)

    @property
    def jobs_pending_annotation(self) -> tuple[TrackedJob, ...]:
        """Return tracked jobs parked in ``PENDING_ANNOTATION``, in stage-entry (FIFO) order.

        Returns the ``TrackedJob`` records (not pop responses) because the annotation orchestration reads
        the control type, the owning lane process, and the stage-entry time directly off them.
        """
        return tuple(self._jobs_in_stage(JobStage.PENDING_ANNOTATION))

    def move_to_pending_annotation(self, job_id: GenerationID, *, process_id: int) -> bool:
        """Park a pending-inference job in ``PENDING_ANNOTATION``, owned by ``process_id``.

        Latches :attr:`TrackedJob.annotation_attempted` first so the job can never be re-parked once it has
        been offered to the lane, regardless of how the annotation resolves. Only a job currently in
        ``PENDING_INFERENCE`` can be parked; any other stage returns False and is left untouched.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.PENDING_INFERENCE:
            return False
        tracked.annotation_attempted = True
        tracked.annotation_process_id = process_id
        return self._set_stage(tracked, JobStage.PENDING_ANNOTATION)

    def resolve_annotation(self, job_id: GenerationID, control_map_bytes: bytes | None) -> bool:
        """Release a parked job back to ``PENDING_INFERENCE``, carrying the derived control map or None.

        ``control_map_bytes`` is the annotated map on success, or None for every fallthrough (annotation
        fault, age-out, or lane death), in which case the job re-enters inference with no premade map and
        hordelib runs the annotation in-graph. A job not currently parked returns False (a late or
        duplicate result is a no-op).
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.PENDING_ANNOTATION:
            return False
        tracked.premade_control_map_bytes = control_map_bytes
        tracked.annotation_process_id = None
        return self._set_stage(tracked, JobStage.PENDING_INFERENCE)

    def route_annotation_deliverable_to_safety(self, job_id: GenerationID, control_map_bytes: bytes) -> bool:
        """Route a ``return_control_map`` job's derived control map into safety in place of inference.

        For a job whose requested output *is* the control map, the annotation is the deliverable: the map
        becomes the job's single image result and the job moves straight to the safety stage (the same
        post-generation path a monolithic completion takes), never touching an inference process. A job not
        currently parked, or one carrying no job info, returns False (a late or duplicate result is a no-op).
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.PENDING_ANNOTATION or tracked.job_info is None:
            return False
        tracked.annotation_process_id = None
        tracked.job_info.job_image_results = [HordeImageResult(image_bytes=control_map_bytes)]
        tracked.job_info.state = GENERATION_STATE.ok
        routed = self._set_stage(tracked, JobStage.PENDING_SAFETY_CHECK)
        if routed:
            # The annotation result is this job's generation-stage output. Keep terminal-progress accounting
            # equivalent to the inference-result route it intentionally bypasses; otherwise mixed queues can
            # drain every tracked job while completion-based liveness and harness consumers wait forever.
            self._total_num_completed_jobs += 1
        return routed

    @property
    def jobs_pending_strip(self) -> tuple[TrackedJob, ...]:
        """Return tracked jobs in the ``PENDING_STRIP`` stage, in stage-entry (FIFO) order.

        Returns the ``TrackedJob`` records because the strip orchestration reads the images to strip, the
        owning lane process, and the stage-entry time directly off them.
        """
        return tuple(self._jobs_in_stage(JobStage.PENDING_STRIP))

    async def queue_for_strip(self, job_info: HordeJobInfo, *, from_post_processing: bool) -> bool:
        """Move a job into the ``PENDING_STRIP`` stage for its background-removal pass on the utilities lane.

        ``from_post_processing`` is True when the job already ran upscale/face-fix on the post-processing
        lane (its inference-success bookkeeping was recorded then); False for a strip-only job coming
        straight from inference, which records that bookkeeping here exactly as :meth:`queue_for_safety`
        does. Returns whether the job entered the stage.
        """
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            logger.error(
                f"Job {job_info.sdk_api_job_info.id_} is not tracked; cannot queue it for background strip",
            )
            return False
        if not self._set_stage(tracked, JobStage.PENDING_STRIP):
            logger.warning(
                f"Refusing to queue job {job_info.sdk_api_job_info.id_} for background strip from stage "
                f"{tracked.stage.name}; keeping its existing result.",
            )
            return False
        tracked.job_info = job_info
        tracked.strip_process_id = None
        tracked.strip_dispatched_at = None
        tracked.strip_head_since = None
        tracked.strip_dispatch_attempts = 0
        if from_post_processing:
            self._total_num_post_processing_progress += 1
        else:
            self.record_model_inference_success(
                job_info.sdk_api_job_info.model,
                device_index=tracked.last_dispatched_device_index,
            )
            self.note_card_inference_result(tracked.last_dispatched_device_index)
        return True

    def mark_strip_dispatched(self, job_id: GenerationID, *, process_id: int) -> None:
        """Record that a parked strip job's pass was dispatched to image-utilities process ``process_id``.

        Stamps the dispatch time, which is what the strip execution budget is measured against, and counts
        the attempt so repeated re-dispatch after lane replacements is bounded.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is not None and tracked.stage == JobStage.PENDING_STRIP:
            tracked.strip_process_id = process_id
            tracked.strip_dispatched_at = time.time()
            tracked.strip_head_since = None
            tracked.strip_dispatch_attempts += 1

    def requeue_strip_for_dispatch(self, job_id: GenerationID) -> bool:
        """Hand a dispatched strip back to the queue so a replacement lane can run it.

        The lane a strip was dispatched to going away says nothing about the job: the images are still held
        and the pass is still runnable, so the job is re-armed for dispatch instead of being written off.
        The head-of-queue clock restarts once the job is at the head again, so the replacement lane's start is
        not charged with the time already spent on the lost one.

        Returns:
            True if the job was re-armed, False if it is not a dispatched strip job.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.PENDING_STRIP or tracked.strip_process_id is None:
            return False
        tracked.strip_process_id = None
        tracked.strip_dispatched_at = None
        tracked.strip_head_since = None
        return True

    @property
    def job_pop_timestamps(self) -> dict[ImageGenerateJobPopResponse, float]:
        """Return a mapping of pop responses to the time they were popped."""
        return {t.sdk_api_job_info: t.time_popped for t in self._jobs.values() if t.time_popped is not None}

    @property
    def num_jobs_total(self) -> int:
        """Count accepted image work until finalization, including retries and submits in flight.

        Only DETACHED is a transient hand-off outside the queues. Every new durable stage holds a drain.
        """
        return sum(t.stage is not JobStage.DETACHED for t in self._jobs.values())

    def shutdown_fault_candidates(self) -> tuple[TrackedJob, ...]:
        """Snapshot queued work still awaiting a result, preserving any pending submit outcome."""
        return tuple(t for t in self.tracked_jobs() if t.stage not in (JobStage.DETACHED, JobStage.PENDING_SUBMIT))

    def fault_for_shutdown(self, tracked: TrackedJob) -> None:
        """Fault a stuck generation once, even if it advanced while the backstop took its snapshot."""
        if self._tracked_by_id(tracked.job_id) is not tracked or tracked.stage in (
            JobStage.DETACHED,
            JobStage.PENDING_SUBMIT,
        ):
            return
        if tracked.stage in (
            JobStage.PENDING_INFERENCE,
            JobStage.PENDING_ANNOTATION,
            JobStage.INFERENCE_IN_PROGRESS,
            JobStage.DISAGGREGATION_DECODING,
        ):
            self.handle_job_fault_now(tracked.sdk_api_job_info, retryable=False)
        elif tracked.job_info is not None:
            # Once images arrive the dispatcher already counts inference completion.
            self._fault_post_inference_job_now(tracked.job_info, reason="shutdown grace expired")

    @property
    def current_queue_size(self) -> int:
        """Return the current size of the inference queue (including jobs being inferred)."""
        return sum(
            1
            for t in self._jobs.values()
            if t.stage in (JobStage.PENDING_INFERENCE, JobStage.INFERENCE_IN_PROGRESS) and t.time_popped is not None
        )

    @property
    def total_num_completed_jobs(self) -> int:
        """Return the total number of completed jobs recorded this session."""
        return self._total_num_completed_jobs

    @property
    def total_num_successful_submits(self) -> int:
        """Return how many jobs with an unfaulted generation were finalized through the submit path this session.

        End-to-end completions only: a job counts once it has cleared every stage, safety included, and its
        submit has finished. Unlike :attr:`total_num_completed_jobs`, which rises on every inference result
        and every terminal fault, a stall anywhere downstream of the sampler cannot raise it.
        """
        return self._total_num_successful_submits

    @property
    def total_num_inference_starts(self) -> int:
        """Return the total number of inference attempts dispatched this session."""
        return self._total_num_inference_starts

    @property
    def total_num_post_processing_progress(self) -> int:
        """Return the total number of post-processing drain transitions this session."""
        return self._total_num_post_processing_progress

    @property
    def num_jobs_faulted(self) -> int:
        """Return the total number of faulted jobs recorded this session."""
        return self._num_jobs_faulted

    def snapshot(self) -> JobTrackerSnapshot:
        """Return an immutable snapshot view of current job state."""
        return JobTrackerSnapshot(
            jobs_lookup=self.jobs_lookup,
            jobs_in_progress=self.jobs_in_progress,
            job_faults=self.job_faults,
            jobs_pending_safety_check=self.jobs_pending_safety_check,
            jobs_being_safety_checked=self.jobs_being_safety_checked,
            jobs_pending_post_processing=self.jobs_pending_post_processing,
            jobs_being_post_processed=self.jobs_being_post_processed,
            jobs_pending_submit=self.jobs_pending_submit,
            jobs_pending_inference=self.jobs_pending_inference,
            job_pop_timestamps=self.job_pop_timestamps,
            num_jobs_faulted=self._num_jobs_faulted,
            total_num_completed_jobs=self._total_num_completed_jobs,
            total_num_inference_starts=self._total_num_inference_starts,
            total_num_post_processing_progress=self._total_num_post_processing_progress,
            max_pending_megapixelsteps=self._max_pending_megapixelsteps,
            triggered_max_pending_megapixelsteps=self._triggered_max_pending_megapixelsteps_flag,
            triggered_max_pending_megapixelsteps_time=self._triggered_max_pending_megapixelsteps_time_value,
            last_job_submitted_time=self._last_job_submitted_time,
        )

    # endregion

    # region megapixelstep throttling state

    def set_performance_mode_thresholds(
        self,
        max_pending_megapixelsteps: int,
        card_budgets: Mapping[int, int] | None = None,
    ) -> None:
        """Set the megapixelstep intake budget, worker-wide and per card.

        Args:
            max_pending_megapixelsteps: The worker-wide budget. With a card plan it is the sum of the cards'
                budgets.
            card_budgets: Each card's own budget, keyed by device index. None or empty when the worker
                does not have a card plan.
        """
        self._max_pending_megapixelsteps = max_pending_megapixelsteps
        self._card_megapixelstep_budgets = dict(card_budgets or {})

    @property
    def card_megapixelstep_budgets(self) -> Mapping[int, int]:
        """Each card's megapixelstep intake budget, keyed by device index. Empty without a card plan."""
        return self._card_megapixelstep_budgets

    def dispatched_device_index(self, job: ImageGenerateJobPopResponse) -> int | None:
        """Return the card of the job's last dispatch, or None before a dispatch and on a host with one card."""
        tracked = self._tracked_for(job)
        return tracked.last_dispatched_device_index if tracked is not None else None

    def reset_megapixelstep_trigger(self) -> None:
        """Reset the megapixelstep trigger."""
        self._triggered_max_pending_megapixelsteps_flag = False

    def should_wait_for_pending_megapixelsteps(self) -> bool:
        """Return whether the system should wait based on the currently pending megapixelsteps."""
        pending_megapixelsteps = self.get_pending_megapixelsteps()
        return JobQueueAnalyzer.should_wait_for_pending_megapixelsteps(
            pending_megapixelsteps,
            self._max_pending_megapixelsteps,
        )

    def get_pending_megapixelsteps(self) -> int:
        """Return the number of pending megapixelsteps."""
        return JobQueueAnalyzer.calculate_pending_job_magnitude(
            self.jobs_pending_inference,
            len(self.jobs_pending_submit),
        )

    @property
    def _triggered_max_pending_megapixelsteps(self) -> bool:
        return self._triggered_max_pending_megapixelsteps_flag

    @_triggered_max_pending_megapixelsteps.setter
    def _triggered_max_pending_megapixelsteps(self, value: bool) -> None:
        self._triggered_max_pending_megapixelsteps_flag = value

    @property
    def _triggered_max_pending_megapixelsteps_time(self) -> float:
        return self._triggered_max_pending_megapixelsteps_time_value

    @_triggered_max_pending_megapixelsteps_time.setter
    def _triggered_max_pending_megapixelsteps_time(self, value: float) -> None:
        self._triggered_max_pending_megapixelsteps_time_value = value

    # endregion

    # region lifecycle mutations

    async def record_popped_job(
        self,
        job_pop_response: ImageGenerateJobPopResponse,
        time_popped: float | None = None,
    ) -> HordeJobInfo:
        """Record a popped job and return its corresponding HordeJobInfo.

        Raises:
            ValueError: If the pop response has no generation ID.
        """
        if job_pop_response.id_ is None:
            raise ValueError("Cannot track a popped job without a generation ID")

        stamp = time.time() if time_popped is None else time_popped
        job_info = HordeJobInfo(
            sdk_api_job_info=job_pop_response,
            state=None,
            time_popped=stamp,
        )
        self._register(
            job_id=job_pop_response.id_,
            sdk_api_job_info=job_pop_response,
            stage=JobStage.PENDING_INFERENCE,
            job_info=job_info,
            time_popped=stamp,
        )
        self._job_faults.setdefault(job_pop_response.id_, [])
        return job_info

    def _stamp_dispatch_conditions(
        self,
        tracked: TrackedJob,
        *,
        whole_card: bool,
        process_age_seconds: float | None,
    ) -> None:
        """Record the worker conditions this job is dispatched into, for per-job cost attribution.

        Read at finalize time by the run-metrics aggregator, which exports them alongside the job's
        measured seconds so an analysis can control for what else the worker was doing. Written on every
        dispatch, so a re-dispatched job describes the attempt that actually ran.
        """
        tracked.queue_depth_at_dispatch = sum(
            1
            for other in self._jobs.values()
            if other is not tracked and other.stage in (JobStage.PENDING_INFERENCE, JobStage.INFERENCE_IN_PROGRESS)
        )
        tracked.post_processing_depth_at_dispatch = sum(
            1
            for other in self._jobs.values()
            if other is not tracked and other.stage in (JobStage.PENDING_POST_PROCESSING, JobStage.POST_PROCESSING)
        )
        tracked.served_whole_card = whole_card
        tracked.serving_process_age_seconds = process_age_seconds

    async def mark_inference_started(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        device_index: int | None = None,
        whole_card: bool = False,
        process_age_seconds: float | None = None,
    ) -> None:
        """Mark a job as started for inference, recording the card it was dispatched to.

        Args:
            job: The job entering inference.
            device_index: The card it was dispatched to (multi-GPU), or None on a single-GPU host. Stored so
                its over-budget fault streak (and the success that clears it) is keyed to that card.
            whole_card: Whether a whole-card exclusive residency for this job's model was held on that card
                at dispatch.
            process_age_seconds: How long the serving inference process had been alive at dispatch, or None
                when the dispatch site attributes no process.
        """
        tracked = self._tracked_for(job)
        if tracked is None:
            if job.id_ is None:
                logger.error("Cannot mark a job without a generation ID as in progress")
                return
            self._total_num_inference_starts += 1
            logger.debug(f"Job {job.id_} was not tracked when inference started; registering it now")
            self._register(
                job_id=job.id_,
                sdk_api_job_info=job,
                stage=JobStage.INFERENCE_IN_PROGRESS,
                job_info=None,
                time_popped=None,
            )
            new_tracked = self._tracked_for(job)
            if new_tracked is not None:
                new_tracked.last_dispatched_device_index = device_index
                if new_tracked.admitted_exclusive and device_index is not None:
                    new_tracked.admitted_exclusive_device_index = device_index
                self._stamp_dispatch_conditions(
                    new_tracked,
                    whole_card=whole_card,
                    process_age_seconds=process_age_seconds,
                )
            return
        if tracked.stage != JobStage.INFERENCE_IN_PROGRESS:
            self._total_num_inference_starts += 1
        tracked.last_dispatched_device_index = device_index
        self._stamp_dispatch_conditions(tracked, whole_card=whole_card, process_age_seconds=process_age_seconds)
        if tracked.admitted_exclusive and device_index is not None:
            tracked.admitted_exclusive_device_index = device_index
        # The job took its dispatch opportunity, so a recovery-granted retry is no longer awaiting one: a
        # later give-up may treat it as an ordinary job.
        tracked.retry_granted_by_recovery = False
        self._set_stage(tracked, JobStage.INFERENCE_IN_PROGRESS)

    async def release_in_progress(self, job: ImageGenerateJobPopResponse) -> bool:
        """Release a job from the in-progress state back to pending inference.

        A job that was marked in progress without ever being formally popped
        (no pop timestamp) has nothing to return to, so releasing it forgets
        it entirely.
        """
        tracked = self._tracked_for(job)
        if tracked is None or tracked.stage != JobStage.INFERENCE_IN_PROGRESS:
            return False
        if tracked.time_popped is None:
            del self._jobs[tracked.job_id]
            return True
        return self._set_stage(tracked, JobStage.PENDING_INFERENCE)

    def mark_disaggregation_decoding(self, job: ImageGenerateJobPopResponse) -> bool:
        """Move a disaggregated job from inference to the decoding stage, freeing its sampler slot.

        Called the instant the sampler returns its latent (``SampleSliceResult``): the job leaves the
        inference concurrency cap (``jobs_in_progress`` counts only ``INFERENCE_IN_PROGRESS``) so the freed
        sampler is schedulable again, while the job stays tracked and in-flight through the image lane's
        decode. Returns False if the job is not currently in ``INFERENCE_IN_PROGRESS``.
        """
        tracked = self._tracked_for(job)
        if tracked is None or tracked.stage != JobStage.INFERENCE_IN_PROGRESS:
            return False
        return self._set_stage(tracked, JobStage.DISAGGREGATION_DECODING)

    def requeue_disaggregated_for_monolithic(self, job: ImageGenerateJobPopResponse) -> bool:
        """Return an in-flight disaggregated job to ``PENDING_INFERENCE`` for a monolithic re-dispatch.

        Called when the disaggregation orchestrator re-routes a job whose stage kept failing resource-class
        (device out-of-memory) past the defer window: the job is still owned/tracked (its sampler pin already
        released) and must run whole instead. Latches :attr:`TrackedJob.disaggregation_declined` so the
        scheduler's eligibility predicate keeps it monolithic on the re-claim, then moves it back to the
        pending-inference queue. Valid only from ``INFERENCE_IN_PROGRESS`` or ``DISAGGREGATION_DECODING``, and
        only for a formally popped job (one with a queue position to return to); returns False otherwise.
        """
        tracked = self._tracked_for(job)
        if tracked is None:
            return False
        if tracked.stage not in (JobStage.INFERENCE_IN_PROGRESS, JobStage.DISAGGREGATION_DECODING):
            return False
        if tracked.time_popped is None:
            return False
        tracked.disaggregation_declined = True
        return self._set_stage(tracked, JobStage.PENDING_INFERENCE)

    def is_disaggregation_declined(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether this job was re-routed out of the disaggregated pipeline to run monolithically (a peek)."""
        tracked = self._tracked_for(job)
        return tracked is not None and tracked.disaggregation_declined

    async def drop_pending_inference(self, job: ImageGenerateJobPopResponse) -> bool:
        """Drop a job from the pending inference queue (it remains tracked, detached)."""
        tracked = self._tracked_for(job)
        if tracked is None or tracked.stage != JobStage.PENDING_INFERENCE:
            return False
        return self._set_stage(tracked, JobStage.DETACHED)

    async def drop_pending_inference_by_id(self, job_id: GenerationID) -> bool:
        """Drop a job from the pending inference queue by its ID (it remains tracked, detached)."""
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.PENDING_INFERENCE:
            return False
        return self._set_stage(tracked, JobStage.DETACHED)

    async def queue_for_safety(self, job_info: HordeJobInfo) -> None:
        """Queue a job for safety checking."""
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            if job_info.sdk_api_job_info.id_ is None:
                logger.error("Refusing to queue a job without a generation ID for safety; it cannot be submitted")
                return
            logger.debug(
                f"Job {job_info.sdk_api_job_info.id_} was not tracked when queued for safety; registering it now",
            )
            self._register(
                job_id=job_info.sdk_api_job_info.id_,
                sdk_api_job_info=job_info.sdk_api_job_info,
                stage=JobStage.PENDING_SAFETY_CHECK,
                job_info=job_info,
                time_popped=None,
            )
            return
        # Validate the transition *before* adopting the new result. A stale or duplicate inference
        # result for a job that already reached the terminal PENDING_SUBMIT stage would otherwise
        # overwrite its safety-checked job_info with a fresh, pre-safety one (censored=None) while the
        # refused transition left the job in PENDING_SUBMIT, producing an un-submittable "poison" job
        # that wedges the submit loop. Only adopt the new job_info if the move is actually legal.
        if not self._set_stage(tracked, JobStage.PENDING_SAFETY_CHECK):
            logger.warning(
                f"Refusing to re-queue job {job_info.sdk_api_job_info.id_} for safety from stage "
                f"{tracked.stage.name}; keeping its existing result (likely a stale/duplicate result).",
            )
            return
        tracked.job_info = job_info
        # Inference produced a result on the card it ran on: this model can run there, so clear that card's
        # over-budget fault streak (None on a single-GPU host clears the worker-wide streak, as before).
        self.record_model_inference_success(
            job_info.sdk_api_job_info.model,
            device_index=tracked.last_dispatched_device_index,
        )
        # One inference result landed on this card; feed the per-card jobs/hr trend (keyed like the streak,
        # None on a single-GPU host). Counted on the result message so a per-card rate excludes crash faults.
        self.note_card_inference_result(tracked.last_dispatched_device_index)

    async def queue_for_post_processing(self, job_info: HordeJobInfo) -> None:
        """Queue an inference-complete job (that requested post-processing) for the post-processing lane.

        Inference genuinely produced these (raw) images, so the model-inference success bookkeeping is
        recorded here exactly as :meth:`queue_for_safety` does for the no-post-processing path; the job's
        move to the safety stage after post-processing (:meth:`queue_for_safety_post_processed`) therefore
        does not re-record it.
        """
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            if job_info.sdk_api_job_info.id_ is None:
                logger.error(
                    "Refusing to queue a job without a generation ID for post-processing; it cannot be submitted",
                )
                return
            logger.debug(
                f"Job {job_info.sdk_api_job_info.id_} was not tracked when queued for post-processing; "
                "registering it now",
            )
            self._register(
                job_id=job_info.sdk_api_job_info.id_,
                sdk_api_job_info=job_info.sdk_api_job_info,
                stage=JobStage.PENDING_POST_PROCESSING,
                job_info=job_info,
                time_popped=None,
            )
            return
        if not self._set_stage(tracked, JobStage.PENDING_POST_PROCESSING):
            logger.warning(
                f"Refusing to re-queue job {job_info.sdk_api_job_info.id_} for post-processing from stage "
                f"{tracked.stage.name}; keeping its existing result (likely a stale/duplicate result).",
            )
            return
        tracked.job_info = job_info
        tracked.post_process_process_id = None
        tracked.post_process_launch_identifier = None
        self.record_model_inference_success(
            job_info.sdk_api_job_info.model,
            device_index=tracked.last_dispatched_device_index,
        )
        self.note_card_inference_result(tracked.last_dispatched_device_index)

    async def queue_for_safety_post_processed(self, job_info: HordeJobInfo) -> None:
        """Move a post-processed job on to the safety stage, adopting its post-processed images.

        The inference-success bookkeeping was already recorded when the job entered post-processing, so
        (unlike :meth:`queue_for_safety`) this only validates the transition and adopts the new result.
        """
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            if job_info.sdk_api_job_info.id_ is None:
                logger.error("Refusing to queue a post-processed job without a generation ID for safety")
                return
            self._register(
                job_id=job_info.sdk_api_job_info.id_,
                sdk_api_job_info=job_info.sdk_api_job_info,
                stage=JobStage.PENDING_SAFETY_CHECK,
                job_info=job_info,
                time_popped=None,
            )
            return
        if not self._set_stage(tracked, JobStage.PENDING_SAFETY_CHECK):
            logger.warning(
                f"Refusing to move post-processed job {job_info.sdk_api_job_info.id_} to safety from stage "
                f"{tracked.stage.name}; keeping its existing result.",
            )
            return
        self._total_num_post_processing_progress += 1
        tracked.job_info = job_info
        tracked.post_process_process_id = None
        tracked.post_process_launch_identifier = None

    async def begin_post_processing(
        self,
        job_info: HordeJobInfo,
        *,
        process_id: int | None = None,
        process_launch_identifier: int | None = None,
    ) -> None:
        """Mark a job as sent to the post-processing process."""
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            logger.error(
                f"Job {job_info.sdk_api_job_info.id_} is not tracked; cannot begin its post-processing",
            )
            return
        if self._set_stage(tracked, JobStage.POST_PROCESSING):
            self._total_num_post_processing_progress += 1
            tracked.post_process_process_id = process_id
            tracked.post_process_launch_identifier = process_launch_identifier

    def is_current_post_processing_attempt(
        self,
        job_id: GenerationID,
        *,
        process_id: int,
        process_launch_identifier: int,
    ) -> bool:
        """Return whether ``process_id``/``process_launch_identifier`` owns this job's current PP attempt."""
        tracked = self._tracked_by_id(job_id)
        return (
            tracked is not None
            and tracked.stage == JobStage.POST_PROCESSING
            and tracked.post_process_process_id == process_id
            and tracked.post_process_launch_identifier == process_launch_identifier
        )

    async def abandon_pending_post_processing(self, job_info: HordeJobInfo) -> None:
        """Abandon a job from the pending post-processing state (it remains tracked, detached)."""
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None or tracked.stage != JobStage.PENDING_POST_PROCESSING:
            return
        self._set_stage(tracked, JobStage.DETACHED)

    async def requeue_one_being_post_processed(self, job_id: GenerationID) -> bool:
        """Move a single job from POST_PROCESSING back to PENDING_POST_PROCESSING for a fresh attempt.

        Used by the post-processing-orphan watchdog when a job's post-processing result was lost (the
        process was replaced, or a result message was dropped). Returns True if the job was in
        POST_PROCESSING and was requeued, False otherwise.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.POST_PROCESSING:
            return False
        requeued = self._set_stage(tracked, JobStage.PENDING_POST_PROCESSING)
        if requeued:
            self._total_num_post_processing_progress += 1
            tracked.post_process_process_id = None
            tracked.post_process_launch_identifier = None
        return requeued

    async def take_being_post_processed(self, job_id: GenerationID) -> HordeJobInfo | None:
        """Take a job that is currently being post-processed by its ID, detaching it."""
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.POST_PROCESSING:
            return None
        self._set_stage(tracked, JobStage.DETACHED)
        tracked.post_process_process_id = None
        tracked.post_process_launch_identifier = None
        return tracked.job_info

    async def queue_for_submit(self, job_info: HordeJobInfo) -> None:
        """Queue a job for submission."""
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            if job_info.sdk_api_job_info.id_ is None:
                logger.error("Refusing to queue a job without a generation ID for submit; it cannot be submitted")
                return
            logger.debug(
                f"Job {job_info.sdk_api_job_info.id_} was not tracked when queued for submit; registering it now",
            )
            self._register(
                job_id=job_info.sdk_api_job_info.id_,
                sdk_api_job_info=job_info.sdk_api_job_info,
                stage=JobStage.PENDING_SUBMIT,
                job_info=job_info,
                time_popped=None,
            )
            return
        # As in queue_for_safety: only adopt the new result if the transition is legal, so a refused
        # move can never leave the job carrying a mismatched job_info.
        if not self._set_stage(tracked, JobStage.PENDING_SUBMIT):
            logger.warning(
                f"Refusing to re-queue job {job_info.sdk_api_job_info.id_} for submit from stage "
                f"{tracked.stage.name}; keeping its existing result.",
            )
            return
        tracked.job_info = job_info

    async def fault_post_inference_job(self, job_info: HordeJobInfo, *, reason: str) -> None:
        """Fault a job after inference produced images, without submitting those images.

        Downstream worker-owned stages must either honor the advertised contract or report a no-image fault so
        the horde reissues the job. Inference completion was already counted when the raw images arrived, so
        this method only clears those images, records a diagnostic, and moves the tracked job to submit.
        """
        self._fault_post_inference_job_now(job_info, reason=reason)

    def _fault_post_inference_job_now(self, job_info: HordeJobInfo, *, reason: str) -> None:
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            logger.error(f"Job {job_info.sdk_api_job_info.id_} is not tracked; cannot fault it")
            return
        previous_stage = tracked.stage
        job_info.fault_job()
        tracked.job_info = job_info
        tracked.fault_reason = reason
        self._job_faults.setdefault(tracked.job_id, []).append(
            GenMetadataEntry(
                type=METADATA_TYPE.information,
                value=METADATA_VALUE.see_ref,
                ref=f"{_POST_INFERENCE_FAULT_REF_PREFIX}{reason}"[:255],
            ),
        )
        if not self._set_stage(tracked, JobStage.PENDING_SUBMIT):
            logger.warning(
                f"Refusing to fault post-inference job {job_info.sdk_api_job_info.id_} from stage "
                f"{tracked.stage.name}; keeping its existing state.",
            )
            return
        if previous_stage in (JobStage.PENDING_POST_PROCESSING, JobStage.POST_PROCESSING):
            self._total_num_post_processing_progress += 1

    def note_submit_in_flight(self, job_info: HordeJobInfo) -> None:
        """Latch that the submitter has taken this job, closing it to any further worker-side result.

        Called by the submit path the moment it commits to delivering a job's outcome, so a result that
        arrives from a stage the worker had already written off can tell the difference between a job still
        sitting at rest and one whose fate is being reported.
        """
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is not None:
            tracked.submit_in_flight = True

    async def readopt_post_inference_result(
        self,
        job_info: HordeJobInfo,
        *,
        job_image_results: list[HordeImageResult],
    ) -> bool:
        """Take back a post-inference fault when the work it wrote off completes after all.

        A worker-owned stage that stops waiting on a lane reports a no-image fault so the horde reissues the
        job, but the lane can still finish the pass afterwards. Finished images are worth more than a reissue
        request, so as long as the job is only resting at ``PENDING_SUBMIT`` (its delivery not yet begun) the
        result is adopted, the fault note it accrued is withdrawn, and the job re-enters the safety tail it
        would have taken. A job whose submit is already in flight, or that the tracker no longer holds, is
        past the point where its outcome can change.

        Returns:
            True if the job was re-opened with the adopted images, False if it is past the point of no return.
        """
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None or tracked.submit_in_flight or tracked.stage != JobStage.PENDING_SUBMIT:
            return False
        if not self._set_stage(tracked, JobStage.PENDING_SAFETY_CHECK, reopening_from_submit=True):
            return False
        faults = self._job_faults.get(tracked.job_id)
        if faults:
            self._job_faults[tracked.job_id] = [
                entry
                for entry in faults
                if entry.ref is None or not entry.ref.startswith(_POST_INFERENCE_FAULT_REF_PREFIX)
            ]
        tracked.fault_reason = None
        job_info.job_image_results = job_image_results
        job_info.state = GENERATION_STATE.ok
        tracked.job_info = job_info
        return True

    async def begin_safety_check(
        self,
        job_info: HordeJobInfo,
        *,
        evaluate_on_cpu: bool = False,
        process_id: int | None = None,
        process_launch_identifier: int | None = None,
    ) -> None:
        """Begin the safety check process for a job."""
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None:
            logger.error(
                f"Job {job_info.sdk_api_job_info.id_} is not tracked; cannot begin its safety check",
            )
            return
        if self._set_stage(tracked, JobStage.SAFETY_CHECKING):
            tracked.safety_process_id = process_id
            tracked.safety_launch_identifier = process_launch_identifier
            tracked.safety_cpu_requested = evaluate_on_cpu

    def safety_cpu_requested(self, job_id: GenerationID) -> bool:
        """Return whether the current safety attempt explicitly requested CPU evaluation."""
        tracked = self._tracked_by_id(job_id)
        return tracked is not None and tracked.stage == JobStage.SAFETY_CHECKING and tracked.safety_cpu_requested

    def is_current_safety_attempt(
        self,
        job_id: GenerationID,
        *,
        process_id: int,
        process_launch_identifier: int,
    ) -> bool:
        """Return whether ``process_id``/``process_launch_identifier`` owns this job's current safety attempt."""
        tracked = self._tracked_by_id(job_id)
        return (
            tracked is not None
            and tracked.stage == JobStage.SAFETY_CHECKING
            and tracked.safety_process_id == process_id
            and tracked.safety_launch_identifier == process_launch_identifier
        )

    async def abandon_pending_safety(self, job_info: HordeJobInfo) -> None:
        """Abandon a job from the pending safety check state (it remains tracked, detached)."""
        tracked = self._tracked_for(job_info.sdk_api_job_info)
        if tracked is None or tracked.stage != JobStage.PENDING_SAFETY_CHECK:
            return
        self._set_stage(tracked, JobStage.DETACHED)

    async def requeue_being_safety_checked(self) -> None:
        """Requeue all jobs that are currently being safety checked."""
        for tracked in self._jobs_in_stage(JobStage.SAFETY_CHECKING):
            if self._set_stage(tracked, JobStage.PENDING_SAFETY_CHECK):
                tracked.safety_process_id = None
                tracked.safety_launch_identifier = None

    async def requeue_one_being_safety_checked(self, job_id: GenerationID) -> bool:
        """Move a single job from SAFETY_CHECKING back to PENDING_SAFETY_CHECK, so it is re-evaluated.

        Used by the safety-orphan watchdog when a job's safety result was lost (the safety process was
        replaced, or a result message was dropped): the job is sent back to the front of the safety queue
        for a fresh check rather than being stranded in SAFETY_CHECKING forever. Its images are preserved
        so they are actually re-checked, not silently submitted unchecked. Returns True if the job was in
        SAFETY_CHECKING and was requeued, False otherwise.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.SAFETY_CHECKING:
            return False
        requeued = self._set_stage(tracked, JobStage.PENDING_SAFETY_CHECK)
        if requeued:
            tracked.safety_process_id = None
            tracked.safety_launch_identifier = None
        return requeued

    async def take_being_safety_checked(self, job_id: GenerationID) -> HordeJobInfo | None:
        """Take a job that is currently being safety checked by its ID, detaching it."""
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.SAFETY_CHECKING:
            return None
        self._set_stage(tracked, JobStage.DETACHED)
        tracked.safety_process_id = None
        tracked.safety_launch_identifier = None
        return tracked.job_info

    async def take_pending_safety_check(self, job_id: GenerationID) -> HordeJobInfo | None:
        """Take a job awaiting (re-)dispatch to safety by its ID, detaching it.

        A verdict can arrive for a job the orphan watchdog has already moved back to
        ``PENDING_SAFETY_CHECK``: the check was slow, not lost, and the requeue only queued a duplicate.
        Taking the job here lets the caller apply the verdict and cancel the pending re-check instead of
        discarding finished work while safety re-does the identical check. Returns None unless the job is
        in ``PENDING_SAFETY_CHECK``.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.stage != JobStage.PENDING_SAFETY_CHECK:
            return None
        self._set_stage(tracked, JobStage.DETACHED)
        tracked.safety_process_id = None
        tracked.safety_launch_identifier = None
        return tracked.job_info

    async def record_source_image_fault(self, job_id: GenerationID, entry: GenMetadataEntry) -> None:
        """Record a fault for a job."""
        self._job_faults.setdefault(job_id, []).append(entry)

    async def clear_faults_for_job(self, job_id: GenerationID) -> None:
        """Clear all recorded faults for a job."""
        self._job_faults.pop(job_id, None)

    async def get_faults_for_job(self, job_id: GenerationID) -> list[GenMetadataEntry]:
        """Get all recorded faults for a job."""
        return list(self._job_faults.get(job_id, []))

    async def increment_jobs_faulted(self, job_id: GenerationID | None = None) -> None:
        """Increment the count of jobs that have encountered faults.

        ``job_id`` identifies the job so the count is latched per job: a job already counted when its fault
        became terminal is not counted a second time when its fault report is delivered, and a batch job
        whose generations submit separately counts once rather than once per generation. A job the tracker
        no longer holds is counted as given.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None:
            self._num_jobs_faulted += 1
            return
        self._count_job_faulted(tracked)

    def _count_job_faulted(self, tracked: TrackedJob) -> None:
        """Count ``tracked`` in the faulted-job total unless it has already been counted."""
        if tracked.fault_counted:
            return
        tracked.fault_counted = True
        self._num_jobs_faulted += 1

    async def increment_jobs_completed(self) -> None:
        """Increment the count of jobs that have been completed."""
        self._total_num_completed_jobs += 1

    async def get_job_info(self, job: ImageGenerateJobPopResponse) -> HordeJobInfo | None:
        """Get the job info for a given job."""
        tracked = self._tracked_for(job)
        return tracked.job_info if tracked is not None else None

    @staticmethod
    def _lora_name_key(name: str, is_version: bool) -> str:
        """Identity of the on-disk file a LoRA reference resolves to, from its raw name/version fields."""
        return f"{name}\x1f{bool(is_version)}"

    @classmethod
    def _lora_cache_key(cls, lora: LorasPayloadEntry) -> str:
        """Identity of the on-disk file a LoRA payload entry resolves to.

        Only the reference (``name``) and whether it names a specific version (``is_version``) select the
        file; the per-job strengths and trigger injection do not change what is downloaded.
        """
        return cls._lora_name_key(lora.name, bool(lora.is_version))

    def undispatched_head(self) -> ImageGenerateJobPopResponse | None:
        """The first queued job no process is running yet (the head of queue), or None when there is none."""
        return next((job for job in self.jobs_pending_inference if job not in self.jobs_in_progress), None)

    def job_requires_aux_preparation(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether a pending job must resolve its auxiliary files before it may claim sampling admission.

        A base model can already be resident while the job's LoRAs or textual inversions are not. The pop-time
        prefetch pipeline places those files on disk while the job stays pending, so preparation creates no
        dispatch reservation. Once the prepared flag is set, START_INFERENCE still revalidates the files
        child-side and passes through every ordinary VRAM, concurrency, post-processing and degraded-retry gate.
        """
        has_aux = bool(job.payload.loras) or bool(job.payload.tis)
        return has_aux and not self.are_job_aux_models_prepared(job)

    def count_dispatchable_queued_jobs(self) -> int:
        """Return how many queued jobs could be dispatched now.

        A job counts when no process is running it and it is not waiting for its LoRA or textual-inversion files
        (``job_requires_aux_preparation``). Dispatch selection skips a job that waits for its files, so such a job
        cannot go to a free lane.
        """
        return sum(
            1
            for job in self.jobs_pending_inference
            if job not in self.jobs_in_progress and not self.job_requires_aux_preparation(job)
        )

    def next_models(self, count: int) -> list[str]:
        """The next ``count`` distinct models in pending order."""
        models: list[str] = []
        for index, job in enumerate(self.jobs_pending_inference):
            if len(models) >= count:
                break
            if job.model is None:
                raise ValueError(f"job_deque[{index}].model is None")
            if job.model not in models:
                models.append(job.model)
        return models

    def are_job_aux_models_prepared(self, job: ImageGenerateJobPopResponse) -> bool:
        """Return whether this pending job completed its explicit auxiliary preparation pass."""
        tracked = self._tracked_for(job)
        return tracked is not None and tracked.aux_models_prepared

    def _skip_live(self, skips: dict[str, float | None], key: str) -> bool:
        """Whether a skip verdict for ``key`` is in force (permanent, or time-scoped and not yet expired)."""
        if key not in skips:
            return False
        expires_at = skips[key]
        return expires_at is None or self._clock() < expires_at

    def _unreported_aux_refs(self, tracked: TrackedJob) -> list[AuxModelRef]:
        """The job's LoRAs and TIs the download process has not reported present for it."""
        payload = tracked.sdk_api_job_info.payload
        refs = [
            AuxModelRef(kind=AuxModelKind.LORA, name=lora.name, is_version=bool(lora.is_version))
            for lora in payload.loras or []
            if self._lora_cache_key(lora) not in tracked.aux_present_lora_keys
        ]
        refs.extend(
            AuxModelRef(kind=AuxModelKind.TI, name=ti.name)
            for ti in payload.tis or []
            if self._ti_cache_key(ti.name) not in tracked.aux_present_ti_keys
        )
        return refs

    def _is_job_aux_set_ready(self, tracked: TrackedJob) -> bool:
        """Whether every LoRA and TI the job references is reported present for it or under a live skip verdict."""
        return all(
            self.is_aux_skipped(ref.name, is_version=ref.is_version, is_ti=ref.kind is AuxModelKind.TI)
            for ref in self._unreported_aux_refs(tracked)
        )

    def is_lora_present_for_job(self, job: ImageGenerateJobPopResponse, lora: LorasPayloadEntry) -> bool:
        """Whether the download process reported this LoRA present for this job (see ``aux_present_lora_keys``)."""
        tracked = self._tracked_for(job)
        return tracked is not None and self._lora_cache_key(lora) in tracked.aux_present_lora_keys

    def is_ti_present_for_job(self, job: ImageGenerateJobPopResponse, name: str) -> bool:
        """Whether the download process reported this textual inversion present for this job."""
        tracked = self._tracked_for(job)
        return tracked is not None and self._ti_cache_key(name) in tracked.aux_present_ti_keys

    def is_lora_skipped(self, lora: LorasPayloadEntry) -> bool:
        """Whether this LoRA's download is currently ruled out (so it must not be re-requested)."""
        return self._skip_live(self._skipped_lora_keys, self._lora_cache_key(lora))

    def is_ti_skipped(self, name: str) -> bool:
        """Whether this TI's download is currently ruled out (so it must not be re-requested)."""
        return self._skip_live(self._skipped_ti_keys, self._ti_cache_key(name))

    def is_aux_skipped(self, name: str, *, is_version: bool, is_ti: bool) -> bool:
        """Whether an auxiliary file (identified by name/version/kind) has a live skip verdict.

        The name-keyed counterpart to :meth:`mark_aux_skipped`, for a caller that holds an outcome's fields
        rather than a payload entry (the prefetch coordinator deciding whether a failed reference was already
        memoized terminal).
        """
        if is_ti:
            return self._skip_live(self._skipped_ti_keys, self._ti_cache_key(name))
        return self._skip_live(self._skipped_lora_keys, self._lora_name_key(name, is_version))

    def skipped_aux_for_job(self, job: ImageGenerateJobPopResponse) -> list[AuxModelRef]:
        """The auxiliary refs a dispatching job runs without, for the inference child to tolerate missing.

        These are the refs not reported present for the job. A job reaches the send only after
        :meth:`confirm_aux_preparation_at_dispatch` found every such ref under a live skip, so the list is that
        decision's skip set. It is read from presence rather than from the skip table so a skip that lapses
        between the confirmation and the send does not change the list the child receives.
        """
        tracked = self._tracked_for(job)
        return self._unreported_aux_refs(tracked) if tracked is not None else []

    def confirm_aux_preparation_at_dispatch(self, job: ImageGenerateJobPopResponse) -> bool:
        """Re-run a prepared job's aux readiness at dispatch, and withdraw the prepared flag if it no longer holds.

        Readiness counts a file under an incident-scoped skip as ready, and that skip can lapse while the job
        waits for a lane. Dispatching then would send the child a skip list without the file, and the child
        faults on the missing file. Withdrawing the flag returns the job to the prefetch reconcile sweep, which
        requests the file again as it would for a fresh pop. Presence reports are kept, since the files they list
        are still pinned for the job.

        Returns:
            True when the job may dispatch, which is when it does not carry auxiliary files or is prepared and
            still ready.
        """
        if not (job.payload.loras or job.payload.tis):
            return True
        tracked = self._tracked_for(job)
        if tracked is None or not tracked.aux_models_prepared:
            return False
        if self._is_job_aux_set_ready(tracked):
            return True
        tracked.aux_models_prepared = False
        tracked.aux_models_prepared_at = None
        logger.info(
            f"Job {str(tracked.job_id)[:8]} was aux-prepared under a skip that has since lapsed. "
            "Holding its dispatch and requesting the file again.",
        )
        return False

    @staticmethod
    def _ti_cache_key(name: str) -> str:
        """Identity of the on-disk file a textual-inversion payload entry resolves to (its reference name)."""
        return f"ti\x1f{name}"

    def record_aux_present(self, job_id: GenerationID, name: str, *, is_version: bool, is_ti: bool) -> None:
        """Record the download process's report that one auxiliary file (LoRA or TI) is present for one job.

        The report is kept on the tracked job only (see :attr:`TrackedJob.aux_present_lora_keys`), so a later
        job referencing the same file requests it from the download process again. A job no longer tracked is ignored.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None:
            return
        if is_ti:
            tracked.aux_present_ti_keys.add(self._ti_cache_key(name))
        else:
            tracked.aux_present_lora_keys.add(self._lora_name_key(name, is_version))

    def mark_aux_skipped(self, name: str, *, is_version: bool, is_ti: bool, expires_at: float | None = None) -> None:
        """Record an auxiliary file whose download is ruled out so a job's readiness no longer waits on it.

        Unlike :meth:`record_aux_present` this does not claim the file is on disk. It only removes the file
        from what a job's aux set must contain to be ready, so the job dispatches and the generator proceeds
        without it.

        Args:
            name: The auxiliary reference name (or version id) as the download pipeline keys it.
            is_version: Whether the LoRA name identifies a specific version (ignored for TIs).
            is_ti: Whether the reference is a textual inversion rather than a LoRA.
            expires_at: When the verdict lapses. None records a permanent verdict (a surfaced rejection: the
                file can never be used). A timestamp records an incident-scoped verdict (a terminal plain
                download failure: the file may become fetchable once the incident passes), after which the
                reference is eligible for prefetch again. A permanent verdict is never downgraded by a later
                scoped one, and overlapping scoped verdicts keep the later expiry.
        """
        skips = self._skipped_ti_keys if is_ti else self._skipped_lora_keys
        key = self._ti_cache_key(name) if is_ti else self._lora_name_key(name, is_version)
        if key in skips:
            existing = skips[key]
            if existing is None:
                return
            if expires_at is not None:
                expires_at = max(existing, expires_at)
        skips[key] = expires_at

    def mark_job_aux_prepared_if_ready(self, job_id: GenerationID) -> bool:
        """Set a pending job's aux-prepared flag once every LoRA and TI it needs is ready; return the transition.

        A file is ready when the download process reported it present for this job or it is under a live skip
        verdict.

        Returns True only on the transition to prepared (so a caller acts once), and False when the job is
        gone, still missing an auxiliary file, or was already prepared. Keeping LoRA and TI keys distinct
        means a job is not marked prepared until both categories are fully present.
        """
        tracked = self._tracked_by_id(job_id)
        if tracked is None or tracked.aux_models_prepared or tracked.stage != JobStage.PENDING_INFERENCE:
            return False
        if not self._is_job_aux_set_ready(tracked):
            return False
        tracked.aux_models_prepared = True
        tracked.aux_models_prepared_at = time.time()
        return True

    def invalidate_job_aux_preparation(self, job: ImageGenerateJobPopResponse) -> bool:
        """Withdraw a job's aux-prepared state after its files failed to resolve in the inference child.

        The job's presence reports from the download process are forgotten along with the prepared flag, so the
        prefetch reconcile sweep queries the download process about every auxiliary file the job references again,
        as a fresh pop does. Returns True when a tracked job's prepared flag was actually withdrawn.
        """
        tracked = self._tracked_for(job)
        if tracked is None:
            return False
        tracked.aux_present_lora_keys.clear()
        tracked.aux_present_ti_keys.clear()
        if not tracked.aux_models_prepared:
            return False
        tracked.aux_models_prepared = False
        tracked.aux_models_prepared_at = None
        return True

    async def get_time_popped(self, job: ImageGenerateJobPopResponse) -> float | None:
        """Get the time a job was popped from the queue."""
        tracked = self._tracked_for(job)
        return tracked.time_popped if tracked is not None else None

    async def ensure_submitted_job_info(self, completed_job_info: HordeJobInfo) -> HordeJobInfo:
        """Ensure the tracker knows about a completed job and mark its submit time."""
        tracked = self._tracked_for(completed_job_info.sdk_api_job_info)
        if tracked is None or tracked.job_info is None:
            logger.warning(
                f"Job {completed_job_info.sdk_api_job_info.id_} was not tracked at submit time; registering it now",
            )
            tracked = self._register(
                job_id=completed_job_info.sdk_api_job_info.id_,  # type: ignore[arg-type]
                sdk_api_job_info=completed_job_info.sdk_api_job_info,
                stage=JobStage.PENDING_SUBMIT,
                job_info=completed_job_info,
                time_popped=None,
            )
        job_info = tracked.job_info
        if job_info is None:
            job_info = completed_job_info
            tracked.job_info = job_info
        job_info.time_submitted = time.time()
        return job_info

    def note_submit_reward(self, completed_job_info: HordeJobInfo, kudos_reward: float) -> None:
        """Record what the horde paid for a job, for the finalize observers to read.

        Called after the job's submit responses have been received and before :meth:`finalize_submitted`,
        since the tracked job is dropped by that call. A job no longer tracked is silently ignored.
        """
        tracked = self._tracked_for(completed_job_info.sdk_api_job_info)
        if tracked is not None:
            tracked.kudos_reward = kudos_reward

    async def finalize_submitted(self, completed_job_info: HordeJobInfo) -> None:
        """Finalize a submitted job, removing it from the tracker entirely."""
        sdk_info = completed_job_info.sdk_api_job_info
        tracked = self._tracked_for(sdk_info)

        if tracked is None:
            logger.warning(f"Job {sdk_info.id_} not found in completed_jobs")
            return

        if tracked.stage != JobStage.PENDING_SUBMIT:
            logger.warning(
                f"Job {sdk_info.id_} was finalized from stage {tracked.stage.name} (expected PENDING_SUBMIT)",
            )

        tracked.stage_timestamps.setdefault("FINALIZED", time.time())

        # Close out the chain: a job that faulted terminally aborts (failing whichever stage was
        # executing); a successful one walks the submit stage to completion.
        if completed_job_info.state == GENERATION_STATE.faulted:
            self._advance_chain(tracked, GENERATION_PROGRESS.ABORTED)
        else:
            self._advance_chain(tracked, GENERATION_PROGRESS.SUBMITTING)
            self._advance_chain(tracked, GENERATION_PROGRESS.SUBMIT_COMPLETE)
            self._total_num_successful_submits += 1

        if self._finalize_observer is not None:
            try:
                self._finalize_observer(tracked, completed_job_info)
            except Exception as e:
                logger.warning(f"Job finalize observer failed: {type(e).__name__} {e}")

        del self._jobs[tracked.job_id]
        # Faults are kept independent of job lifetime, but a finalized job will never be read again,
        # so drop its fault list here to keep the fault map from growing for the worker's whole run.
        self._job_faults.pop(tracked.job_id, None)
        self._last_job_submitted_time = time.time()

    def is_degraded_dispatch_pending(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether this job's next dispatch should run degraded/isolated (a peek; does not consume)."""
        tracked = self._tracked_for(job)
        return tracked is not None and tracked.needs_degraded_dispatch

    def clear_degraded_dispatch(self, job: ImageGenerateJobPopResponse) -> None:
        """Consume the degraded-dispatch flag once the scheduler has dispatched the job degraded."""
        tracked = self._tracked_for(job)
        if tracked is not None:
            tracked.needs_degraded_dispatch = False

    def is_admitted_over_budget(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether this job was admitted against the VRAM budget's verdict (a peek; does not consume)."""
        tracked = self._tracked_for(job)
        return tracked is not None and tracked.admitted_over_budget

    def mark_admitted_over_budget(self, job: ImageGenerateJobPopResponse) -> None:
        """Record that the scheduler admitted this job despite the VRAM budget judging it unfit.

        A subsequent slot crash/hang on this job is then treated as a resource failure (see
        :attr:`TrackedJob.admitted_over_budget`), earning the bounded degraded/isolated retry rather
        than a plain re-dispatch onto another over-committed slot.
        """
        tracked = self._tracked_for(job)
        if tracked is not None:
            tracked.admitted_over_budget = True

    def mark_measured_attempt(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        candidate_mb: float,
        device_index: int | None,
    ) -> None:
        """Record that the scheduler admitted this job through the arbiter's measured-load escape hatch.

        Idempotent within an episode: re-tagging an already-tagged job (the preload -> dispatch continuation)
        only refreshes the recorded candidate. See :attr:`TrackedJob.measured_attempt` for how a subsequent
        resource fault arms a card-scoped ceiling hold and bypasses the same-card degraded retry.
        """
        tracked = self._tracked_for(job)
        if tracked is not None:
            tracked.measured_attempt = True
            tracked.measured_attempt_candidate_mb = candidate_mb
            tracked.measured_attempt_device_index = device_index
            tracked.measured_attempted_device_indices.add(device_index)
            if device_index is not None:
                tracked.last_dispatched_device_index = device_index

    def is_measured_attempt(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether this job was admitted through the arbiter's measured-load escape hatch (a peek)."""
        tracked = self._tracked_for(job)
        return tracked is not None and tracked.measured_attempt

    def is_measured_attempt_on_device(
        self,
        job: ImageGenerateJobPopResponse,
        device_index: int | None,
    ) -> bool:
        """Whether ``job`` has an active measured attempt on ``device_index``."""
        tracked = self._tracked_for(job)
        return (
            tracked is not None and tracked.measured_attempt and tracked.measured_attempt_device_index == device_index
        )

    def has_spent_measured_attempt_on_device(
        self,
        job: ImageGenerateJobPopResponse,
        device_index: int | None,
    ) -> bool:
        """Whether ``job`` has ever started a measured attempt on ``device_index``."""
        tracked = self._tracked_for(job)
        return tracked is not None and device_index in tracked.measured_attempted_device_indices

    def note_dispatch_hold_seconds(self, job: ImageGenerateJobPopResponse, seconds: float) -> None:
        """Record how long ``job``'s dispatch was held by the residency gate before it was admitted."""
        tracked = self._tracked_for(job)
        if tracked is not None:
            tracked.dispatch_hold_seconds = max(0.0, seconds)

    def rearm_measured_attempt(self, job: ImageGenerateJobPopResponse) -> None:
        """Forget a job's spent measured-load probes after the card's process pool changed under it.

        The one-shot exists so a job does not bang a converged card with the same load twice; a process cycle
        (a RAM reclaim, a scale-down, a replacement) is a different card state, so the job may earn one more
        real load against it. An in-progress tag is cleared too: the process that carried it is gone.
        """
        tracked = self._tracked_for(job)
        if tracked is None:
            return
        tracked.measured_attempt = False
        tracked.measured_attempt_device_index = None
        tracked.measured_attempted_device_indices.clear()

    def rearm_measured_attempts_for_model(self, model_name: str) -> None:
        """Let every pending job for ``model_name`` earn a fresh measured-load probe after its process went away."""
        for job in self.jobs_pending_inference:
            if job.model == model_name:
                self.rearm_measured_attempt(job)

    def mark_admitted_exclusive(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        device_index: int | None = None,
    ) -> None:
        """Record that this over-budget job must run with its planned device to itself.

        See :attr:`TrackedJob.admitted_exclusive` for what exclusivity suppresses.

        Args:
            job: The exclusively admitted job.
            device_index: The card the scheduler plans to use, or None while attribution is unavailable.
        """
        tracked = self._tracked_for(job)
        if tracked is not None:
            tracked.admitted_exclusive = True
            tracked.admitted_exclusive_device_index = device_index

    def release_pending_exclusive_admits(self, model: str, *, device_index: int | None) -> None:
        """Clear the exclusive mark of every pending admit for ``model`` planned for ``device_index``.

        Called when that card's residency for ``model`` is released as unable to converge. The pending admits'
        claim on the card was for that residency, and left in place it keeps declining every other head's
        preload with nothing on the card to protect. A job already in progress keeps the mark, since its
        footprint is on the card; a pending job is marked again if it later claims the card.

        Args:
            model: The released residency's model.
            device_index: The released residency's card, or None for the worker-wide card.
        """
        for tracked in self._jobs.values():
            if (
                tracked.admitted_exclusive
                and tracked.stage is JobStage.PENDING_INFERENCE
                and tracked.sdk_api_job_info.model == model
                and tracked.admitted_exclusive_device_index == device_index
            ):
                tracked.admitted_exclusive = False
                tracked.admitted_exclusive_device_index = None

    def is_admitted_exclusive(self, job: ImageGenerateJobPopResponse) -> bool:
        """Whether this job was admitted to run exclusively (over-budget, device to itself)."""
        tracked = self._tracked_for(job)
        return tracked is not None and tracked.admitted_exclusive

    def has_exclusive_job_in_progress(self, device_index: int | None = None) -> bool:
        """Whether an exclusive over-budget job is pending or in progress in the requested scope.

        With no device, answers worker-wide. With a card, matches jobs planned for that card plus every
        unattributed exclusive job, because an admit whose destination is not known cannot safely release any
        card. Covers ``PENDING_INFERENCE`` and ``INFERENCE_IN_PROGRESS`` so suppression spans admit through
        completion, including degraded retries; a terminal fault or success naturally clears its effect.

        Args:
            device_index: Card to query, or None for the worker-wide answer.
        """
        return self._has_exclusive_job(
            device_index,
            stages=(JobStage.PENDING_INFERENCE, JobStage.INFERENCE_IN_PROGRESS),
        )

    def has_exclusive_job_running(self, device_index: int | None = None) -> bool:
        """Whether an exclusive over-budget job is actually running (``INFERENCE_IN_PROGRESS``) in the scope.

        The narrower counterpart of :meth:`has_exclusive_job_in_progress`, for callers that must distinguish a
        job whose over-budget footprint is on the card right now from one merely staged for an exclusive
        admit. Scope matching is identical, including the conservative treatment of an unattributed admit.

        Args:
            device_index: Card to query, or None for the worker-wide answer.
        """
        return self._has_exclusive_job(device_index, stages=(JobStage.INFERENCE_IN_PROGRESS,))

    def _has_exclusive_job(self, device_index: int | None, *, stages: tuple[JobStage, ...]) -> bool:
        """Whether an exclusively-admitted job in one of ``stages`` matches the requested card scope."""
        return any(
            tracked.admitted_exclusive
            and tracked.stage in stages
            and (
                device_index is None
                or tracked.admitted_exclusive_device_index is None
                or tracked.admitted_exclusive_device_index == device_index
            )
            for tracked in self._jobs.values()
        )

    async def handle_job_fault(
        self,
        faulted_job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo | None = None,
        process_timeout: float = 0.0,
        *,
        is_resource_failure: bool = False,
        retryable: bool = True,
        scheduling_fault: bool = False,
        fault_reason: str | None = None,
        recovery_requeue: bool = False,
        fault_origin: JobFaultOrigin = JobFaultOrigin.GENERATION,
        was_disaggregated_structural_fault: bool = False,
        deliberate_replacement_reason: str | None = None,
    ) -> InferenceFailureResolution:
        """Resolve a faulted job: requeue it for another (possibly degraded) attempt, or fault it.

        Returns the resolution so the caller can log/audit and, for a degraded retry, drive a more
        conservative re-dispatch. ``retryable=False`` forces a terminal fault (e.g. a post-inference
        safety failure or a shutdown drain, where re-running inference cannot help). ``scheduling_fault``
        marks an ownership/scheduling failure (e.g. an orphan punt) that must not feed the per-card
        "locally unservable" streak, since it is not a verdict on whether the model fits the card.
        ``recovery_requeue`` marks a requeue granted by a save-our-ship pool rebuild, protecting the retry
        from a same-cycle give-up; ``fault_origin`` records what kind of action a *terminal* fault was.
        ``was_disaggregated_structural_fault`` marks a fault that surfaced from a job's disaggregated stage
        for a non-resource-class (structural) reason, latching the job monolithic on the requeue so the retry
        does not re-route into the pipeline that just failed it structurally.
        ``deliberate_replacement_reason`` names the parent's own reason for replacing the process (a soft
        reset, a reclaim cycle, a pool reload), so the job is attributed to the replacement that interrupted
        it rather than to a crash that never happened.
        """
        return self._resolve_inference_failure_impl(
            faulted_job,
            process_info=process_info,
            process_timeout=process_timeout,
            is_resource_failure=is_resource_failure,
            retryable=retryable,
            scheduling_fault=scheduling_fault,
            fault_reason=fault_reason,
            recovery_requeue=recovery_requeue,
            fault_origin=fault_origin,
            was_disaggregated_structural_fault=was_disaggregated_structural_fault,
            deliberate_replacement_reason=deliberate_replacement_reason,
        )

    async def handle_host_commit_refusal(
        self,
        faulted_job: ImageGenerateJobPopResponse,
        *,
        process_timeout: float = 0.0,
    ) -> InferenceFailureResolution:
        """Resolve a job whose run failed because the host refused to commit a checkpoint mapping.

        A refusal is a capacity result. The job returns to ``PENDING_INFERENCE`` without spending an inference
        attempt or a degraded retry. A refused preload reports its load FAILED and a refused run unloads its model,
        and either report clears the lane's record of the model. Unless another lane holds the model, the job then
        waits for a preload that the host admission passes. The count is not timed, so a host whose reading admits
        the same refused mapping again spends the budget at that rate. The refusal
        after :data:`MAX_HOST_COMMIT_REQUEUES` requeues faults the job for the horde to reissue. That fault reaches
        the terminal-fault observer because the horde counts it as a dropped job, and it never feeds the
        resource-fault streaks, which judge whether a model fits a card.

        Args:
            faulted_job: The job whose run the host refused.
            process_timeout: Seconds the failed run took, recorded on a terminal fault.

        Returns:
            ``RETRY`` when the job was requeued, ``FAULTED`` when it was faulted terminally.
        """
        tracked = self._tracked_for(faulted_job)

        if tracked is None or tracked.job_info is None:
            logger.error(f"Job {faulted_job.id_} not found in jobs_lookup")
            return InferenceFailureResolution.FAULTED

        if tracked.stage == JobStage.PENDING_SUBMIT:
            logger.warning(f"Job {faulted_job.id_} already in completed_jobs")
            return InferenceFailureResolution.FAULTED

        # Released before deciding, as the ordinary fault path does: a requeue must not race the orchestrator's
        # own re-dispatch of held disaggregation state, and a terminal fault must not leave that state behind.
        if faulted_job.id_ is not None and self._inference_failure_release_observer is not None:
            self._inference_failure_release_observer(faulted_job.id_)

        # Any failed execution ends a measured attempt's continuation admit. The refusal says nothing about the
        # card's VRAM ceiling, so no ceiling hold is armed.
        if tracked.measured_attempt:
            tracked.measured_attempt = False
            tracked.measured_attempt_device_index = None

        tracked.host_commit_refusals += 1
        refusals = tracked.host_commit_refusals

        can_requeue = tracked.time_popped is not None and refusals <= MAX_HOST_COMMIT_REQUEUES
        requeued = can_requeue and (
            tracked.stage is JobStage.PENDING_INFERENCE or self._set_stage(tracked, JobStage.PENDING_INFERENCE)
        )
        if requeued:
            logger.warning(
                f"Job {faulted_job.id_} ({faulted_job.model}): the host refused to commit the checkpoint mapping; "
                f"requeued for host memory admission (requeue {refusals}/{MAX_HOST_COMMIT_REQUEUES}).",
            )
            return InferenceFailureResolution.RETRY

        reason = f"host refused to commit the checkpoint mapping on {refusals} run(s)"
        tracked.fault_origin = JobFaultOrigin.GENERATION
        tracked.job_info.fault_job()
        tracked.job_info.time_to_generate = process_timeout
        self._record_fault_diagnostics(tracked, is_resource_failure=False, fault_reason=reason)

        if self._set_stage(tracked, JobStage.PENDING_SUBMIT):
            # Counted here for the reason the ordinary terminal path gives: no later step counts a fault decided now.
            self._total_num_completed_jobs += 1
            self._count_job_faulted(tracked)

        logger.error(
            f"Job {faulted_job.id_} ({faulted_job.model}): the host refused to commit the checkpoint mapping after "
            f"{MAX_HOST_COMMIT_REQUEUES} requeues, so it is faulted for the horde to reissue.",
        )
        if self._terminal_fault_observer is not None:
            self._terminal_fault_observer(faulted_job.model)
        return InferenceFailureResolution.FAULTED

    async def requeue_for_aux_resolve(self, faulted_job: ImageGenerateJobPopResponse) -> InferenceFailureResolution:
        """Return a job whose inference child could not resolve its auxiliary files to ``PENDING_INFERENCE``.

        The child checks the files before any load or sampling, so no inference ran. The requeue does not spend an
        inference attempt or a degraded retry, so a later generation failure still has the job's whole retry
        budget. The job's prepared state and its presence reports are withdrawn, which gates it out of dispatch
        until the prefetch coordinator re-requests its files. That coordinator bounds the cycle with the deadline
        it measures from the job's pop.

        Args:
            faulted_job: The job the child returned.

        Returns:
            ``RETRY`` when the job was requeued. ``FAULTED`` when it is untracked, already submitted, was never
            formally queued, or the stage transition was refused, in which case it is faulted terminally.
        """
        self.invalidate_job_aux_preparation(faulted_job)
        tracked = self._tracked_for(faulted_job)

        if tracked is None or tracked.job_info is None:
            logger.error(f"Job {faulted_job.id_} not found in jobs_lookup")
            return InferenceFailureResolution.FAULTED

        if tracked.stage == JobStage.PENDING_SUBMIT:
            logger.warning(f"Job {faulted_job.id_} already in completed_jobs")
            return InferenceFailureResolution.FAULTED

        # Released before the outcome is chosen, as on the ordinary fault path, so a requeue cannot race the
        # orchestrator's re-dispatch of held disaggregation state and a terminal fault does not leave any behind.
        if faulted_job.id_ is not None and self._inference_failure_release_observer is not None:
            self._inference_failure_release_observer(faulted_job.id_)

        # The child returned the job before loading anything, so the attempt is not evidence about the card's ceiling.
        if tracked.measured_attempt:
            tracked.measured_attempt = False
            tracked.measured_attempt_device_index = None

        requeued = tracked.time_popped is not None and (
            tracked.stage is JobStage.PENDING_INFERENCE or self._set_stage(tracked, JobStage.PENDING_INFERENCE)
        )
        if requeued:
            tracked.aux_resolve_requeued = True
            return InferenceFailureResolution.RETRY

        reason = "auxiliary files did not resolve in the inference process"
        tracked.fault_origin = JobFaultOrigin.GENERATION
        tracked.job_info.fault_job()
        self._record_fault_diagnostics(tracked, is_resource_failure=False, fault_reason=reason)
        if self._set_stage(tracked, JobStage.PENDING_SUBMIT):
            # Counted here, as on the ordinary terminal path, because a later step does not count a fault
            # that is settled now.
            self._total_num_completed_jobs += 1
            self._count_job_faulted(tracked)
        if self._terminal_fault_observer is not None:
            self._terminal_fault_observer(faulted_job.model)
        return InferenceFailureResolution.FAULTED

    def was_aux_resolve_requeued(self, job_id: GenerationID) -> bool:
        """Return whether an inference child has returned this job because its auxiliary files did not resolve."""
        tracked = self.get_tracked_job(job_id)
        return tracked is not None and tracked.aux_resolve_requeued

    def handle_job_fault_now(
        self,
        faulted_job: ImageGenerateJobPopResponse,
        process_info: HordeProcessInfo | None = None,
        process_timeout: float = 0.0,
        *,
        is_resource_failure: bool = False,
        retryable: bool = True,
        scheduling_fault: bool = False,
        fault_reason: str | None = None,
        recovery_requeue: bool = False,
        fault_origin: JobFaultOrigin = JobFaultOrigin.GENERATION,
        was_disaggregated_structural_fault: bool = False,
        deliberate_replacement_reason: str | None = None,
    ) -> InferenceFailureResolution:
        """Synchronous fault path for sync callers (e.g. process crash handling). See :meth:`handle_job_fault`."""
        return self._resolve_inference_failure_impl(
            faulted_job,
            process_info=process_info,
            process_timeout=process_timeout,
            is_resource_failure=is_resource_failure,
            retryable=retryable,
            scheduling_fault=scheduling_fault,
            fault_reason=fault_reason,
            recovery_requeue=recovery_requeue,
            fault_origin=fault_origin,
            was_disaggregated_structural_fault=was_disaggregated_structural_fault,
            deliberate_replacement_reason=deliberate_replacement_reason,
        )

    def _resolve_inference_failure_impl(
        self,
        faulted_job: ImageGenerateJobPopResponse,
        *,
        process_info: HordeProcessInfo | None,
        process_timeout: float,
        is_resource_failure: bool,
        retryable: bool,
        scheduling_fault: bool = False,
        fault_reason: str | None = None,
        recovery_requeue: bool = False,
        fault_origin: JobFaultOrigin = JobFaultOrigin.GENERATION,
        was_disaggregated_structural_fault: bool = False,
        deliberate_replacement_reason: str | None = None,
    ) -> InferenceFailureResolution:
        tracked = self._tracked_for(faulted_job)

        if tracked is None or tracked.job_info is None:
            logger.error(f"Job {faulted_job.id_} not found in jobs_lookup")
            return InferenceFailureResolution.FAULTED

        if tracked.stage == JobStage.PENDING_SUBMIT:
            logger.warning(f"Job {faulted_job.id_} already in completed_jobs")
            return InferenceFailureResolution.FAULTED

        tracked.inference_attempts += 1

        if deliberate_replacement_reason is not None:
            # The parent replaced this slot on its own initiative, so the job lost its process rather than
            # its process losing itself. Naming the replacement keeps the operator off a crash hunt that has
            # no crash at its end.
            if fault_reason is None:
                fault_reason = f"process replaced deliberately: {deliberate_replacement_reason}"
            if process_info is not None:
                logger.warning(
                    f"Job {faulted_job.id_} lost process {process_info.process_id} to a deliberate replacement "
                    f"({deliberate_replacement_reason}); it did not crash or hang.",
                )
        elif process_info is not None:
            logger.error(f"Job {faulted_job.id_} faulted due to process {process_info.process_id} crashing")

        # Drop any disaggregation pipeline state held for this job BEFORE deciding requeue-vs-fault: a requeue
        # must not race the orchestrator's own held-state re-dispatch (the same job would run twice and the
        # pending copy parks behind its duplicate's sampler pin), and a terminal fault must not leave a zombie
        # registration that later re-dispatches a job that is no longer tracked.
        if faulted_job.id_ is not None and self._inference_failure_release_observer is not None:
            self._inference_failure_release_observer(faulted_job.id_)

        # A slot that crashed/hung while running a job the scheduler knowingly over-committed (admitted
        # against the VRAM budget's verdict) is a resource failure even though the dead slot left no
        # message to classify. Fold that signal in so such a job earns the bounded degraded/isolated
        # retry (which clears the device for it) rather than a plain re-dispatch onto another
        # over-committed slot that would only kill a second process.
        resource_failure = is_resource_failure or tracked.admitted_over_budget
        if resource_failure:
            tracked.resource_failures += 1

        # A measured attempt belongs to one job/card pair. Any failed execution ends its continuation admit;
        # the arbiter's per-card one-shot prevents a replacement from repeating it on the same card. A resource
        # failure additionally proves that card cannot seat the demand under its current ceiling, so arm the
        # card-scoped hold immediately. The ordinary retry cap may still route the job to a different eligible
        # card; it never earns the same-card degraded retry because the attempt already ran converged and alone.
        measured_attempt_failed = tracked.measured_attempt
        measured_attempt_oom = resource_failure and tracked.measured_attempt
        measured_attempt_device_index = tracked.measured_attempt_device_index
        measured_attempt_candidate_mb = tracked.measured_attempt_candidate_mb
        if measured_attempt_failed:
            tracked.measured_attempt = False
            tracked.measured_attempt_device_index = None
        if measured_attempt_oom:
            fault_origin = JobFaultOrigin.SCHEDULING_RECOVERY
            self.measured_attempt_faults += 1
            newly_armed = self.hold_model_by_ceiling(
                faulted_job.model,
                device_index=measured_attempt_device_index,
                candidate_mb=measured_attempt_candidate_mb,
            )
            if newly_armed:
                logger.opt(colors=True).warning(
                    "<fg #f0beff>VRAM: a real measured load of {} "
                    f"({measured_attempt_candidate_mb:.0f} MB) failed with a resource fault on an empty card; "
                    "holding the model on that card while its ceiling is unchanged. A bounded retry may use a "
                    "different eligible card; the same card cannot repeat the exceptional attempt.</>",
                    faulted_job.model,
                )

        # A job with no pop timestamp was never formally queued (registered late, e.g. mid-flight), so it
        # has no pending-inference position to return to; such a job is always faulted terminally.
        can_retry = (
            retryable and tracked.time_popped is not None and tracked.inference_attempts < self._max_inference_attempts
        )

        # Auxiliary preparation runs while the job is already pending. Its child can report the same bounded
        # download fault as an in-progress inference command, but there is no stage transition to perform when
        # retrying it: remaining in PENDING_INFERENCE is the requeue. Treat that as a successful retry decision
        # rather than asking the transition table for a forbidden self-edge and faulting the job terminally.
        requeued = can_retry and (
            tracked.stage is JobStage.PENDING_INFERENCE or self._set_stage(tracked, JobStage.PENDING_INFERENCE)
        )
        if requeued:
            if recovery_requeue:
                # A pool rebuild granted this attempt; the same recovery cycle's give-up must not fault it
                # before the rebuilt pool has had a dispatch opportunity (cleared at mark_inference_started).
                tracked.retry_granted_by_recovery = True
            if was_disaggregated_structural_fault:
                # The disaggregated pipeline faulted this job for a structural (non-resource-class) reason, so
                # the same staged path would fault it again. Latch it monolithic so the eligibility predicate
                # keeps the retry off the pipeline and the whole-job graph (which accommodates the job) runs.
                tracked.disaggregation_declined = True
            degraded = resource_failure and not measured_attempt_oom and not tracked.degraded_retry_used
            if degraded:
                tracked.degraded_retry_used = True
                tracked.needs_degraded_dispatch = True
            logger.warning(
                f"Job {faulted_job.id_} inference attempt "
                f"{tracked.inference_attempts}/{self._max_inference_attempts} failed"
                f"{' (resource/OOM)' if resource_failure else ''}; requeuing for "
                f"{'a degraded, isolated' if degraded else 'another'} attempt.",
            )
            return InferenceFailureResolution.RETRY_DEGRADED if degraded else InferenceFailureResolution.RETRY

        # Terminal fault: out of attempts, not retryable, or the requeue transition was refused.
        tracked.fault_origin = fault_origin
        tracked.job_info.fault_job()
        tracked.job_info.time_to_generate = process_timeout
        self._record_fault_diagnostics(tracked, is_resource_failure=resource_failure, fault_reason=fault_reason)

        # A terminal resource fault feeds the circuit-breaker (per-model "locally unservable" streak) and
        # the self-throttle backstop. A model the device cannot run faults every attempt no matter how it
        # is isolated, so without this the worker keeps popping and dropping it until the horde server
        # forces maintenance; the scheduler/manager read these counters to stop the bleeding first. A
        # scheduling/ownership fault (an orphan punt) is excluded: it is not a card-fit verdict, and keying
        # it to the dispatched card would wrongly de-list a model a capable card can still run.
        if resource_failure and not scheduling_fault:
            # Key the streak to the card the job was dispatched to (recorded at mark_inference_started); None
            # on a single-GPU host keeps it worker-wide. The live process's index is not used for the key so
            # the fault and the success that clears it always agree on the card.
            self._record_resource_fault(faulted_job.model, device_index=tracked.last_dispatched_device_index)

        if self._set_stage(tracked, JobStage.PENDING_SUBMIT):
            # A crash/timeout-faulted job never produces an inference RESULT message, so the
            # dispatcher's per-result completion increment never fires for it. Count it here so the
            # job is not silently dropped from the worker's terminal-job accounting. Without this a
            # caller waiting for every job to reach a terminal state (the e2e harness, and the
            # worker's own queue-drain logic) waits forever on a job that has, in fact, finished
            # (as a fault). The faulted-kudos counter is still incremented once at submit time.
            self._total_num_completed_jobs += 1
            # The job is terminally faulted here, before anything is reported to the horde, so the faulted
            # total must rise here too. Counting only on a delivered fault report leaves a fault whose
            # submit never lands (or never runs) visible solely as a completion, which reads to a
            # fault-aware consumer (drains, run records, benchmark criteria) as a job that succeeded.
            self._count_job_faulted(tracked)

        # Announced last, so the tracker's own bookkeeping for this job is complete before any observer
        # reads it back. Only a generation fault feeds the fault-rate breaker: it proves a slot ran the job
        # and still dropped it, the stream the breaker's worker-wide pop pause can actually stem. A
        # malformed-pop rejection is reported to the horde the same way but consumes no slot, and its rate
        # is bounded by the pop cadence, so it is answered at the pop boundary with the error backoff;
        # letting it feed the breaker would idle every card over pops the worker never could have served.
        if fault_origin is JobFaultOrigin.GENERATION and self._terminal_fault_observer is not None:
            self._terminal_fault_observer(faulted_job.model)
        return InferenceFailureResolution.FAULTED

    def _record_fault_diagnostics(
        self,
        tracked: TrackedJob,
        *,
        is_resource_failure: bool,
        fault_reason: str | None = None,
    ) -> None:
        """Attach a fault diagnostic to the job so it rides along on the faulted submit's gen_metadata.

        A faulted job carries no image to hang per-image faults on, so this is the only record of *why*
        it faulted that reaches the horde. The reason and attempt count also aid local post-mortems.
        """
        reason = fault_reason or ("resource/OOM" if is_resource_failure else "inference failure")
        tracked.fault_reason = reason
        self._job_faults.setdefault(tracked.job_id, []).append(
            GenMetadataEntry(
                type=METADATA_TYPE.information,
                value=METADATA_VALUE.see_ref,
                ref=f"faulted after {tracked.inference_attempts} attempt(s): {reason}"[:255],
            ),
        )

    async def discard_job(self, job_id: GenerationID) -> bool:
        """Forcibly remove a job from the tracker by ID, regardless of its current stage.

        A last-resort drop for the submit loop's backstop: a job the submitter cannot make progress on
        (it keeps raising) is removed here so the queue can drain, rather than the loop spinning on the
        same head-of-queue job forever. Returns True if a job was removed.
        """
        removed = self._jobs.pop(job_id, None)
        self._job_faults.pop(job_id, None)
        if removed is not None:
            self._last_job_submitted_time = time.time()
        return removed is not None

    async def purge_jobs(self) -> None:
        """Clear all jobs from the tracker."""
        self._purge_jobs()

    def _purge_jobs(self) -> None:
        """Synchronous purge for abort/shutdown paths."""
        self._jobs.clear()
        self._last_job_submitted_time = time.time()

    # endregion
