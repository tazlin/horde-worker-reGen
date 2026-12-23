"""Pops, dispatches, and submits alchemy (interrogation) jobs from the AI Horde API.

Admission is two layers. The *fairness* layer decides whether alchemy may take a contended
resource at all: image jobs always take priority for process time, so in concurrent mode
(``alchemy_allow_concurrent``) a graph form is only popped into a process lane no waiting image
job needs, and with concurrency off alchemy reverts to strict backfill (pop only when the image
queue is empty). Beneath it, the *capacity* layer decides whether the device can physically hold
another form: alchemy shares the same :class:`CommittedReserveLedger` as image generation, so a
form is admitted only when *effective* free VRAM/RAM (measured free minus what in-flight image and
alchemy work has already committed) covers the form's predicted cost. The two flows therefore
cannot independently admit against the same free VRAM the way two separate gates once could. VRAM is
judged per card: every alchemy-capable process is pinned to one, so a form is admissible when some card
hosting an available capable process has the room, and the card whose headroom admitted it is the card the
form is dispatched to.

Graph forms (upscalers, facefixers) are dispatched to the post-processing lane; strip_background to
the image-utilities lane; text-output forms (caption, interrogation, nsfw, vectorize) to the safety
process. Dispatch is keyed on :class:`WorkerCapability`, not process type, and so is the offer: a form
whose lane is not up is withheld from the pop (:func:`expand_offered_forms`), and one whose lane goes away
after the pop is handed back faulted once its dispatch deadline passes, since no other process could ever
take it. The image-utilities lane is the exception on the offer side. It runs only while work needs it, so
its forms are also offered while it is down by policy, and a popped form waits for the lane to start.
"""

from __future__ import annotations

import asyncio
import base64
import enum
import statistics
import time
from asyncio import CancelledError
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import aiohttp
import psutil
import yarl
from horde_sdk import RequestErrorResponse
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import (
    AlchemyJobPopResponse,
    AlchemyJobSubmitRequest,
    AlchemyPopRequest,
)
from horde_sdk.ai_horde_api.apimodels.alchemy.submit import AlchemyJobSubmitResponse
from horde_sdk.ai_horde_api.consts import RC
from horde_sdk.generation_parameters.alchemy.consts import (
    KNOWN_ALCHEMY_FORMS,
    KNOWN_ANNOTATION_CONTROL_TYPES,
    KNOWN_FACEFIXERS,
    KNOWN_MISC_POST_PROCESSORS,
    KNOWN_UPSCALERS,
    is_annotation_form,
    is_strip_background_form,
)
from loguru import logger

from horde_worker_regen.alchemy_forms import configured_alchemy_forms
from horde_worker_regen.capabilities import (
    describe_available,
    enabled_workloads,
    strip_background_available,
    vectorize_available,
)
from horde_worker_regen.consts import (
    AESTHETIC_FORM_NAME,
    CLASSIC_CONTROL_TYPES,
    DESCRIBE_FORM_NAME,
    EXTENDED_CONTROL_TYPES,
    PALETTE_FORM_NAME,
    VECTORIZE_FORM_NAME,
    WORKER_KNOWN_BETA_FACEFIXERS,
    WORKER_KNOWN_BETA_UPSCALERS,
)
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.api_sessions import ApiSessions
from horde_worker_regen.process_management.ipc.messages import (
    AlchemyFormSpec,
    HordeAlchemyControlMessage,
    HordeAlchemyResultMessage,
    HordeControlFlag,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind
from horde_worker_regen.process_management.jobs.job_models import (
    PendingAlchemySubmitJob,
    is_already_submitted,
    is_stale_generation,
)
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType, WorkerCapability
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.model_availability import (
    UNKNOWN_POST_PROCESSOR_PRESENCE,
    ModelAvailability,
    PostProcessorPresence,
)
from horde_worker_regen.process_management.resources.resource_budget import CommittedReserveLedger
from horde_worker_regen.process_management.scheduling.dispatch_affinity import utilities_lane_hold_expired
from horde_worker_regen.process_management.scheduling.workload_flow import (
    AlchemyFormDemand,
    UtilitiesLaneOutlook,
    WorkloadKind,
    capability_for_alchemy_form,
)
from horde_worker_regen.process_management.simulation._canned_scenarios import CannedAlchemySource
from horde_worker_regen.runtime_version import runtime_version
from horde_worker_regen.server_capabilities import server_supports_interrogation_form

if TYPE_CHECKING:
    from horde_worker_regen.bridge_data.data_model import reGenBridgeData
    from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
    from horde_worker_regen.process_management.lifecycle.shutdown_manager import ShutdownManager
    from horde_worker_regen.process_management.resources.run_metrics import WorkerRunMetrics


class _AlchemyPopRequest(AlchemyPopRequest):
    """AlchemyPopRequest with `forms` relaxed to plain strings.

    The worker offers beta post-processors (upscalers, face-fixers) by name ahead of the SDK release
    that lists them in `KNOWN_ALCHEMY_TYPES`, so `forms` must accept plain strings rather than round-trip
    through the published enum. The server validates the names, and unknown ones are withheld until it
    advertises them (see :func:`expand_offered_forms`).
    """

    forms: list[str]  # type: ignore[assignment]


class _AlchemyPopResponse(AlchemyJobPopResponse):
    """AlchemyJobPopResponse opted out of the SDK session's failure-cleanup tracking.

    The base class advertises `AlchemyJobSubmitRequest` as its failure-cleanup request but
    supplies only ``{"id": ...}`` as construction params, so the SDK client session raises a
    pydantic ValidationError (missing `result`/`state`) building the cleanup request, after
    the pop already succeeded server-side, silently dropping the popped forms. The
    coordinator submits faulted states itself, so the SDK's cleanup tracking is unwanted
    here regardless.
    """

    @override
    def ignore_failure(self) -> bool:
        """Opt out of cleanup tracking; the coordinator owns fault submission."""
        return True


class _AlchemySubmitRequest(AlchemyJobSubmitRequest):
    """AlchemyJobSubmitRequest with `result` as a dict.

    The wire format (matching the legacy alchemist and the live API) is a JSON object like
    ``{"caption": "..."}`` or ``{"RealESRGAN_x4plus": "R2"}``, despite the SDK's `str`
    annotation (which has a FIXME).
    """

    result: dict[str, object]  # type: ignore[assignment]


@dataclass(frozen=True)
class AlchemyFormStatus:
    """One active alchemy form projected for the dashboard's work-ledger and queue tables.

    Alchemy forms are the alchemist worker's unit of work, the analogue of an image job. This carries the
    fields those tables render: the form name (shown where an image job shows its model), the source image
    resolution (shown where an image job shows its W×H size), the lifecycle stage, and the process the form
    was dispatched to (when in flight).
    """

    form_id: str
    form: str
    stage: str
    """One of ``pending`` (popped, not yet dispatched), ``in_flight`` (dispatched, awaiting a result), or
    ``awaiting_submit`` (result in hand, queued for API submission)."""
    width: int | None
    height: int | None
    process_id: int | None
    additional_info: str | None = None


def required_capability(form: str) -> WorkerCapability:
    """Return the capability a process must declare to serve the given form.

    Thin alias over :func:`workload_flow.capability_for_alchemy_form`, which is the single source of truth
    for form-to-capability routing.
    """
    return capability_for_alchemy_form(form)


_ALCHEMY_CAPABILITIES: tuple[WorkerCapability, ...] = (
    WorkerCapability.ALCHEMY_GRAPH,
    WorkerCapability.ALCHEMY_CLIP,
    WorkerCapability.IMAGE_UTILITIES,
)
"""The capabilities alchemy forms dispatch to. Every process declaring one is pinned to a single card, so
these are also the cards alchemy admission and cost sampling consider."""

ALCHEMY_POP_REQUEST_TIMEOUT_SECONDS = 30.0
"""Maximum time an alchemy pop may occupy its coordinator loop.

The SDK session inherits aiohttp's much longer default request timeout. The coordinator is a gathered
main-loop task, so allowing that default to govern shutdown can keep the whole worker alive after every
child has already been reaped. Thirty seconds matches the image-generation pop bound and remains well above
normal Horde API latency.
"""

PENDING_FORM_DISPATCH_DEADLINE_SECONDS = 300.0
"""How long a popped form may wait for a process able to serve it before it is handed back faulted.

The alchemy pop answer carries no ttl of its own (``AlchemyJobPopResponse`` has only ``forms`` and
``skipped``), so the bound is the worker's. It sits at the ceiling the process lifecycle prices a lane's
return at (``SAFETY_READINESS_LATENCY_CEILING_SECONDS``), which covers a lane paused for reclaim, replaced
after a crash, or cold-starting its weights. A form still undispatchable past that is waiting on a lane the
worker's worst case says is not coming, and it holds a ``queue_size`` slot the pop gate counts, so holding
it forever costs the flow every later form too.

A form waiting for an image-utilities lane that is not loaded is bounded more tightly (see
:meth:`AlchemyCoordinator._utilities_lane_fault_cause`).
"""


class _UndispatchableCause(enum.StrEnum):
    """Why a popped form is handed back faulted without reaching a process."""

    DEADLINE_PASSED = "deadline_passed"
    """The dispatch deadline passed with no process able to take the form."""
    LANE_HOLD_EXPIRED = "lane_hold_expired"
    """The image-utilities lane was starting or down by policy for longer than the lane hold allows."""
    LANE_UNAVAILABLE = "lane_unavailable"
    """The image-utilities lane crashed, its start was refused, or it was disabled."""


def lane_bound_post_processor_candidates() -> list[str]:
    """Return every upscaler and face fixer the worker may offer, beta names gated on server support.

    Newly-added (beta) names are withheld until the server lists them: it rejects the whole pop if offered
    an unknown post-processor. The gate is fail-closed until probed, so the worker ships ahead of go-live
    and begins offering them within the probe TTL once the server catches up. The long-standing names are
    in every server's enum and are never gated. The beta names are offered straight from the worker-known
    set so the worker does not have to wait on an SDK release that lists them (the pop/submit wire models
    accept unknown names as plain strings; hordelib classifies them via its own SDK).
    """
    candidates: list[str] = []
    sdk_upscalers = [m.value for m in KNOWN_UPSCALERS if m != KNOWN_UPSCALERS.BACKEND_DEFAULT]
    extra_beta_upscalers = [u for u in sorted(WORKER_KNOWN_BETA_UPSCALERS) if u not in sdk_upscalers]
    for upscaler_value in (*sdk_upscalers, *extra_beta_upscalers):
        if upscaler_value in WORKER_KNOWN_BETA_UPSCALERS and not server_supports_interrogation_form(upscaler_value):
            continue
        candidates.append(upscaler_value)
    sdk_facefixers = [m.value for m in KNOWN_FACEFIXERS if m != KNOWN_FACEFIXERS.BACKEND_DEFAULT]
    extra_beta_facefixers = [f for f in sorted(WORKER_KNOWN_BETA_FACEFIXERS) if f not in sdk_facefixers]
    for facefixer_value in (*sdk_facefixers, *extra_beta_facefixers):
        if facefixer_value in WORKER_KNOWN_BETA_FACEFIXERS and not server_supports_interrogation_form(
            facefixer_value,
        ):
            continue
        candidates.append(facefixer_value)
    return candidates


def _lane_health_by_capability(
    *,
    utilities_lane_healthy: bool,
    post_process_lane_healthy: bool,
    clip_lane_healthy: bool,
) -> dict[WorkerCapability, bool]:
    """Return, per alchemy capability, whether a lane able to serve it is up."""
    return {
        WorkerCapability.ALCHEMY_GRAPH: post_process_lane_healthy,
        WorkerCapability.ALCHEMY_CLIP: clip_lane_healthy,
        WorkerCapability.IMAGE_UTILITIES: utilities_lane_healthy,
    }


def expand_offered_forms(
    bridge_data: reGenBridgeData,
    *,
    utilities_lane_healthy: bool = True,
    post_process_lane_healthy: bool = True,
    clip_lane_healthy: bool = True,
    annotation_types: frozenset[str] = frozenset(),
    presence: PostProcessorPresence = UNKNOWN_POST_PROCESSOR_PRESENCE,
) -> list[str]:
    """Expand the bridge-data `forms` config into the individual form names the API expects.

    "post-process" expands to every known upscaler, facefixer, and strip_background,
    mirroring the legacy alchemist. Caption requires the explicit BLIP opt-in.

    ``presence`` withholds a post-processor whose model the download process reports absent: an upscaler or
    face fixer missing from a known set, background removal without its weight, caption without its model.
    A part that is unknown withholds nothing, so config-only callers and workers without a download process
    keep offering what their configuration says.

    Every form is then withheld unless the lane that would serve it is up, keyed on the capability
    :func:`capability_for_alchemy_form` routes it to: upscalers and face-fixers on the post-processing lane,
    ``strip_background`` and ``annotation`` on the image-utilities lane, and the CLIP-stack forms (caption,
    interrogation, nsfw and the rest) on the safety process. None of the three has an alternative home, so an
    accepted form whose lane is down, held off the GPU to reclaim its context, or momentarily restarting could
    only strand. Offer and dispatch read the same routing, so the worker cannot advertise work it would then
    send nowhere. The image-utilities lane runs only while work needs it, so its flag reads "the lane serves or
    will serve once a popped form starts it" (:meth:`AlchemyCoordinator._utilities_lane_healthy`). The three
    flags default True for config-only callers that cannot read runtime process state. The pop path passes the
    live readings.

    ``strip_background`` additionally needs its lane provisioned at all (:func:`strip_background_available`),
    which is a property of the install rather than of the running process.
    """
    offered: list[str] = []
    configured = configured_alchemy_forms(bridge_data.forms)

    if (
        KNOWN_ALCHEMY_FORMS.caption in configured
        and bridge_data.alchemy_caption_enabled
        and presence.caption is not False
    ):
        offered.append(KNOWN_ALCHEMY_FORMS.caption.value)
    if KNOWN_ALCHEMY_FORMS.interrogation in configured:
        offered.append(KNOWN_ALCHEMY_FORMS.interrogation.value)
    if KNOWN_ALCHEMY_FORMS.nsfw in configured:
        offered.append(KNOWN_ALCHEMY_FORMS.nsfw.value)
    # vectorize needs both vtracer (the worker-only `vectorize` extra) AND a server that lists the
    # form: a lean install would fault on it, and a server that does not yet support it rejects the
    # whole pop. The server gate is fail-closed until probed, so the worker can ship ahead of the
    # server's go-live and only begins offering the form once the server advertises it.
    if (
        VECTORIZE_FORM_NAME in configured
        and vectorize_available()
        and server_supports_interrogation_form(VECTORIZE_FORM_NAME)
    ):
        offered.append(VECTORIZE_FORM_NAME)
    # palette is pure-Pillow (no optional dep), so it gates only on the server advertising the form;
    # the gate is fail-closed until probed, so the worker ships ahead of the server's go-live.
    if PALETTE_FORM_NAME in configured and server_supports_interrogation_form(PALETTE_FORM_NAME):
        offered.append(PALETTE_FORM_NAME)
    # describe needs the worker-only `describe` extra (blurhash/imagehash) AND a server that lists the
    # form, mirroring vectorize: a lean install faults on it, an unaware server rejects the whole pop.
    if (
        DESCRIBE_FORM_NAME in configured
        and describe_available()
        and server_supports_interrogation_form(DESCRIBE_FORM_NAME)
    ):
        offered.append(DESCRIBE_FORM_NAME)
    # aesthetic is a CLIP-stack form (safety process), always runnable when a safety process is up, so
    # like palette it gates only on the server advertising the form (fail-closed until probed). Its
    # one-time predictor-weight download happens lazily in the safety process on first use.
    if AESTHETIC_FORM_NAME in configured and server_supports_interrogation_form(AESTHETIC_FORM_NAME):
        offered.append(AESTHETIC_FORM_NAME)
    if (
        KNOWN_ALCHEMY_FORMS.annotation in configured
        and annotation_types
        and server_supports_interrogation_form(KNOWN_ALCHEMY_FORMS.annotation.value)
    ):
        offered.append(KNOWN_ALCHEMY_FORMS.annotation.value)
    if KNOWN_ALCHEMY_FORMS.post_process in configured:
        # Each lane-bound post-processor is dropped on its own while its model is known to be missing; the
        # lane-health rule below drops the family together when nothing can run them.
        offered.extend(
            name
            for name in lane_bound_post_processor_candidates()
            if presence.lane_bound is None or name in presence.lane_bound
        )
        # Background removal needs its own weight on disk as well as the lane, so it is dropped on its own
        # while that weight is missing. Unlike image-generation post-processing, alchemy forms are
        # enumerated per-form, so this granular drop is possible.
        strip_background_servable = strip_background_available() and presence.strip_background is not False
        if strip_background_servable:
            offered.extend(m.value for m in KNOWN_MISC_POST_PROCESSORS)
        else:
            offered.extend(m.value for m in KNOWN_MISC_POST_PROCESSORS if not is_strip_background_form(m.value))

    lane_health = _lane_health_by_capability(
        utilities_lane_healthy=utilities_lane_healthy,
        post_process_lane_healthy=post_process_lane_healthy,
        clip_lane_healthy=clip_lane_healthy,
    )
    return [name for name in offered if lane_health.get(capability_for_alchemy_form(name), True)]


class AlchemyHeadroomEstimator:
    """Predicts whether the worker has the VRAM headroom to take on another alchemy form.

    Tracks a rolling window of the VRAM cost actually observed while recent alchemy forms
    ran (the drop in free VRAM measured between the idle baseline and the low-water mark
    during the run) and predicts the next form's cost as the median of those observations,
    never below a configured floor. The coordinator pops alchemy only when measured free
    VRAM covers the prediction. Observed durations are tracked purely for reporting.

    Cold start (no observations yet) falls back to the configured floor, so behavior is
    bounded by configuration until real measurements accumulate.
    """

    _observed_costs_mb: deque[float]
    _observed_durations_s: deque[float]

    def __init__(self, *, sample_window: int = 16) -> None:
        """Initialize with empty observation windows of the given size."""
        self._observed_costs_mb = deque(maxlen=sample_window)
        self._observed_durations_s = deque(maxlen=sample_window)

    def predicted_cost_mb(self, floor_mb: float) -> float:
        """Return the predicted VRAM cost (MB) of the next alchemy form, never below the floor."""
        if not self._observed_costs_mb:
            return floor_mb
        return max(floor_mb, statistics.median(self._observed_costs_mb))

    def fits(self, *, free_vram_mb: float, floor_mb: float) -> bool:
        """Return True if the measured free VRAM covers the predicted cost."""
        return free_vram_mb >= self.predicted_cost_mb(floor_mb)

    @property
    def median_duration_s(self) -> float | None:
        """Return the median observed alchemy form duration, or None before any observation."""
        if not self._observed_durations_s:
            return None
        return statistics.median(self._observed_durations_s)

    def record_run(self, *, vram_cost_mb: float | None, duration_s: float | None) -> None:
        """Record one completed alchemy run's observed VRAM cost and/or duration.

        Non-positive or missing samples are ignored so a noisy measurement (e.g. VRAM freed
        by other work during the run) cannot drag the prediction below a real cost.
        """
        if vram_cost_mb is not None and vram_cost_mb > 0:
            self._observed_costs_mb.append(vram_cost_mb)
        if duration_s is not None and duration_s > 0:
            self._observed_durations_s.append(duration_s)


class AlchemyCoordinator:
    """Owns the alchemy job lifecycle in the main process: pop -> dispatch -> submit."""

    _state: WorkerState
    _process_map: ProcessMap
    _job_tracker: JobTracker
    _reserve_ledger: CommittedReserveLedger
    _shutdown_manager: ShutdownManager
    _runtime_config: RuntimeConfig
    _api_sessions: ApiSessions

    _annotation_types_provider: Callable[[], frozenset[str] | None] | None = None
    """Class-level default so a coordinator built without its constructor offers no annotation types."""
    _utilities_lane_outlook_provider: Callable[[], UtilitiesLaneOutlook] | None = None
    """Class-level default so a coordinator built without its constructor offers and waits for a loaded lane only."""
    _safety_replacement_armed_provider: Callable[[], bool] | None = None
    """Class-level default so a coordinator built without its constructor does not hold a CLIP form back."""
    _model_availability: ModelAvailability | None = None
    """Class-level default so a coordinator built without its constructor withholds nothing for presence."""
    _withheld_post_processors: frozenset[str] = frozenset()
    """The lane-bound post-processors last withheld for a missing model; logged when it changes."""

    _pending_forms: deque[AlchemyFormSpec]
    _pending_form_deadlines: dict[str, float]
    """form_id -> the monotonic instant past which a still-undispatchable form is faulted back to the horde.

    Monotonic so a system clock correction cannot expire a form early or hold one forever. An entry lives
    exactly as long as its form sits in ``_pending_forms``."""
    _in_flight: dict[str, AlchemyFormSpec]
    """Forms dispatched to a child process, keyed by form_id, awaiting a result message."""
    _in_flight_card: dict[str, int]
    """form_id -> the ``device_index`` of the process the form was dispatched to.

    Recorded at dispatch rather than looked up later, so a form whose process has since gone is still
    attributed to the card it ran on. A form absent here has no known card and is charged (and sampled)
    against every card."""
    _in_flight_owner: dict[str, tuple[int, int]]
    """form_id -> the (process_id, process_launch_identifier) the form was dispatched to.

    A result arrives only from the exact launch the form was sent to, so this lets the reaper tell a
    form whose owning process has died (its result will never come) from one that is merely still running.
    """
    _in_flight_dispatched_at: dict[str, float]
    """form_id -> the monotonic instant the form was sent to its process.

    A placement move ends the safety process only after the CLIP form it is running returns, and the wait is
    bounded by ``process_timeout`` from this instant (:meth:`in_flight_form_ages`). The pop instant would charge
    the form's time in the queue against that bound."""
    _pending_submits: deque[PendingAlchemySubmitJob]
    _form_time_popped: dict[str, float]
    _abandoned_form_ids: frozenset[str] = frozenset()
    """Canned forms dropped while a child was still running them; their late results are discarded.

    Without this a result arriving after the next scenario is installed would be submitted and counted
    against that scenario's forms."""

    _estimator: AlchemyHeadroomEstimator
    _free_vram_baseline_mb: dict[int | None, float]
    """Per card, the free VRAM (MB) sampled while no alchemy was in flight on it; the cost baseline.

    Keyed by device index so a form's observed cost is measured against the fluctuations of the card it ran
    on. The ``None`` key is the worker-wide reading, used while no capable process reports a card."""
    _min_free_vram_mb: dict[int | None, float]
    """Per card, the low-water mark of free VRAM (MB) seen while that card had a form in flight."""

    _last_pop_time: float
    _pop_hold_until: float
    _pop_frequency: float
    _error_pop_frequency: float
    _loop_interval: float

    def __init__(
        self,
        *,
        state: WorkerState,
        process_map: ProcessMap,
        job_tracker: JobTracker,
        shutdown_manager: ShutdownManager,
        runtime_config: RuntimeConfig,
        api_sessions: ApiSessions,
        reserve_ledger: CommittedReserveLedger | None = None,
        canned_alchemy_source: CannedAlchemySource | None = None,
        run_metrics: WorkerRunMetrics | None = None,
        annotation_types_provider: Callable[[], frozenset[str] | None] | None = None,
        model_availability: ModelAvailability | None = None,
        utilities_lane_outlook_provider: Callable[[], UtilitiesLaneOutlook] | None = None,
        safety_replacement_armed_provider: Callable[[], bool] | None = None,
    ) -> None:
        """Initialize with the shared main-process collaborators.

        Args:
            state: The shared worker state.
            process_map: The shared process map.
            job_tracker: The image job tracker (consulted for the fairness/contention policy).
            shutdown_manager: The shutdown manager.
            runtime_config: Holds the current bridge configuration snapshot.
            api_sessions: The API session holder.
            reserve_ledger: The shared committed-VRAM/RAM ledger image generation also uses, so the two
                flows account for one another's in-flight cost and cannot over-commit the device. When
                ``None`` (unit tests driving the coordinator alone) a private ledger is created.
            canned_alchemy_source: When set, forms come from this source and submits are
                recorded locally instead of touching the API (harness/benchmark mode).
            run_metrics: The shared run-metrics aggregator. Each finished form is recorded here (its name,
                pop->submit timing, and outcome) so alchemy gets the same recent-jobs and rollup
                observability image generation has. ``None`` (unit tests) disables that recording.
            annotation_types_provider: Return the control types the annotation offer may carry now, or None when
                no lane has reported a servable set this session, which counts as image-utilities lane demand.
            model_availability: The shared on-disk availability, read for which post-processors are present
                so a form whose model is missing is not offered. ``None`` (unit tests) withholds nothing.
            utilities_lane_outlook_provider: Return whether a lane-bound form may wait for the image-utilities
                lane. ``None`` (unit tests) offers and waits for a loaded lane only.
            safety_replacement_armed_provider: Return whether a safety replacement is armed
                (:attr:`ProcessLifecycleManager.safety_replacement_armed`). While it is, CLIP forms are not sent to
                a safety process. With ``None`` (unit tests) forms are not held back.
        """
        self._state = state
        self._process_map = process_map
        self._job_tracker = job_tracker
        self._reserve_ledger = reserve_ledger if reserve_ledger is not None else CommittedReserveLedger()
        self._shutdown_manager = shutdown_manager
        self._runtime_config = runtime_config
        self._api_sessions = api_sessions
        self._canned_alchemy_source = canned_alchemy_source
        self._run_metrics = run_metrics
        self._annotation_types_provider = annotation_types_provider
        self._model_availability = model_availability
        self._utilities_lane_outlook_provider = utilities_lane_outlook_provider
        self._safety_replacement_armed_provider = safety_replacement_armed_provider
        self._withheld_post_processors = frozenset()
        self.num_canned_forms_completed = 0
        self.num_canned_forms_faulted = 0
        self.num_forms_popped = 0
        """Cumulative forms popped from the API (or taken from the canned source) this session."""
        self.num_forms_submitted = 0
        """Cumulative forms successfully submitted to the API (or recorded in canned mode) this session."""
        self.num_forms_faulted = 0
        """Cumulative forms that permanently faulted (stale/invalid/unrecoverable) this session."""

        self._pending_forms = deque()
        self._pending_form_deadlines = {}
        self._in_flight = {}
        self._in_flight_card = {}
        self._in_flight_owner = {}
        self._in_flight_dispatched_at = {}
        self._pending_submits = deque()
        self._form_time_popped = {}
        self._form_resolution: dict[str, tuple[int, int] | None] = {}
        """Source-image (width, height) per form_id, decoded once at pop, for the dashboard size column.

        None for a form whose image could not be decoded. Pruned to the live forms each projection."""

        self._estimator = AlchemyHeadroomEstimator()
        self._free_vram_baseline_mb = {}
        self._min_free_vram_mb = {}

        self._last_pop_time = 0.0
        """When the flow last asked the horde for forms; 0.0 before it has asked at all.

        The instant itself, never moved forward to hold the next pop off: the whole-worker "last pop"
        figure reads it, and a pop time in the future would read as a worker that popped before it
        started."""
        self._pop_hold_until = 0.0
        """Instant before which no pop is attempted, set by a pop that could not be completed."""
        self._pop_backoff_reported = False
        """Whether the current error-backoff spell has been recorded on the event ring.

        A spell can be extended by any number of failed pops and is left by the first pop that goes out
        after it expires, so the ring gets one entry and one exit rather than one per attempt."""
        self._pop_frequency = 4.0
        self._error_pop_frequency = 15.0
        self._loop_interval = 1.0

        # Last skipped-reasons snapshot actually logged when no forms were available, so the "No alchemy
        # forms available" line is edge-triggered: it fires only when the reasons change (or a pop that did
        # find forms intervenes), never once per empty pop at steady state.
        self._last_logged_no_forms_skipped: dict[str, object] | None = None
        self._maintenance_hold_logged = False

    @property
    def kind(self) -> WorkloadKind:
        """The workload flow this coordinator runs (satisfies the ``FlowCoordinator`` protocol)."""
        return WorkloadKind.ALCHEMY

    @property
    def num_in_flight(self) -> int:
        """Forms popped, dispatched, or awaiting submission (the flow's total live work units)."""
        return len(self._pending_forms) + len(self._in_flight) + len(self._pending_submits)

    @property
    def last_pop_time(self) -> float:
        """When this flow last asked the horde for forms, or 0.0 before it has asked at all.

        The whole-worker "last pop" figure is the most recent pop across every flow, and on an
        alchemist-only worker this is the only flow that pops.
        """
        return self._last_pop_time

    @property
    def num_forms_pending(self) -> int:
        """Forms popped from the API but not yet dispatched to a child process."""
        return len(self._pending_forms)

    @property
    def num_forms_in_flight(self) -> int:
        """Forms dispatched to a child process, awaiting a result message."""
        return len(self._in_flight)

    @property
    def num_graph_forms_waiting_or_running(self) -> int:
        """Graph-backed forms still waiting for or occupying the shared post-processing lane."""
        pending = sum(
            1 for spec in self._pending_forms if required_capability(spec.form) is WorkerCapability.ALCHEMY_GRAPH
        )
        running = sum(
            1 for spec in self._in_flight.values() if required_capability(spec.form) is WorkerCapability.ALCHEMY_GRAPH
        )
        return pending + running

    @property
    def num_forms_awaiting_submit(self) -> int:
        """Forms with a result, waiting for API submission."""
        return len(self._pending_submits)

    def utilities_form_demand(self) -> AlchemyFormDemand:
        """Return this flow's part of the image-utilities lane's demand, as plain form names.

        ``waiting`` is every form pending dispatch or in flight. Which of them run on the lane is read by
        :func:`~horde_worker_regen.process_management.scheduling.workload_flow.utilities_lane_demand`.
        ``annotation_set_unlearned`` holds when :func:`expand_offered_forms` would offer annotation with every
        lane up and every control type servable, and the annotation provider reports that no lane has reported a
        servable set this session. The offer cannot list control types until the lane runs once.
        """
        waiting = tuple(spec.form for spec in self._pending_forms) + tuple(
            spec.form for spec in self._in_flight.values()
        )
        return AlchemyFormDemand(annotation_set_unlearned=self._annotation_set_unlearned(), waiting=waiting)

    def _annotation_set_unlearned(self) -> bool:
        """Return whether the alchemist offers annotation and no lane has reported a servable set to carry."""
        bridge_data = self.bridge_data
        if bridge_data.alchemist is not True or self._annotation_types_provider is None:
            return False
        annotation_configured = KNOWN_ALCHEMY_FORMS.annotation.value in expand_offered_forms(
            bridge_data,
            annotation_types=CLASSIC_CONTROL_TYPES | EXTENDED_CONTROL_TYPES,
            presence=self._post_processor_presence(),
        )
        return annotation_configured and self._annotation_types_provider() is None

    @staticmethod
    def _decode_image_resolution(source_image_bytes: bytes) -> tuple[int, int] | None:
        """Return the (width, height) of an encoded source image, or None if it cannot be read.

        Only the image header is parsed (Pillow defers pixel decode), so this is cheap. Any failure
        (malformed data, unknown format) yields None so a form still shows in the tables without a size.
        """
        try:
            import io

            import PIL.Image

            with PIL.Image.open(io.BytesIO(source_image_bytes)) as image:
                return (image.width, image.height)
        except Exception:
            return None

    def active_form_statuses(self) -> list[AlchemyFormStatus]:
        """Project the live alchemy forms for the dashboard work-ledger and queue tables.

        Returns one :class:`AlchemyFormStatus` per form currently pending, in flight, or awaiting submit,
        in pipeline order. Also prunes the resolution cache to the live forms so it cannot grow unbounded
        across a long session.
        """
        statuses: list[AlchemyFormStatus] = []

        for spec in self._pending_forms:
            width, height = self._form_resolution.get(spec.form_id) or (None, None)
            statuses.append(
                AlchemyFormStatus(
                    spec.form_id,
                    spec.form,
                    "pending",
                    width,
                    height,
                    None,
                    additional_info=spec.control_type,
                )
            )

        for form_id, spec in self._in_flight.items():
            width, height = self._form_resolution.get(form_id) or (None, None)
            owner = self._in_flight_owner.get(form_id)
            statuses.append(
                AlchemyFormStatus(
                    form_id,
                    spec.form,
                    "in_flight",
                    width,
                    height,
                    owner[0] if owner else None,
                    additional_info=spec.control_type,
                ),
            )

        for submit in self._pending_submits:
            width, height = self._form_resolution.get(submit.form_id) or (None, None)
            # The result message carries no control type, and the form's spec left the tracking maps when
            # its result arrived; the row states only what the submit record itself knows.
            statuses.append(
                AlchemyFormStatus(
                    submit.form_id,
                    submit.result_message.form,
                    "awaiting_submit",
                    width,
                    height,
                    None,
                ),
            )

        live_ids = {status.form_id for status in statuses}
        for stale_id in [form_id for form_id in self._form_resolution if form_id not in live_ids]:
            self._form_resolution.pop(stale_id, None)

        return statuses

    def set_canned_alchemy_source(self, source: CannedAlchemySource | None) -> None:
        """Swap the canned alchemy source at runtime and reset its per-level counters."""
        self._canned_alchemy_source = source
        self.num_canned_forms_completed = 0
        self.num_canned_forms_faulted = 0

    def abandon_canned_forms(self) -> int:
        """Drop every pending, in-flight and awaiting-submit form of the installed canned scenario.

        A benchmark level that times out leaves forms behind, and the lane meant to serve them may never
        return. The level is already scored, so its leftovers are discarded rather than drained. Forms
        popped from the horde are owed back to it and are never dropped this way.

        Returns:
            The number of forms dropped.

        Raises:
            RuntimeError: If no canned alchemy source is installed.
        """
        if self._canned_alchemy_source is None:
            raise RuntimeError("only canned benchmark forms can be abandoned; horde forms are owed back to the horde")
        pending_ids = [spec.form_id for spec in self._pending_forms]
        submit_ids = [submit.form_id for submit in self._pending_submits]
        in_flight_ids = list(self._in_flight)
        self._abandoned_form_ids = self._abandoned_form_ids.union(in_flight_ids)
        for form_id in [*pending_ids, *submit_ids, *in_flight_ids]:
            self._form_time_popped.pop(form_id, None)
            self._form_resolution.pop(form_id, None)
        self._pending_forms.clear()
        self._pending_form_deadlines.clear()
        self._pending_submits.clear()
        self._in_flight.clear()
        self._in_flight_card.clear()
        self._in_flight_owner.clear()
        self._in_flight_dispatched_at.clear()
        return len(pending_ids) + len(submit_ids) + len(in_flight_ids)

    @property
    def bridge_data(self) -> reGenBridgeData:
        """Return the current bridge configuration."""
        return self._runtime_config.bridge_data

    # region pop

    def _should_pop(self) -> bool:
        """Return True when an alchemy pop is appropriate this cycle.

        Image work always wins contention. In concurrent mode alchemy may pop while image
        jobs are queued, but only into a spare process lane and only with VRAM headroom for
        a typical alchemy form; otherwise it falls back to backfill (image queue empty).
        """
        bridge_data = self.bridge_data
        if not bridge_data.alchemist:
            return False
        if self._state.workload_intake_paused:
            return False
        if self._state.gpu_torch_incompatible:
            # The installed PyTorch cannot run this GPU; alchemy forms would fail the same way. Don't pop.
            return False
        if self._state.accelerator_unusable:
            # The device refuses work, and an alchemy form reaches it the same way an image job does.
            return False
        if len(self._pending_forms) + len(self._in_flight) >= max(bridge_data.queue_size, 1):
            return False
        if len(self._in_flight) >= max(bridge_data.alchemy_max_concurrency, 1):
            return False
        now = time.time()
        if now < self._pop_hold_until:
            return False
        if (now - self._last_pop_time) < self._pop_frequency:
            return False

        offered = expand_offered_forms(
            bridge_data,
            utilities_lane_healthy=self._utilities_lane_healthy(),
            post_process_lane_healthy=self._post_process_lane_healthy(),
            clip_lane_healthy=self._clip_lane_healthy(),
            annotation_types=self._annotation_types(),
            presence=self._post_processor_presence(),
        )
        if not offered:
            return False

        # Don't pop work no process can currently take. strip_background runs on the image-utilities lane,
        # so that lane counts as a place work can land alongside the graph and CLIP lanes, and so does a lane
        # coming up, since a popped lane form starts it.
        graph_available = self._process_map.get_first_available(WorkerCapability.ALCHEMY_GRAPH) is not None
        clip_available = self._process_map.get_first_available(WorkerCapability.ALCHEMY_CLIP) is not None
        utilities_available_lane = (
            self._process_map.get_first_available(WorkerCapability.IMAGE_UTILITIES) is not None
            or self._utilities_lane_coming_up()
        )
        if not (graph_available or clip_available or utilities_available_lane):
            return False

        # Legacy backfill: only pop when the image queue is fully drained.
        if not bridge_data.alchemy_allow_concurrent:
            return len(self._job_tracker.jobs_pending_inference) == 0

        # Concurrent mode: graph forms share a GPU-bearing lane with image work's post-processing tail, so
        # only pop them while image generation has a spare dispatch lane. CLIP-only forms run on the safety
        # process and don't contend for image lanes, so they skip this check.
        offers_graph = any(required_capability(form) is WorkerCapability.ALCHEMY_GRAPH for form in offered)
        if offers_graph and not self._has_spare_image_lane():
            return False

        return self._has_vram_headroom() and self._has_ram_headroom()

    def _utilities_lane_healthy(self) -> bool:
        """Return True when an image-utilities lane process is up and past startup, or the lane will serve.

        Gates the lane-bound offers (``strip_background``, and ``annotation`` together with its control types)
        at pop time. Neither form has an in-graph fallback. The lane runs only while work needs it, and a popped
        form is that work, so the offer also stands while the lane is starting or down by policy and the demand
        driver starts it on the next tick. A paused, crashed, refused or disabled lane withholds the offer.
        """
        return self._process_map.num_loaded_utilities_processes() > 0 or self._utilities_lane_outlook() is (
            UtilitiesLaneOutlook.WILL_SERVE
        )

    def _utilities_lane_outlook(self) -> UtilitiesLaneOutlook | None:
        """Return whether a lane-bound form may wait for the image-utilities lane, or None without a provider."""
        if self._utilities_lane_outlook_provider is None:
            return None
        return self._utilities_lane_outlook_provider()

    def _utilities_lane_coming_up(self) -> bool:
        """Return True when no image-utilities lane is loaded and one will serve once it starts."""
        return (
            self._process_map.num_loaded_utilities_processes() == 0
            and self._utilities_lane_outlook() is UtilitiesLaneOutlook.WILL_SERVE
        )

    def _post_process_lane_healthy(self) -> bool:
        """Return True when a dedicated post-processing lane process is up and past startup.

        Gates the upscaler and face-fixer offers at pop time: the lane is the only place those forms run, so
        they must not be advertised while none is up, whether the lane is held off the GPU to reclaim its
        context or is momentarily restarting.
        """
        return self._process_map.num_loaded_post_process_processes() > 0

    def _clip_lane_healthy(self) -> bool:
        """Return True when a process able to run the CLIP stack is up and past startup.

        Gates the caption, interrogation, nsfw and other CLIP-family offers at pop time. The safety process
        is the only declarer of ``ALCHEMY_CLIP``, so its loaded count is that lane's reading, read the same
        way the graph and utilities lanes read theirs.
        """
        return self._process_map.num_loaded_safety_processes() > 0

    def _annotation_types(self) -> frozenset[str]:
        """Return the servable annotation control types the pop request can carry.

        The provider surfaces whatever the live utilities lanes report as annotatable. That raw set is
        narrowed to ``KNOWN_ANNOTATION_CONTROL_TYPES`` here because the pop request field is typed as a list
        of that enum and is built ahead of the pop's own error handling, so a control type the enum cannot
        name would raise a validation error (crash-looping the pop loop) rather than a handled skip. An empty
        result withholds the form entirely: the server reads an absent or empty ``annotation_types`` as
        matching every type, so offering the form without a servable, nameable type would draw work no lane
        here can produce. A provider that returns None (no set reported yet) withholds the form the same way.
        """
        if self._annotation_types_provider is None:
            return frozenset()
        servable = self._annotation_types_provider()
        if servable is None:
            return frozenset()
        nameable = {member.value for member in KNOWN_ANNOTATION_CONTROL_TYPES}
        return frozenset(control_type for control_type in servable if control_type in nameable)

    def _post_processor_presence(self) -> PostProcessorPresence:
        """Return which post-processors the download process reports on disk; unknown withholds nothing."""
        if self._model_availability is None:
            return UNKNOWN_POST_PROCESSOR_PRESENCE
        return self._model_availability.post_processor_presence

    def _note_withheld_post_processors(self, presence: PostProcessorPresence) -> None:
        """Log once each time the set of post-processors withheld for a missing model changes."""
        if presence.lane_bound is None:
            withheld: frozenset[str] = frozenset()
        else:
            withheld = frozenset(
                name for name in lane_bound_post_processor_candidates() if name not in presence.lane_bound
            )
        if withheld == self._withheld_post_processors:
            return
        self._withheld_post_processors = withheld
        if withheld:
            logger.info(
                f"Alchemy: withholding {len(withheld)} post-processor(s) whose model is not on disk yet: "
                f"{', '.join(sorted(withheld))}",
            )
        else:
            logger.info("Alchemy: every configured post-processor's model is on disk; all are offered.")

    def _has_spare_image_lane(self) -> bool:
        """Return True if an idle inference lane exists beyond what queued image jobs need.

        The rule keeps graph alchemy from crowding image work, so it holds nothing back on a worker that
        serves no image generation, which starts no inference lane for there to be a spare one of.
        """
        if WorkloadKind.IMAGE_GENERATION not in enabled_workloads(self.bridge_data):
            return True
        idle_image_lanes = sum(
            1 for p in self._process_map.get_capable_processes(WorkerCapability.IMAGE_GEN) if p.can_accept_job()
        )
        undispatched_image_jobs = max(
            0,
            len(self._job_tracker.jobs_pending_inference) - len(self._job_tracker.jobs_in_progress),
        )
        return idle_image_lanes > undispatched_image_jobs

    def _candidate_cards(self, capability: WorkerCapability) -> list[int]:
        """Return the device indices of the processes declaring the capability, in process-map order."""
        cards: list[int] = []
        for process_info in self._process_map.get_capable_processes(capability):
            if process_info.device_index not in cards:
                cards.append(process_info.device_index)
        return cards

    def _reserved_against_card_mb(self, device_index: int | None) -> float:
        """Return the committed VRAM (MB) chargeable to one card.

        The shared ledger is worker-wide and records no card, so every other flow's commitment is charged
        against each card: that is the conservative reading, and the only one available. Alchemy's own holds
        are the exception, because the card each form was dispatched to is known: a form running on another
        card is not charged here. A form with no known card stays charged against every card. The per-form
        figure mirrors what :meth:`_sync_reserve_ledger` publishes, so the subtraction cannot exceed the
        ledger's own alchemy total.
        """
        total_mb = self._reserve_ledger.total_vram_mb()
        if device_index is None:
            return total_mb
        predicted_mb = self._estimator.predicted_cost_mb(float(self.bridge_data.alchemy_vram_headroom_mb))
        elsewhere_mb = sum(
            predicted_mb
            for form_id, spec in self._in_flight.items()
            if required_capability(spec.form) is WorkerCapability.ALCHEMY_GRAPH
            and self._in_flight_card.get(form_id) not in (None, device_index)
        )
        return total_mb - elsewhere_mb

    def _card_has_headroom(self, device_index: int | None) -> bool:
        """Return True if one card's *effective* free VRAM covers a typical alchemy form (per the estimator).

        Effective free is that card's measured free VRAM minus what :meth:`_reserved_against_card_mb` charges
        against it, so a form is not admitted against VRAM another flow is about to claim. ``None`` asks the
        worker-wide question (the most conservative free reading across every card, against the whole ledger).
        A card with no VRAM telemetry of its own defers to that worker-wide reading.
        """
        free_vram_mb = self._process_map.get_free_vram_mb(device_index=device_index)
        if free_vram_mb is None:
            if device_index is not None:
                return self._card_has_headroom(None)
            # No VRAM telemetry yet (cold start or CPU-only): fall back to backfill.
            return len(self._job_tracker.jobs_pending_inference) == 0
        return self._estimator.fits(
            free_vram_mb=free_vram_mb - self._reserved_against_card_mb(device_index),
            floor_mb=float(self.bridge_data.alchemy_vram_headroom_mb),
        )

    def _admissible_process(self, capability: WorkerCapability) -> HordeProcessInfo | None:
        """Return an available process for the capability sitting on a card with the VRAM headroom, or None.

        Each candidate card is judged on its own effective free VRAM, so on a multi-GPU host one starved card
        cannot withhold work the roomy cards can serve. This is the single selection the admission gate and
        dispatch share: the card whose headroom admitted the form is the card the form is placed on. None means
        either that no available capable process sits on a card that fits, or that no capable process reports a
        card at all; callers fall back to the worker-wide reading.
        """
        for device_index in self._candidate_cards(capability):
            process_info = self._process_map.get_first_available(capability, device_index=device_index)
            if process_info is not None and self._card_has_headroom(device_index):
                return process_info
        return None

    def _has_vram_headroom(self) -> bool:
        """Return True if some card can physically take another alchemy form (per the estimator).

        A card qualifies when it has an available process capable of serving an alchemy form and its effective
        free VRAM covers the estimator's requirement. On a single-card worker this is the worker-wide check; on
        a multi-GPU host it admits as long as one card has both a lane and the room. Before any capable process
        reports a card, the worker-wide reading decides.
        """
        capable_cards_known = False
        for capability in _ALCHEMY_CAPABILITIES:
            if self._candidate_cards(capability):
                capable_cards_known = True
            if self._admissible_process(capability) is not None:
                return True
        return False if capable_cards_known else self._card_has_headroom(None)

    def _has_ram_headroom(self) -> bool:
        """Return True if effective available system RAM clears the alchemy RAM floor.

        Graph forms keep weights resident in RAM and could push a memory-resident worker into paging, so
        alchemy is held back when available RAM runs low. Effective available RAM subtracts the shared
        ledger's committed RAM. When the floor is zero or RAM cannot be read, this does not gate.
        """
        floor_mb = float(self.bridge_data.alchemy_ram_headroom_mb)
        if floor_mb <= 0:
            return True
        available_ram_mb = self._measured_available_ram_mb()
        if available_ram_mb is None:
            return True
        return (available_ram_mb - self._reserve_ledger.total_ram_mb()) >= floor_mb

    @staticmethod
    def _measured_available_ram_mb() -> float | None:
        """The measured system-wide available RAM (MB), or None if it cannot be read."""
        try:
            return psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            return None

    def _sampled_cards(self) -> list[int | None]:
        """Return the cards the estimator samples: every card an alchemy form can land on, else worker-wide."""
        cards: list[int | None] = []
        for capability in _ALCHEMY_CAPABILITIES:
            for device_index in self._candidate_cards(capability):
                if device_index not in cards:
                    cards.append(device_index)
        return cards or [None]

    def _card_has_in_flight(self, device_index: int | None) -> bool:
        """Return True when a form is in flight on the given card.

        A form whose card is unknown counts against every card, so an unattributable form cannot let a
        baseline be re-sampled while alchemy is still drawing VRAM.
        """
        if device_index is None:
            return bool(self._in_flight)
        return any(self._in_flight_card.get(form_id) in (None, device_index) for form_id in self._in_flight)

    def _sample_vram(self) -> None:
        """Track each card's free-VRAM baseline and in-flight low-water mark for the cost estimator."""
        for device_index in self._sampled_cards():
            free_vram_mb = self._process_map.get_free_vram_mb(device_index=device_index)
            if free_vram_mb is None:
                continue
            if self._card_has_in_flight(device_index):
                previous_mb = self._min_free_vram_mb.get(device_index)
                self._min_free_vram_mb[device_index] = (
                    free_vram_mb if previous_mb is None else min(previous_mb, free_vram_mb)
                )
            else:
                self._free_vram_baseline_mb[device_index] = free_vram_mb
                self._min_free_vram_mb.pop(device_index, None)

    async def _download_source_image(self, source_image: str) -> bytes:
        """Return the form's source image as raw bytes, downloading it if it is a URL.

        The horde API delivers a non-URL source image as a base64 string, so that case is decoded to
        bytes here; a URL yields its bytes directly.
        """
        if not source_image.startswith(("http://", "https://")):
            return base64.b64decode(source_image)

        async with self._api_sessions.require_aiohttp_session().get(
            yarl.URL(source_image, encoded=True),
            timeout=aiohttp.ClientTimeout(total=15),
        ) as response:
            response.raise_for_status()
            return await response.read()

    def _canned_alchemy_pop(self) -> None:
        """Take the next form from the canned source, honoring the same pop policy as the API path."""
        assert self._canned_alchemy_source is not None
        if not self._should_pop():
            return

        self._last_pop_time = time.time()
        spec = self._canned_alchemy_source.next_form()
        if spec is None:
            return

        self._form_time_popped[spec.form_id] = time.time()
        self._form_resolution[spec.form_id] = self._decode_image_resolution(spec.source_image_bytes)
        self._queue_pending_form(spec)
        logger.opt(colors=True).info(
            "<fg #34c0eb>Popped canned alchemy form {} ({})</>",
            spec.form_id,
            spec.form,
        )

    def _enter_pop_error_backoff(self) -> None:
        """Hold off the next pop by the error interval after a pop that could not be completed.

        The hold arithmetic is what it has always been; the one addition is that the ring learns about the
        posture on the edge, so a run of failed pops reports backing off once rather than once per pop.
        """
        self._pop_hold_until = time.time() + self._error_pop_frequency
        if self._pop_backoff_reported:
            return
        self._pop_backoff_reported = True
        if self._run_metrics is not None:
            self._run_metrics.record_event(
                WorkerEventKind.POP_BACKOFF_ENTERED,
                workload=WorkloadKind.ALCHEMY,
                duration_seconds=self._error_pop_frequency,
            )

    def _note_pop_resumed(self) -> None:
        """Record that a pop is going out again, on the first one after an error hold expired."""
        if not self._pop_backoff_reported:
            return
        self._pop_backoff_reported = False
        if self._run_metrics is not None:
            self._run_metrics.record_event(WorkerEventKind.POP_BACKOFF_LEFT, workload=WorkloadKind.ALCHEMY)

    def _handle_pop_error_response(self, response: RequestErrorResponse) -> bool:
        """Log an alchemy pop error with guidance for the common causes, and return whether it is one.

        A worker in maintenance is refused with ``WorkerMaintenance`` and the operator's own message as
        the text, so it is recognised by the return code. That is a deliberate operator state in which
        the horde still hands the owner's forms to this worker's pops, so it is announced once, repeats
        stay at TRACE, and False is returned: backing off would only make the worker slower than every
        other one to reach the forms it is still owed.
        """
        if response.rc == RC.WorkerMaintenance:
            if not self._maintenance_hold_logged:
                logger.info(
                    f"Alchemy pops are held: this worker is in maintenance on the horde ({response.message!r}). "
                    "Only its owner's requests reach it until maintenance is lifted.",
                )
                self._maintenance_hold_logged = True
            else:
                logger.trace(f"Alchemy pop refused while in maintenance: {response.message!r}")
            return False
        message_lower = response.message.lower()
        if "wrong credentials" in message_lower:
            logger.warning(f"Failed to pop alchemy job (Wrong Credentials): {response}")
            logger.error("Did you set a unique `alchemist_name` in bridgeData.yaml?")
            logger.error(
                "Alchemist worker names must be unique horde-wide and cannot reuse your `dreamer_name`. "
                "If you haven't used this name before, try changing it.",
            )
        else:
            logger.error(f"Failed to pop alchemy job (API Error): {response}")
        return True

    @logger.catch(reraise=True)
    async def api_alchemy_pop(self) -> None:
        """Pop alchemy forms from the API (or the canned source) when the pop policy allows it."""
        if self._canned_alchemy_source is not None:
            self._canned_alchemy_pop()
            self._state.alchemy_forms_in_flight = self.num_in_flight
            return

        # A dry run promises no API traffic, so with no canned source attached there is nothing to pop.
        # Compared against True because a mocked config reads every unset attribute as truthy.
        if self.bridge_data.dry_run_skip_api is True:
            return

        if not self._should_pop():
            return

        with self._state.track_capacity_pop():
            try:
                await self._pop_allowed_forms()
            finally:
                # Hand the drain to any accepted forms before the submit loop can suspend again.
                self._state.alchemy_forms_in_flight = self.num_in_flight

    async def _pop_allowed_forms(self) -> None:
        self._note_pop_resumed()
        self._last_pop_time = time.time()
        bridge_data = self.bridge_data

        annotation_types = self._annotation_types()
        presence = self._post_processor_presence()
        self._note_withheld_post_processors(presence)
        pop_request = _AlchemyPopRequest(
            apikey=bridge_data.api_key,
            name=bridge_data.alchemist_name,
            bridge_agent=f"AI Horde Worker reGen:{runtime_version()}:https://github.com/Haidra-Org/horde-worker-reGen",
            priority_usernames=bridge_data.priority_usernames,
            forms=expand_offered_forms(
                bridge_data,
                utilities_lane_healthy=self._utilities_lane_healthy(),
                post_process_lane_healthy=self._post_process_lane_healthy(),
                annotation_types=annotation_types,
                presence=presence,
            ),
            annotation_types=sorted(annotation_types) or None,
            amount=max(bridge_data.queue_size, 1),
            threads=1,
            max_tiles=min(max(bridge_data.max_power, 1), 256),
        )

        try:
            pop_response = await asyncio.wait_for(
                self._api_sessions.require_horde_client_session().submit_request(
                    pop_request,
                    _AlchemyPopResponse,
                ),
                timeout=ALCHEMY_POP_REQUEST_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning(
                f"Alchemy pop request timed out after {ALCHEMY_POP_REQUEST_TIMEOUT_SECONDS:.0f} seconds",
            )
            self._enter_pop_error_backoff()
            return
        except Exception as e:
            logger.warning(f"Failed to pop alchemy job (Unexpected Error): {e}")
            self._enter_pop_error_backoff()
            return

        if isinstance(pop_response, RequestErrorResponse):
            if self._handle_pop_error_response(pop_response):
                self._enter_pop_error_backoff()
            return

        if self._maintenance_hold_logged:
            logger.info("Alchemy pops resumed: the horde is accepting this worker's pops again.")
            self._maintenance_hold_logged = False

        if not pop_response.forms:
            skipped = pop_response.skipped.model_dump(exclude_defaults=True) if pop_response.skipped else {}
            if skipped != self._last_logged_no_forms_skipped:
                logger.debug(f"No alchemy forms available. (Skipped reasons: {skipped})")
                self._last_logged_no_forms_skipped = skipped
            return
        self._last_logged_no_forms_skipped = None

        for form in pop_response.forms:
            if form.id_ is None:
                logger.error(f"Popped alchemy form has no id: {form}")
                continue
            if form.source_image is None:
                logger.error(f"Popped alchemy form has no source image: {form}")
                continue
            try:
                source_image_bytes = await self._download_source_image(form.source_image)
            except Exception as e:
                logger.error(f"Failed to download alchemy source image for {form.id_}: {e}")
                self._pending_submits.append(
                    PendingAlchemySubmitJob(
                        result_message=HordeAlchemyResultMessage(
                            process_id=-1,
                            process_launch_identifier=-1,
                            info="Source image download failed",
                            form_id=str(form.id_),
                            form=str(form.form),
                            state=GENERATION_STATE.faulted,
                        ),
                        r2_upload=form.r2_upload,
                        time_popped=time.time(),
                    ),
                )
                continue

            control_type = None
            if is_annotation_form(form.form):
                control_type = form.payload.control_type if form.payload is not None else None
                if control_type is None:
                    logger.error(f"Popped annotation form has no control_type: {form}")
                    continue

            spec = AlchemyFormSpec(
                form_id=str(form.id_),
                form=str(form.form),
                source_image_bytes=source_image_bytes,
                r2_upload=form.r2_upload,
                control_type=str(control_type) if control_type is not None else None,
            )
            self._form_time_popped[spec.form_id] = time.time()
            self._form_resolution[spec.form_id] = self._decode_image_resolution(source_image_bytes)
            self._queue_pending_form(spec)
            self.num_forms_popped += 1
            logger.opt(colors=True).info(
                "<fg #34c0eb>Popped alchemy form {} ({})</>",
                spec.form_id,
                spec.form,
            )
            if self._run_metrics is not None:
                self._run_metrics.record_event(
                    WorkerEventKind.JOB_POPPED,
                    workload=WorkloadKind.ALCHEMY,
                    model=spec.form,
                    job_id=spec.form_id,
                )

    # endregion

    # region dispatch

    def _queue_pending_form(self, spec: AlchemyFormSpec) -> None:
        """Queue a freshly popped form for dispatch and start its dispatch deadline."""
        self._pending_forms.append(spec)
        self._pending_form_deadlines[spec.form_id] = time.monotonic() + PENDING_FORM_DISPATCH_DEADLINE_SECONDS

    def dispatch_pending_forms(self) -> None:
        """Send queued forms to an available process declaring the needed capability.

        Placement follows admission: :meth:`_admissible_process` picks a process on a card whose own free VRAM
        covers the form, so the card the pop was promised against is the card the form lands on. A form already
        popped is owed to the horde, so when no card still has the headroom (or none reports one) it is placed
        on any available capable process rather than stranded.

        A form nothing can take waits for its lane until its deadline, then goes back to the horde faulted
        (:meth:`_fault_undispatchable_form`). The offer gate advertises graph and CLIP forms only while their
        lane is up, so such a form that outlives the deadline is one whose lane went away after the pop and has
        not returned. A lane-bound form popped while the image-utilities lane is down waits on a tighter bound
        (:meth:`_utilities_lane_fault_cause`).

        An image-utilities lane takes one unit of work at a time from any sender, a form, a pre-annotation or a
        background strip (:attr:`HordeProcessInfo.utilities_work_sent_at`), so the selection skips a lane holding
        one. Forms behind it stay pending, and their dispatch deadline keeps running from the pop while they wait.
        """
        still_pending: deque[AlchemyFormSpec] = deque()
        now = time.monotonic()
        while self._pending_forms:
            spec = self._pending_forms.popleft()
            capability = required_capability(spec.form)
            process_info = self._admissible_process(capability)
            if process_info is None:
                process_info = self._process_map.get_first_available(capability)
            if process_info is not None and self._safety_process_held(process_info):
                process_info = None

            if process_info is not None and process_info.safe_send_message(
                HordeAlchemyControlMessage(
                    control_flag=HordeControlFlag.START_ALCHEMY,
                    form=spec,
                ),
            ):
                process_info.last_control_flag = HordeControlFlag.START_ALCHEMY
                self._in_flight[spec.form_id] = spec
                self._in_flight_card[spec.form_id] = process_info.device_index
                self._in_flight_owner[spec.form_id] = (
                    process_info.process_id,
                    process_info.process_launch_identifier,
                )
                self._in_flight_dispatched_at[spec.form_id] = time.monotonic()
                self._pending_form_deadlines.pop(spec.form_id, None)
                if capability is WorkerCapability.IMAGE_UTILITIES:
                    process_info.note_utilities_work_sent()
                logger.debug(
                    f"Dispatched alchemy form {spec.form_id} ({spec.form}) to process {process_info.process_id}",
                )
                continue

            if capability is WorkerCapability.IMAGE_UTILITIES:
                lane_fault_cause = self._utilities_lane_fault_cause(spec)
                if lane_fault_cause is not None:
                    self._fault_undispatchable_form(spec, capability, cause=lane_fault_cause)
                    continue
            deadline = self._pending_form_deadlines.get(spec.form_id)
            if deadline is not None and now >= deadline:
                self._fault_undispatchable_form(spec, capability, cause=_UndispatchableCause.DEADLINE_PASSED)
                continue
            still_pending.append(spec)

        self._pending_forms = still_pending

    def _utilities_lane_fault_cause(self, spec: AlchemyFormSpec) -> _UndispatchableCause | None:
        """Return why a lane-bound form no process took must be faulted now, or None while it may wait.

        A loaded lane busy with another form, and a lane a reclaim or residency owner holds down, keep the
        dispatch deadline as before. A lane that is starting or down by policy is started by the demand driver,
        and the form waits for it as long as an extended-ControlNet job waits for the lane
        (:func:`~horde_worker_regen.process_management.scheduling.dispatch_affinity.utilities_lane_hold_expired`).
        The form's dispatch deadline stands in for a ttl and there is no sampling figure, so the wait ends at the
        anti-starvation share of the deadline, which covers a lane start and a cold first pass. A lane whose start
        waits for VRAM headroom is retried once the card has room, so the form waits on the same clock. A lane that
        crashed, whose start failed, or that was disabled is not coming up, so the form is faulted at once and the
        horde reissues it to a worker that can serve it.
        """
        if self._process_map.num_loaded_utilities_processes() > 0:
            return None
        match self._utilities_lane_outlook():
            case UtilitiesLaneOutlook.WILL_SERVE | UtilitiesLaneOutlook.START_DEFERRED:
                hold_expired = utilities_lane_hold_expired(
                    now=time.time(),
                    popped_at=self._form_time_popped.get(spec.form_id),
                    ttl=PENDING_FORM_DISPATCH_DEADLINE_SECONDS,
                    recent_job_ttl=None,
                    expected_sampling_seconds=None,
                )
                return _UndispatchableCause.LANE_HOLD_EXPIRED if hold_expired else None
            case UtilitiesLaneOutlook.UNAVAILABLE:
                return _UndispatchableCause.LANE_UNAVAILABLE
            case UtilitiesLaneOutlook.PAUSED | None:
                return None

    def _fault_undispatchable_form(
        self,
        spec: AlchemyFormSpec,
        capability: WorkerCapability,
        *,
        cause: _UndispatchableCause,
    ) -> None:
        """Hand a form back to the horde faulted when no process will take it in time.

        Nothing else expires a pending form, and a pending form holds one of the ``queue_size`` slots the pop
        gate counts, so a form whose lane never returns would stop the flow popping anything else for the rest
        of the session. Reporting the fault lets the horde reissue the form to a worker that has the lane,
        which is the same trade :meth:`_reap_lost_in_flight_forms` makes for a form whose process died.
        """
        self._pending_form_deadlines.pop(spec.form_id, None)
        time_popped = self._form_time_popped.pop(spec.form_id, time.time())
        self._pending_submits.append(
            PendingAlchemySubmitJob(
                result_message=HordeAlchemyResultMessage(
                    process_id=-1,
                    process_launch_identifier=-1,
                    info="No process able to serve this form became available",
                    form_id=spec.form_id,
                    form=spec.form,
                    state=GENERATION_STATE.faulted,
                ),
                r2_upload=spec.r2_upload,
                time_popped=time_popped,
            ),
        )
        match cause:
            case _UndispatchableCause.DEADLINE_PASSED:
                why = (
                    f"passed its {PENDING_FORM_DISPATCH_DEADLINE_SECONDS:.0f}s dispatch deadline with no "
                    f"{capability.name} process able to take it"
                )
            case _UndispatchableCause.LANE_HOLD_EXPIRED:
                why = "waited longer than the lane hold allows for the image-utilities lane to start"
            case _UndispatchableCause.LANE_UNAVAILABLE:
                why = "needs the image-utilities lane, which crashed, was refused a start or is disabled"
        logger.warning(
            f"Alchemy form {spec.form_id} ({spec.form}) {why}; faulting it back to the horde so another worker "
            "can serve it.",
        )

    def _reap_lost_in_flight_forms(self) -> None:
        """Drop in-flight forms whose owning process launch is gone, before reconciling the reserve.

        A form's result arrives only from the exact process launch it was dispatched to. A child that
        raises while running a form still reports a faulted result, but one that dies *hard* (segfault,
        OOM kill, watchdog kill) before reporting never does, so the form would otherwise sit in
        ``_in_flight`` forever: it would hold a VRAM reserve in the shared ledger that permanently
        starves image-generation admission, and consume an ``alchemy_max_concurrency`` slot. Recovery
        replaces or removes the dead launch, so :meth:`ProcessMap.is_launch_active` tells us the result
        will never come. Reaping the form here (counting it faulted; the horde reissues it elsewhere) is
        what makes :meth:`_sync_reserve_ledger`'s self-healing real.
        """
        lost = [
            form_id
            for form_id, (process_id, launch) in self._in_flight_owner.items()
            if not self._process_map.is_launch_active(process_id, launch)
        ]
        for form_id in lost:
            spec = self._in_flight.pop(form_id, None)
            self._in_flight_card.pop(form_id, None)
            self._in_flight_owner.pop(form_id, None)
            self._in_flight_dispatched_at.pop(form_id, None)
            self._form_time_popped.pop(form_id, None)
            self.num_forms_faulted += 1
            form_name = spec.form if spec is not None else "unknown"
            logger.warning(
                f"Alchemy form {form_id} ({form_name}) lost: the process it was dispatched to is gone "
                "before a result arrived; dropping it so its resource reserve is released.",
            )

    def in_flight_form_ages(self, process_id: int, process_launch_identifier: int) -> dict[str, float]:
        """Return the forms running on this process launch, each with the seconds since it was dispatched.

        The process lifecycle reads this before it ends a safety process for a placement move. A CLIP form runs on
        the safety process, and an end request discards it, so the end waits for the form's result.
        """
        now = time.monotonic()
        return {
            form_id: max(0.0, now - self._in_flight_dispatched_at.get(form_id, now))
            for form_id, owner in self._in_flight_owner.items()
            if owner == (process_id, process_launch_identifier)
        }

    def _safety_process_held(self, process_info: HordeProcessInfo) -> bool:
        """Return whether a form must not be sent to this process because a safety replacement is armed.

        The replacement ends the process once its work returns, so a form sent now would hold the end for one more
        form, and a stream of forms would hold it indefinitely. The safety orchestrator holds checks the same way.
        """
        if self._safety_replacement_armed_provider is None:
            return False
        return process_info.process_type is HordeProcessType.SAFETY and self._safety_replacement_armed_provider()

    def _sync_reserve_ledger(self) -> None:
        """Publish each in-flight alchemy form's predicted VRAM/RAM cost into the shared ledger.

        Reconciling the whole ``alchemy`` namespace each cycle (rather than add/release per form) makes
        the reserve self-healing: a form whose owning process died is dropped from ``_in_flight`` by
        :meth:`_reap_lost_in_flight_forms` (run just before this), so its hold simply stops being
        republished and no stale reserve leaks to starve image generation.

        The per-form cost is charged by what the form actually allocates, not a flat figure:

        - **Graph forms** (upscalers, facefixers, strip_background) run on the post-processing process, so
          they reserve the estimator's current VRAM prediction (floored by
          ``alchemy_vram_headroom_mb``). Those weights are also kept resident in system RAM, so the form
          additionally reserves ``alchemy_ram_headroom_mb`` of RAM. That RAM hold is what the image
          scheduler's RAM gate and this coordinator's own :meth:`_has_ram_headroom` subtract, so neither
          flow admits work against RAM a graph form is about to claim.
        - **CLIP forms** (caption, nsfw, interrogation) run on the safety process against an already-resident
          model, so dispatching one adds no not-yet-realised VRAM or RAM and is charged zero. Reserving the
          graph cost for them would needlessly hold image generation back.
        """
        predicted_vram = self._estimator.predicted_cost_mb(float(self.bridge_data.alchemy_vram_headroom_mb))
        graph_ram_mb = float(self.bridge_data.alchemy_ram_headroom_mb)

        vram_mb_by_unit: dict[str, float] = {}
        ram_mb_by_unit: dict[str, float] = {}
        for form_id, spec in self._in_flight.items():
            is_graph = required_capability(spec.form) is WorkerCapability.ALCHEMY_GRAPH
            vram_mb_by_unit[form_id] = predicted_vram if is_graph else 0.0
            ram_mb_by_unit[form_id] = graph_ram_mb if is_graph else 0.0

        self._reserve_ledger.replace_flow(
            "alchemy",
            vram_mb_by_unit=vram_mb_by_unit,
            ram_mb_by_unit=ram_mb_by_unit,
        )

    def on_alchemy_result(self, message: HordeAlchemyResultMessage) -> None:
        """Accept a form result from a child process and queue it for submission."""
        if message.form_id in self._abandoned_form_ids:
            self._abandoned_form_ids = self._abandoned_form_ids.difference((message.form_id,))
            logger.debug(f"Discarding the result of abandoned canned alchemy form {message.form_id} ({message.form})")
            return
        spec = self._in_flight.pop(message.form_id, None)
        device_index = self._in_flight_card.pop(message.form_id, None)
        self._in_flight_owner.pop(message.form_id, None)
        self._in_flight_dispatched_at.pop(message.form_id, None)
        if spec is None:
            logger.warning(f"Received alchemy result for unknown form {message.form_id} ({message.form})")

        time_popped = self._form_time_popped.pop(message.form_id, time.time())
        self._record_estimator_observation(time_popped, device_index=device_index)

        self._pending_submits.append(
            PendingAlchemySubmitJob(
                result_message=message,
                r2_upload=spec.r2_upload if spec is not None else None,
                time_popped=time_popped,
            ),
        )

    def _record_estimator_observation(self, time_popped: float, *, device_index: int | None) -> None:
        """Feed the headroom estimator the duration and (once a card's batch drains) VRAM cost.

        The cost is read from the series of the card the form ran on, so a multi-GPU host attributes the draw
        to the card that produced it rather than to whichever card happened to be tightest. A form dispatched
        before its card was ever sampled falls back to the worker-wide series.
        """
        duration_s = time.time() - time_popped
        card = device_index if device_index in self._free_vram_baseline_mb else None
        baseline_mb = self._free_vram_baseline_mb.get(card)
        min_free_mb = self._min_free_vram_mb.get(card)
        # Attribute the observed VRAM draw only once that card's in-flight batch has drained,
        # so the baseline-to-low-water delta reflects alchemy's footprint rather than noise.
        if self._card_has_in_flight(card) or baseline_mb is None or min_free_mb is None:
            self._estimator.record_run(vram_cost_mb=None, duration_s=duration_s)
            return
        self._estimator.record_run(vram_cost_mb=baseline_mb - min_free_mb, duration_s=duration_s)
        self._free_vram_baseline_mb.pop(card, None)
        self._min_free_vram_mb.pop(card, None)

    # endregion

    # region submit

    async def _upload_form_image(self, submit: PendingAlchemySubmitJob) -> bool:
        """Upload an image-form result (WebP bytes) to the pop-provided R2 URL."""
        if submit.result_message.image_bytes is None:
            logger.error(f"Alchemy form {submit.form_id} has no image to upload")
            return False
        if not submit.r2_upload:
            logger.error(f"Alchemy form {submit.form_id} has no R2 upload URL")
            return False

        image_bytes = submit.result_message.image_bytes
        async with self._api_sessions.require_aiohttp_session().put(
            yarl.URL(submit.r2_upload, encoded=True),
            data=image_bytes,
            skip_auto_headers=["content-type"],
            timeout=aiohttp.ClientTimeout(total=15),
        ) as response:
            if response.status != 200:
                logger.error(f"Failed to upload alchemy result to R2 ({response.status}) for {submit.form_id}")
                return False
        return True

    def _record_form_metrics(
        self,
        submit: PendingAlchemySubmitJob,
        *,
        faulted: bool,
        kudos_reward: float | None = None,
    ) -> None:
        """Record a finished form's timing and outcome into run metrics (the alchemist analogue of finalize).

        Called once per form at its terminal outcome (submitted or faulted). The pop->submit ``e2e`` and the
        source-image resolution mirror what an image job records, so the form shows up in the recent-jobs
        view and the by-form rollup with a real duration. A no-op when no run-metrics aggregator is wired
        (unit tests).
        """
        if self._run_metrics is None:
            return
        width, height = self._form_resolution.get(submit.form_id) or (None, None)
        self._run_metrics.record_alchemy_form(
            form_id=submit.form_id,
            form=str(submit.result_message.form),
            e2e_seconds=max(0.0, time.time() - submit.time_popped),
            faulted=faulted,
            width=width,
            height=height,
            kudos_reward=kudos_reward,
        )

    async def _submit_single_form(self, submit: PendingAlchemySubmitJob) -> None:
        """Upload (if needed) and submit one form result; updates the submit state in place."""
        state = submit.result_message.state

        is_image_form = submit.result_message.result_payload is None
        if state == GENERATION_STATE.ok and is_image_form:
            try:
                if not await self._upload_form_image(submit):
                    submit.retry()
                    return
            except Exception as e:
                logger.error(f"Failed to upload alchemy result for {submit.form_id}: {e}")
                submit.retry()
                return

        submit_request = _AlchemySubmitRequest(
            apikey=self.bridge_data.api_key,
            id=submit.form_id,
            result=submit.submit_result,
            state=state,
        )

        try:
            response = await asyncio.wait_for(
                self._api_sessions.require_horde_client_session().submit_request(
                    submit_request,
                    AlchemyJobSubmitResponse,
                ),
                timeout=15,
            )
        except Exception as e:
            logger.error(f"Failed to submit alchemy form {submit.form_id}: {e}")
            submit.retry()
            return

        if isinstance(response, RequestErrorResponse):
            if is_already_submitted(response):
                # The horde already holds a result for this form, so the form counts as delivered. Either the
                # response to an earlier attempt was lost, or the horde settled the form before this submit. The
                # response does not show which, so no reward is recorded.
                logger.warning(
                    f"Alchemy form {submit.form_id} was already submitted on the horde. Recorded as delivered with "
                    f"no reward. Horde response: {response.message}",
                )
                submit.succeed(kudos_reward=None)
                self.num_forms_submitted += 1
                self._record_form_metrics(
                    submit,
                    faulted=submit.result_message.state == GENERATION_STATE.faulted,
                    kudos_reward=None,
                )
                return
            if is_stale_generation(response):
                logger.warning(f"Alchemy form {submit.form_id} stale on submit: {response.message}")
                submit.fault()
                self.num_forms_faulted += 1
                self._record_form_metrics(submit, faulted=True)
                return
            logger.error(f"Failed to submit alchemy form (API Error) {submit.retry_attempts_string}: {response}")
            submit.retry()
            return

        time_taken = round(time.time() - submit.time_popped, 2)
        logger.opt(colors=True).success(
            "Submitted alchemy form {} (<u>{}</u>) "
            f"for {response.reward:,.2f} kudos. Form popped {time_taken} seconds ago.",
            submit.form_id[:8],
            submit.result_message.form,
        )
        submit_time = time.time()
        self._state.note_first_kudos_event(submit_time)
        self._state.kudos_generated_this_session += response.reward
        self._state.kudos_events.append((submit_time, response.reward))
        submit.succeed(int(response.reward))
        self.num_forms_submitted += 1
        # A successfully-delivered submit can still have a faulted generation (e.g. a source-image
        # download failure submitted as faulted), so the recorded outcome follows the form's own state.
        # Such a delivery is a fault report the horde pays nothing for, so it records no reward.
        form_faulted = submit.result_message.state == GENERATION_STATE.faulted
        self._record_form_metrics(
            submit,
            faulted=form_faulted,
            kudos_reward=None if form_faulted else response.reward,
        )

    def _canned_submit_alchemy(self) -> None:
        """Record a completed form locally instead of submitting to the API."""
        submit = self._pending_submits.popleft()
        if submit.result_message.state == GENERATION_STATE.ok:
            self.num_canned_forms_completed += 1
            self.num_forms_submitted += 1
            submit.succeed(0)
            time_taken = round(time.time() - submit.time_popped, 2)
            logger.opt(colors=True).success(
                f"Completed canned alchemy form {{}} (<u>{{}}</u>) in {time_taken} seconds.",
                submit.form_id[:8],
                submit.result_message.form,
            )
            self._record_form_metrics(submit, faulted=False)
        else:
            self.num_canned_forms_faulted += 1
            self.num_forms_faulted += 1
            submit.fault()
            logger.error(f"Canned alchemy form {submit.form_id} faulted")
            self._record_form_metrics(submit, faulted=True)

    @logger.catch(reraise=True)
    async def api_submit_alchemy(self) -> None:
        """Submit any completed alchemy forms to the API (or record them locally in canned mode)."""
        if not self._pending_submits:
            return

        if self._canned_alchemy_source is not None:
            self._canned_submit_alchemy()
            return

        submit = self._pending_submits.popleft()
        await self._submit_single_form(submit)
        if not submit.is_finished:
            self._pending_submits.append(submit)

    # endregion

    async def run(self) -> None:
        """Run the alchemy pop/dispatch/submit loop."""
        logger.debug("In AlchemyCoordinator.run")

        while True:
            with logger.catch():
                try:
                    self._sample_vram()
                    await self.api_alchemy_pop()
                    self.dispatch_pending_forms()
                    self._reap_lost_in_flight_forms()
                    self._sync_reserve_ledger()
                    await self.api_submit_alchemy()
                    self._state.alchemy_forms_in_flight = self.num_in_flight
                except CancelledError as e:
                    self._shutdown_manager.shutdown()
                    logger.debug(f"CancelledError: {e}")

            # Checked outside the catch block so persistent errors cannot prevent shutdown.
            if self._shutdown_manager.is_time_for_shutdown() or self._state.shut_down:
                break

            await asyncio.sleep(self._loop_interval)
