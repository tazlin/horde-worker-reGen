from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from horde_sdk.generation_parameters.alchemy.consts import is_strip_background_form
from loguru import logger

from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordePostProcessControlMessage,
    HordeProcessState,
)
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker, PostProcessingFaultCause
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import PauseOwner, ProcessLifecycleManager
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.resources.reclaim_ladder import (
    VerifiedReclaimLadder,
    teardown_verification_settle_seconds,
    verification_settle_seconds,
)
from horde_worker_regen.process_management.resources.resource_budget import (
    CommittedReserveLedger,
    predict_job_feature_ram_mb,
    predict_job_post_processing_vram_mb,
)
from horde_worker_regen.process_management.resources.run_metrics import (
    DecisionKind,
    DecisionSink,
    DecisionVerdict,
)
from horde_worker_regen.process_management.resources.vram_arbiter import (
    ActuatorCommand,
    ActuatorCommandKind,
    HeadReclaimContext,
    VramActuator,
    VramArbiter,
    VramRequest,
    VramRequestKind,
    VramVerdict,
)
from horde_worker_regen.process_management.resources.vram_footprints import (
    LearnedFootprintStore,
    card_total_gb,
    learned_post_process_vram_mb,
)
from horde_worker_regen.process_management.scheduling.workload_flow import POST_PROCESS_RESERVE_FLOW
from horde_worker_regen.utils.vram_quota import effective_post_process_vram_quota_mb

_ADMISSION_PATIENCE_SECONDS = 90.0
"""How long a job may sit unfittable in the pending post-processing queue before it is faulted.

A chain whose estimated peak plus the VRAM reserve never fits the lane card's free VRAM would otherwise
be deferred forever. Past this window the worker reports the job faulted with no images so the horde reissues
it to another worker; returning raw images would violate the post-processing contract the worker advertised.
Sits below the orphan-recovery grace and the server-side timeout so a structurally unfittable chain terminates
well within patience."""

_DEFER_LOG_INTERVAL_SECONDS = 30.0
"""Minimum spacing between repeated deferral warnings for one job.

A long unfittable wait should leave a few diagnostic lines, not one per scheduling tick; the reclaim
request and the aging decision are governed separately so this throttle only bounds log volume."""

_BORROW_IDLE_RELEASE_SECONDS = 30.0
"""How long a borrowed service lane may stay held with no post-processing job actively using it before it is
restored, even while other post-processing jobs remain queued.

The loan is taken to make room for a post-processing dispatch. Holding it across *adjacent dispatched* jobs
avoids pause/restore churn (a job that fits with the loan dispatches within a tick, keeping the lane in use).
But a borrowed lane is a disaggregation lane, and pausing it disables disaggregation, which routes jobs
monolithic, which raises card pressure and sustains post-processing backlog: the queue then never fully drains
and the loan, gated only on a full drain, would be held indefinitely. This bound releases the lane once no job
has been actively post-processed for this window, so a stalled queue (jobs that defer and age out without ever
dispatching) can no longer hold a disaggregation lane hostage. Sits below the admission-patience window so the
lane is returned well before a stranded job ages out."""

POST_PROCESSING_OFFER_JOB_LABEL = "post_process:offer"
"""The job label the pop-time offer probe prices its representative post-processing chain under."""

_LANE_GONE_STATES = frozenset({HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED})
"""Lane states that no longer hold a CUDA context the arbiter should treat as the request's own target."""


def _round_or_none(value: float | None) -> float | None:
    """Round a measured MB figure to one decimal, passing ``None`` through for absent telemetry."""
    return None if value is None else round(value, 1)


def book_post_process_chain(
    reserve_ledger: CommittedReserveLedger,
    *,
    job_id: str,
    reserve_vram_mb: float,
    ram_mb: float,
    lane: HordeProcessInfo,
) -> None:
    """Book a dispatched chain's reserve: the flat entry and a planned charge on the lane it runs on.

    The flat entry is what the co-residency mutex and the stream forecast read. The planned charge is what every
    arbiter admission subtracts, and a chain's allocations reach the device-free reading only seconds after it is
    dispatched, so without it an admission priced in the same control-loop pass sees the chain's room as free.
    The charge decays as the lane's reported reservation grows and is dropped with the flat entry on release.
    """
    reserve_ledger.set(POST_PROCESS_RESERVE_FLOW, job_id, vram_mb=reserve_vram_mb, ram_mb=ram_mb)
    reserve_ledger.set_planned(
        POST_PROCESS_RESERVE_FLOW,
        job_id,
        vram_mb=reserve_vram_mb,
        target_process_id=lane.process_id,
        reserved_at_admit_mb=float(lane.process_reserved_mb or 0.0),
    )


@dataclass
class _DeferralRecord:
    """Bookkeeping for one job the admission gate could not immediately dispatch.

    ``first_deferred_at`` anchors the aging window; ``reclaim_requested`` makes the idle-VRAM reclaim a
    one-shot per starvation episode rather than one request per tick; ``last_logged_at`` throttles the
    deferral warning. A lane job re-asks every tick, so the episode climbs the arbiter's plan one verified rung
    at a time and these fields remember how far it got.
    """

    first_deferred_at: float
    last_logged_at: float
    reclaim_requested: bool = False
    refused_by_arbiter: bool = False
    """Whether the arbiter has refused this chain on its own price. Such a chain ages toward its fault
    whatever the lane is doing, while a chain that has only waited for a sampler or for the lane does not
    age while the lane is unavailable to it."""
    first_refused_at: float | None = None
    """When the arbiter first refused this chain on its own price, or None before that. The bound on withholding
    the safety move runs from here, since a chain can wait for a sampler or for the lane long before the arbiter
    prices it."""
    applied_actuations: set[ActuatorCommand] = field(default_factory=set)
    """Every plan command tried this episode, whether or not it acted, so no rung is taken twice."""
    last_step_at: float | None = None
    """When the last rung that acted was taken; the next rung waits for its settle."""
    admission_reclaim_attempted: bool = False
    """Whether a non-fitting arbiter verdict already spent the ordinary cache/model reclaim opportunity."""


class PostProcessOrchestrator:
    """Send inference-complete jobs that requested post-processing to the dedicated post-processing lane."""

    _process_map: ProcessMap
    _job_tracker: JobTracker
    _process_lifecycle: ProcessLifecycleManager
    _runtime_config: RuntimeConfig
    _state: WorkerState
    _model_metadata: ModelMetadata
    _reserve_ledger: CommittedReserveLedger
    _request_vram_reclaim: Callable[[HordeProcessInfo, int], bool]
    _reclaim_ladder: VerifiedReclaimLadder
    _vram_actuator: VramActuator | None
    _clock: Callable[[], float]

    def __init__(
        self,
        *,
        process_map: ProcessMap,
        job_tracker: JobTracker,
        process_lifecycle: ProcessLifecycleManager,
        runtime_config: RuntimeConfig,
        state: WorkerState,
        model_metadata: ModelMetadata,
        reserve_ledger: CommittedReserveLedger,
        request_vram_reclaim: Callable[[HordeProcessInfo, int], bool],
        reclaim_ladder: VerifiedReclaimLadder,
        vram_actuator: VramActuator | None = None,
        sampling_coresidency_check: Callable[[float], bool] | None = None,
        lane_yields_turn: Callable[[int | None], bool] | None = None,
        whole_card_residency_active: Callable[[], bool] = lambda: False,
        decision_sink: DecisionSink | None = None,
        footprint_store: LearnedFootprintStore | None = None,
    ) -> None:
        """Initialize the orchestrator with references to its dependencies.

        Args:
            process_map (ProcessMap): The process map to use for finding the post-processing process.
            job_tracker (JobTracker): The job tracker to use for moving jobs between pending and being
                post-processed.
            process_lifecycle (ProcessLifecycleManager): The process lifecycle manager to signal if the
                post-processing lane needs to be replaced.
            runtime_config (RuntimeConfig): Holds the current bridge configuration snapshot.
            state: Shared worker state, including session-latched post-processing suppression.
            model_metadata: Provides the baseline needed for post-processing VRAM estimates.
            reserve_ledger: Shared committed-resource ledger used by every workload flow.
            request_vram_reclaim: Callback that asks the scheduler to evict idle VRAM on the lane's card.
            reclaim_ladder: The worker's single reclaim ladder. The arbiter's plan runs through it so a safety
                cycle taken for this lane spends the same cooldown as the governor's verified ladder.
            vram_actuator: Optional shared actuator used to execute the arbiter's complete reclaim plan.
            sampling_coresidency_check: Given a chain's estimated peak (MB), whether the card can run it
                alongside the sampling currently in progress. None (unit tests) allows co-running always.
            lane_yields_turn: Given the idle lane's card, whether the lane leaves its pending chains
                waiting because a job a running chain held is owed the card next. None never yields.
            whole_card_residency_active: Whether a whole-card residency still owns the lane pause.
            decision_sink: Optional callback the manager injects to record the lane's admission decisions
                (deferrals and their resolution) to the stats export. None in unit tests and until wired.
            footprint_store: The shared learned-footprint store, whose measured chain peaks price a chain's
                booking. None prices every chain at its static estimate.
        """
        self._process_map = process_map
        self._job_tracker = job_tracker
        self._process_lifecycle = process_lifecycle
        self._runtime_config = runtime_config
        self._state = state
        self._model_metadata = model_metadata
        self._reserve_ledger = reserve_ledger
        self._request_vram_reclaim = request_vram_reclaim
        self._reclaim_ladder = reclaim_ladder
        self._vram_actuator = vram_actuator
        self._sampling_coresidency_check = sampling_coresidency_check
        self._lane_yields_turn = lane_yields_turn
        self._whole_card_residency_active = whole_card_residency_active
        # Injected by the manager: records the lane's admission decisions (deferrals and their resolution)
        # to the stats export, coalesced on the receiving side. None in unit tests and until wired.
        self._decision_sink = decision_sink
        self._footprint_store = footprint_store
        # Overridable so the load simulator can drive the aging window off its virtual clock; monotonic
        # keeps the window immune to wall-clock jumps.
        self._clock = time.monotonic
        self._deferrals: dict[str, _DeferralRecord] = {}
        # When the pending queue was last scanned, so time the lane was unavailable can be taken off the
        # patience clocks of chains that were only waiting for it. None until the first scan.
        self._last_scan_at: float | None = None
        # Service-lane pauses this PP drain actually acquired through the shared reclaim actuator. The receipt
        # from execute_arbiter_commands excludes no-ops, so restoring these can never lift a same-owner pause an
        # independent governor episode already held. Kept across adjacent dispatched jobs (avoiding pause/restore
        # churn), and released when the PP queue fully drains or when no job has been actively post-processed for
        # the idle-release window, so a borrowed disaggregation lane is not held hostage by a stalled queue.
        self._borrowed_service_lane_actuations: set[ActuatorCommandKind] = set()
        # Monotonic time the borrowed service lane(s) last had no post-processing job actively using them, or
        # None when a job is being post-processed (or nothing is borrowed). Anchors the idle-release window that
        # returns a borrowed disaggregation lane a stalled post-processing queue would otherwise hold forever.
        self._borrow_idle_since: float | None = None
        # Latched True once a borrow was released for idleness (the loan never led to a dispatch), so the same
        # stalled episode does not immediately re-borrow the lane it just returned; cleared when the accepted PP
        # queue fully drains and a fresh episode may borrow again.
        self._service_lane_borrow_suppressed: bool = False
        # The single VRAM arbiter, injected by the manager. It is the deciding authority for the lane's memory
        # admission question (replacing the banned free-VRAM read). None until wired (and in tests), where the
        # gate admits on missing telemetry.
        self._vram_arbiter: VramArbiter | None = None
        # Whether the scheduler has an idle inference resident its coldest-model rung could unload on a card.
        # None until wired (and in tests), where the ladder simply never offers that rung.
        self._idle_resident_evictable: Callable[[int | None], bool] | None = None

    def set_vram_arbiter(self, arbiter: VramArbiter) -> None:
        """Inject the single VRAM arbiter: the deciding authority for the lane's memory admission question."""
        self._vram_arbiter = arbiter

    def set_idle_resident_probe(self, probe: Callable[[int | None], bool]) -> None:
        """Inject the scheduler's read-only check for an idle resident the coldest-model rung would unload."""
        self._idle_resident_evictable = probe

    def _post_processing_request(
        self,
        *,
        job_label: str,
        device_index: int | None,
        target_process_id: int | None,
        candidate_delta_mb: float,
        is_head_of_queue: bool,
        allow_idle_service_lane_reclaim: bool = False,
    ) -> VramRequest:
        """Create the PP_JOB request both the pop-time offer probe and dispatch admission price.

        One builder keeps the two questions identical. The offer asks whether a chain could be admitted on the
        card and dispatch asks whether this chain is admitted now, so a field one sets and the other forgets
        would make the offer promise work dispatch then refuses.
        """
        probe = self._idle_resident_evictable
        return VramRequest(
            kind=VramRequestKind.PP_JOB,
            job_label=job_label,
            baseline=None,
            device_index=device_index,
            target_process_id=target_process_id,
            candidate_delta_mb=candidate_delta_mb,
            is_head_of_queue=is_head_of_queue,
            has_reclaimable_idle_model=probe is not None and probe(device_index),
            allow_idle_service_lane_reclaim=allow_idle_service_lane_reclaim,
        )

    def build_offer_request(self, *, device_index: int, candidate_delta_mb: float) -> VramRequest:
        """Create the pop-time offer probe's request for a representative chain on one card.

        The probe is never the head of any queue, so the arbiter's starvation diagnostic and measured-attempt
        hatch stay quiet and a per-tick evaluation has no side effect. The live lane on the card, when there is
        one, is the request's target so the ladder never asks the lane to release the cache it would run in.
        """
        return self._post_processing_request(
            job_label=POST_PROCESSING_OFFER_JOB_LABEL,
            device_index=device_index,
            target_process_id=self._live_lane_process_id(device_index),
            candidate_delta_mb=candidate_delta_mb,
            is_head_of_queue=False,
        )

    def _live_lane_process_id(self, device_index: int) -> int | None:
        """Return the post-processing lane process on ``device_index`` that still holds its context, if any."""
        for process_info in self._process_map.get_post_process_processes():
            lane_card = process_info.device_index if process_info.device_index is not None else 0
            if lane_card == device_index and process_info.last_process_state not in _LANE_GONE_STATES:
                return process_info.process_id
        return None

    def _arbiter_admits_post_processing(
        self,
        *,
        completed_job_info: HordeJobInfo,
        post_process_process: HordeProcessInfo,
        reserve_vram_mb: float,
    ) -> VramVerdict | None:
        """Return the lane's arbiter verdict, or None when admission is intentionally bypassed.

        The chain's estimated peak is charged against the frozen cycle measurement, so a FITS verdict admits
        and a DEFER or DENY includes the reclaim plan the caller must execute. A zero-peak chain and a cold or
        unwired arbiter bypass (every gate admits on missing telemetry). The verdict is evaluated whether or
        not the VRAM budget is on, and the caller decides whether a non-FITS verdict defers or only runs its
        reclaim. The deferral bookkeeping is the caller's, so this stays side-effect free and can be evaluated
        for every candidate in a queue scan.
        """
        if reserve_vram_mb <= 0:
            return None
        arbiter = self._vram_arbiter
        if arbiter is None or not arbiter.has_cycle:
            return None
        record = self._deferrals.get(str(completed_job_info.sdk_api_job_info.id_))
        return arbiter.evaluate(
            self._post_processing_request(
                job_label=f"post_process:{completed_job_info.sdk_api_job_info.id_}",
                device_index=post_process_process.device_index,
                target_process_id=post_process_process.process_id,
                candidate_delta_mb=reserve_vram_mb,
                is_head_of_queue=True,
                allow_idle_service_lane_reclaim=(
                    record is not None
                    and record.admission_reclaim_attempted
                    and not self._borrowed_service_lane_actuations
                    and not self._service_lane_borrow_suppressed
                ),
            ),
        )

    def _safety_cycle_withheld(self, record: _DeferralRecord, device_index: int | None, now: float) -> bool:
        """Whether a deferred chain waits before it runs the move of the safety process off the card.

        A deficit made of a sampling job's room closes when that job finishes, usually within seconds. Moving
        safety for it costs a process rebuild, and on a small card the move can last for the session. The move
        waits while a lane on the card owns a job that has started sampling, for at most the teardown settle
        after the arbiter first refused the chain. The bound keeps the move available to a chain that stays
        unadmitted while samplers follow one another. The move also does not wait once the chain's remaining
        admission patience is within two settles, which is the wait plus the time the move needs to be
        verified, so the wait does not use up the end of the chain's patience. A move the ladder then refuses,
        such as one inside the safety cooldown, is not made available again by this bound.
        """
        settle = teardown_verification_settle_seconds()
        if record.first_refused_at is not None and now - record.first_refused_at >= settle:
            return False
        if _ADMISSION_PATIENCE_SECONDS - (now - record.first_deferred_at) <= 2 * settle:
            return False
        lane_card = device_index if device_index is not None else 0
        return any(
            process_info.is_sampling_owned_job()
            and (process_info.device_index if process_info.device_index is not None else 0) == lane_card
            for process_info in self._process_map.get_inference_processes()
        )

    def _estimate_post_processing_vram_mb(
        self, completed_job_info: HordeJobInfo, post_process_process: HordeProcessInfo
    ) -> float:
        """Return the committed VRAM reserve for this post-processing unit on the lane's card."""
        sdk_job = completed_job_info.sdk_api_job_info
        baseline = self._model_metadata.get_baseline(sdk_job.model) if sdk_job.model is not None else None
        baseline_name = str(getattr(baseline, "value", baseline)) if baseline is not None else None
        estimate = learned_post_process_vram_mb(
            self._footprint_store,
            sdk_job,
            predict_job_post_processing_vram_mb(sdk_job, baseline_name),
            card_total_gb=card_total_gb(post_process_process.total_vram_mb),
        )
        if estimate is None:
            return 0.0
        return max(0.0, estimate)

    def _estimate_post_processing_ram_mb(self, completed_job_info: HordeJobInfo) -> float:
        """Return the RAM (MB) this unit's post-processing features allocate in the lane process."""
        sdk_job = completed_job_info.sdk_api_job_info
        baseline = self._model_metadata.get_baseline(sdk_job.model) if sdk_job.model is not None else None
        return predict_job_feature_ram_mb(sdk_job, baseline).post_processing_mb

    def _effective_lane_cap_mb(self, post_process_process: HordeProcessInfo) -> float | None:
        """Return the lane's allocator-guard cap (MB) for its card, or None when the card total is unknown.

        Derived from the same policy the lane applies to its own allocator, so the gate reasons about the
        exact ceiling the lane enforces rather than only the card's free VRAM.
        """
        total_mb = self._process_map.get_reported_total_vram_mb(device_index=post_process_process.device_index)
        if total_mb is None:
            return None
        return effective_post_process_vram_quota_mb(total_mb)

    async def _fault_if_exceeds_lane_cap(
        self,
        *,
        completed_job_info: HordeJobInfo,
        post_process_process: HordeProcessInfo,
        reserve_vram_mb: float,
    ) -> bool:
        """Fault a chain whose estimated peak exceeds the lane's cap; return whether it was faulted.

        This is structural, not transient: a chain estimated above the lane's own allocator guard cannot
        run in the lane no matter how idle the card becomes, so dispatching it would only burn the patience
        window on a guaranteed in-lane out-of-memory. Faulting it now (no images) lets the horde reissue it
        to a larger worker instead. Only consulted when the VRAM budget is enabled and an estimate exists;
        otherwise the lane's own cap and its reclaim-and-retry remain the backstop.
        """
        if not self._runtime_config.bridge_data.enable_vram_budget or reserve_vram_mb <= 0:
            return False
        lane_cap_mb = self._effective_lane_cap_mb(post_process_process)
        if lane_cap_mb is None or reserve_vram_mb <= lane_cap_mb:
            return False
        await self._fault_without_images(
            completed_job_info,
            reason=(
                f"post-processing chain's estimated peak {reserve_vram_mb:.0f}MB exceeds the lane's "
                f"{lane_cap_mb:.0f}MB VRAM cap on card {post_process_process.device_index}; it cannot be "
                "hosted on this card"
            ),
            feeds_breaker=True,
        )
        return True

    def _execute_next_actuation(
        self,
        *,
        verdict: VramVerdict,
        applied: set[ActuatorCommand],
        post_process_process: HordeProcessInfo,
        now: float,
        job_id: str | None = None,
        withheld_kinds: frozenset[ActuatorCommandKind] = frozenset(),
    ) -> ActuatorCommand | None:
        """Mutate ``applied`` by running the plan's next untried rungs until one acts; return that one, or None.

        A lane job re-asks every tick, so it climbs one verified rung at a time in the plan's cheapest-first
        order, while a starved head takes the whole plan. Executing all of it at once would evict a resident
        that the cheaper rung already made unnecessary. A rung that reports it did nothing is marked tried and
        the next is taken on the same call. The single-step eviction is the only rung retaken after it acts, at
        most once per settle. A service-lane pause it acquires is recorded as a borrow so the drain can return it.
        A rung whose kind is in ``withheld_kinds`` is passed over and stays untried, so a later call can run it.
        """
        if self._vram_actuator is None:
            return None
        headroom_mb = verdict.measured.headroom_mb
        shortfall_mb = -headroom_mb if headroom_mb is not None and headroom_mb < 0 else None
        for command in verdict.required_actuations:
            if command in applied or command.kind in withheld_kinds:
                continue
            applied.add(command)
            # The chain's job is named as the beneficiary of any lane pause the plan takes, so the ladder holds
            # the lane down until the chain has left the lane rather than restoring it on the next HEALTHY
            # sample, which the pause itself produces, and paying a lane cold start per deferral.
            head = (
                None
                if job_id is None
                else HeadReclaimContext(
                    model=None,
                    target_process_id=post_process_process.process_id,
                    max_resident=None,
                    beneficiary=job_id,
                    shortfall_mb=shortfall_mb,
                )
            )
            acted = self._reclaim_ladder.execute_arbiter_commands(
                (command,),
                self._vram_actuator,
                device_index=post_process_process.device_index,
                for_head_of_queue=True,
                head=head,
            )
            if not acted:
                continue
            if command.kind is ActuatorCommandKind.EVICT_COLDEST_IDLE_MODEL:
                # Each acting eviction removes a different resident, so the rung stays available for the next
                # settle while the re-priced verdict still requires it. One that evicted nothing stays tried.
                applied.discard(command)
            if command.kind in (ActuatorCommandKind.PAUSE_VAE_LANE, ActuatorCommandKind.PAUSE_COMPONENT_LANE):
                self._borrowed_service_lane_actuations.add(command.kind)
                # A borrow is only taken for a job that has not yet dispatched, so the lane is idle from the
                # instant it is acquired; anchor the idle-release window here.
                self._borrow_idle_since = now
            return command
        return None

    def _note_deferral(
        self,
        *,
        job_id: object,
        post_process_process: HordeProcessInfo,
        reserve_vram_mb: float,
        verdict: VramVerdict,
        now: float,
    ) -> None:
        """Record that a job could not be admitted this tick, taking at most one reclaim rung and logging thriftily.

        A lane job re-asks every tick, so it climbs the verdict's plan one verified rung at a time, waiting the
        verified ladder's settle after each rung that acted. The verdict is re-priced each tick, so a job the
        cheap rung made fit never reaches the eviction behind it. Without a plan the first deferral issues a
        single idle-VRAM reclaim request, and the warning is throttled so a long unfittable wait leaves a few
        diagnostic lines rather than one per tick.
        """
        key = str(job_id)
        record = self._deferrals.get(key)
        first_seen = record is None
        if record is None:
            record = _DeferralRecord(first_deferred_at=now, last_logged_at=now - _DEFER_LOG_INTERVAL_SECONDS)
            self._deferrals[key] = record
        record.refused_by_arbiter = True
        if record.first_refused_at is None:
            record.first_refused_at = now

        issued_reclaim = False
        reclaim_action_available = False
        safety_move_held = False
        untried_rung_exists = any(command not in record.applied_actuations for command in verdict.required_actuations)
        if untried_rung_exists and self._vram_actuator is not None:
            settled = record.last_step_at is None or (now - record.last_step_at) >= verification_settle_seconds()
            if settled:
                withheld_kinds = (
                    frozenset({ActuatorCommandKind.CYCLE_SAFETY_OFF_GPU})
                    if self._safety_cycle_withheld(record, post_process_process.device_index, now)
                    else frozenset()
                )
                acted = self._execute_next_actuation(
                    verdict=verdict,
                    applied=record.applied_actuations,
                    post_process_process=post_process_process,
                    now=now,
                    job_id=str(job_id),
                    withheld_kinds=withheld_kinds,
                )
                if acted is not None:
                    record.last_step_at = now
                # A tick on which the held safety move was the only rung left has attempted nothing. It is not
                # recorded as an attempt, since an attempt is what lets the next evaluation borrow a service lane.
                safety_move_held = acted is None and any(
                    command.kind in withheld_kinds and command not in record.applied_actuations
                    for command in verdict.required_actuations
                )
                if not safety_move_held:
                    record.reclaim_requested = True
                    reclaim_action_available = acted is not None
                    issued_reclaim = True
        elif not record.reclaim_requested:
            reclaim_action_available = self._request_vram_reclaim(
                post_process_process,
                post_process_process.device_index,
            )
            record.reclaim_requested = True
            issued_reclaim = True
        if not safety_move_held:
            record.admission_reclaim_attempted = True

        if first_seen or (now - record.last_logged_at) >= _DEFER_LOG_INTERVAL_SECONDS:
            record.last_logged_at = now
            if safety_move_held:
                reclaim_note = "The move of safety off the card is held while a sampling job on the card can finish."
            elif issued_reclaim:
                reclaim_note = (
                    "Issued the available VRAM reclaim actions."
                    if reclaim_action_available
                    else "No VRAM reclaim action was available."
                )
            else:
                reclaim_note = "Idle VRAM reclaim already requested this episode."
            measured = verdict.measured
            device_free_mb = measured.device_free_mb
            available_mb = measured.available_mb
            arithmetic = (
                f"{available_mb:.0f} MB available from device-free {device_free_mb:.0f} MB minus "
                f"{measured.outstanding_reservations_mb:.0f} MB outstanding reservations and "
                f"{measured.noise_buffer_mb:.0f} MB noise"
                if available_mb is not None and device_free_mb is not None
                else verdict.stated
            )
            logger.warning(
                f"Deferring post-processing for job {job_id}: candidate {reserve_vram_mb:.0f} MB does not fit "
                f"the measured device room on card {post_process_process.device_index} ({arithmetic}). "
                f"{reclaim_note}",
            )

        # The decision inputs, persisted for offline analysis. Called every deferral tick; the sink coalesces
        # a sustained deferral into one opening record plus bounded heartbeats (independent of the log throttle
        # above, so the two cannot drift into lockstep or mask each other).
        if self._decision_sink is not None:
            measured = verdict.measured
            self._decision_sink(
                decision_kind=DecisionKind.PP_DEFERRAL,
                subject=key,
                verdict=DecisionVerdict.DEFER,
                reason=verdict.reason or "pp_does_not_fit",
                inputs={
                    "device_index": post_process_process.device_index,
                    "candidate_delta_mb": round(reserve_vram_mb, 1),
                    "device_free_mb": _round_or_none(measured.device_free_mb),
                    "available_mb": _round_or_none(measured.available_mb),
                    "outstanding_reservations_mb": round(measured.outstanding_reservations_mb, 1),
                    "noise_buffer_mb": round(measured.noise_buffer_mb, 1),
                },
                timestamp=now,
            )

    def _prune_deferrals(self, pending: tuple[HordeJobInfo, ...]) -> None:
        """Drop deferral bookkeeping for jobs that have left the pending queue (dispatched, aged, faulted)."""
        pending_ids = {str(job.sdk_api_job_info.id_) for job in pending}
        for key in list(self._deferrals):
            if key not in pending_ids:
                del self._deferrals[key]
                # The subject left the pending queue: close any open deferral decision for it with a final
                # resolving record (a resolving verdict for an untracked subject is dropped by the sink).
                if self._decision_sink is not None:
                    self._decision_sink(
                        decision_kind=DecisionKind.PP_DEFERRAL,
                        subject=key,
                        verdict=DecisionVerdict.NO_OP,
                        reason="left_pending_queue",
                    )

    async def start_post_processing(self) -> None:
        """Dispatch pending post-processing work, bypassing an unfittable head and aging out the unservable.

        Three behaviors keep a job whose chain cannot fit the lane's card from wedging the lane:

        - **Queue scan**: the first *fittable* pending job is dispatched, so an unfittable head never
          blocks the fittable jobs queued behind it. A chain that cannot share the card with the current
          sampler is treated the same way: it waits for the sampler while the scan looks for later work that
          can safely co-run.
        - **Aging escape**: a job that has been unfittable for longer than the admission-patience window is
          reported faulted without images, so the horde reissues it rather than the worker parking it forever.
        - **One-shot reclaim**: an unfittable job asks the scheduler to evict idle VRAM once per starvation
          episode, not once per scheduling tick.
        """
        self._release_borrowed_service_lanes_when_unused()
        pending = self._job_tracker.jobs_pending_post_processing
        self._prune_deferrals(pending)
        if not pending:
            return

        if self._state.post_processing_disabled_by_breaker:
            reason = self._state.post_processing_disabled_reason or "post-processing disabled for this session"
            for job_info in list(pending):
                # The latch's own drain is not a fresh over-commit: counting it would re-arm the window the
                # fault-count breaker recovers on, so the latch would keep itself set.
                await self._fault_without_images(job_info, reason=reason, feeds_breaker=False)
            return

        now = self._clock()
        since_last_scan = 0.0 if self._last_scan_at is None else max(0.0, now - self._last_scan_at)
        self._last_scan_at = now

        self._ensure_lane_liveness_for_pending_work()

        post_process_process = self._process_map.get_first_available_post_process_process()
        lane_yields = (
            post_process_process is not None
            and self._lane_yields_turn is not None
            and self._lane_yields_turn(post_process_process.device_index)
        )
        lane_running_a_chain = post_process_process is None and self._process_map.num_post_process_processes() > 0
        if lane_yields or lane_running_a_chain:
            self._hold_patience_of_queued_chains(since_last_scan)
        if lane_yields:
            # A job that cannot share the card with a chain was held by the chain that just ran, and
            # the two take the card in turns. The pending chains wait for that job's sampling window.
            await self._age_out_unfittable(now=now)
            return

        if post_process_process is not None and await self._try_dispatch_first_fittable(
            pending=pending,
            post_process_process=post_process_process,
            now=now,
        ):
            return

        # Deferral records are otherwise only created against a live lane process, so with the lane
        # absent (crashed, failed to start, or torn down without coming back) no patience clock would
        # ever start and these jobs would wait forever. Arm the clock here so the aging escape below
        # can fault them. Only a whole-card residency pause suppresses the clock: it has a live restore path
        # (the residency completion loop restarts the lane when the card is released) and heavy jobs are
        # expected to wait for it. A reclaim-ladder pause does NOT suppress it: the ladder restores the lane
        # only if the card recovers to HEALTHY, which is not guaranteed within the patience window (a card
        # stuck saturated may never recover), so its pending post-processing must run the liveness countdown
        # and age out to the raw-image fallback rather than wait on a lane that may never return.
        if (
            self._process_map.num_post_process_processes() == 0
            and self._process_lifecycle.post_process_pause_owner is not PauseOwner.WHOLE_CARD
        ):
            for job_info in pending:
                key = str(job_info.sdk_api_job_info.id_)
                if key not in self._deferrals:
                    self._deferrals[key] = _DeferralRecord(
                        first_deferred_at=now,
                        last_logged_at=now,
                        reclaim_requested=True,
                    )
                    logger.warning(
                        f"Post-processing lane has no process; starting the patience window for job "
                        f"{job_info.sdk_api_job_info.id_} (the job is faulted if the lane does not return).",
                    )

        # A no-image fault needs no lane, so age out unservable jobs whether or not the lane is free: a
        # busy or unfittable head must never hold a long-waiting job past its patience window.
        await self._age_out_unfittable(now=now)

    def _hold_patience_of_queued_chains(self, seconds: float) -> None:
        """Take ``seconds`` the lane was unavailable off the patience clock of each chain only queued for it.

        The patience window faults a chain the card cannot host. A chain waiting behind another chain, or
        for a job taking its turn on the card, is hostable and merely queued, so that time is not counted.
        A chain the arbiter has refused on its own price keeps aging, so chains flowing past it cannot
        park it.
        """
        if seconds <= 0:
            return
        for record in self._deferrals.values():
            if not record.refused_by_arbiter:
                record.first_deferred_at += seconds

    def is_service_lane_borrowed(self, kind: ActuatorCommandKind) -> bool:
        """Whether this PP drain currently holds a receipt for a service-lane pause of ``kind``.

        The self-heal backstop reads this to decide whether a reclaim-ladder lane pause has a live claimant: a
        pause this orchestrator borrowed has a responsible restore owner here and must not be lifted from under
        it, so the backstop only reclaims a ladder-owned pause that no receipt (and no saturation episode)
        claims.
        """
        return kind in self._borrowed_service_lane_actuations

    def _release_borrowed_service_lanes_when_unused(self) -> None:
        """Restore service lanes this PP drain borrowed once no post-processing job is actively using them.

        The loan makes room for a post-processing *dispatch*. While a job is being post-processed the pause
        stays in place (restoring its CUDA context before the chain allocates would recreate the exact non-fit
        the pause resolved), and adjacent dispatched jobs share the one bounded loan. A full drain (nothing
        queued and nothing active) restores immediately, as before.

        The added escape is for a stalled queue: a borrowed lane is a disaggregation lane, so holding it
        disables disaggregation, which routes work monolithic and sustains post-processing backlog the queue
        never fully drains. When no job has been actively post-processed for :data:`_BORROW_IDLE_RELEASE_SECONDS`
        the lane is restored even though jobs remain queued, so a disaggregation lane is never held hostage by
        post-processing work that only defers and ages out without ever dispatching. The owner-guarded actuator
        restore is idempotent, and the receipt-based set ensures this path never lifts a pause it did not
        acquire.
        """
        if not self._job_tracker.jobs_pending_post_processing and not self._job_tracker.jobs_being_post_processed:
            # The starvation episode is over: a future episode may borrow a service lane again.
            self._service_lane_borrow_suppressed = False

        if not self._borrowed_service_lane_actuations:
            self._borrow_idle_since = None
            return
        actuator = self._vram_actuator
        if actuator is None:
            return

        if self._job_tracker.jobs_being_post_processed:
            # A job is actively using the borrowed room; hold the loan and reset the idle clock so the release
            # window measures only uninterrupted idleness after the last dispatched job.
            self._borrow_idle_since = None
            return

        drained = not self._job_tracker.jobs_pending_post_processing
        if not drained:
            now = self._clock()
            if self._borrow_idle_since is None:
                self._borrow_idle_since = now
                return
            if (now - self._borrow_idle_since) < _BORROW_IDLE_RELEASE_SECONDS:
                return
            # The loan never led to a dispatch and the queue is stalled: return the disaggregation lane and do
            # not let this same episode re-borrow it, so the lane is not thrashed pause/restore every window.
            self._service_lane_borrow_suppressed = True

        self._borrow_idle_since = None
        # Reverse the reclaim order. The current drain contract borrows at most one lane, and retaining the
        # canonical unwind order keeps this robust if the eligible lane order grows later.
        for kind in (ActuatorCommandKind.PAUSE_COMPONENT_LANE, ActuatorCommandKind.PAUSE_VAE_LANE):
            if kind not in self._borrowed_service_lane_actuations:
                continue
            if kind is ActuatorCommandKind.PAUSE_COMPONENT_LANE:
                actuator.restore_component_lane(None)
            else:
                actuator.restore_vae_lane(None)
            self._borrowed_service_lane_actuations.discard(kind)

    def _ensure_lane_liveness_for_pending_work(self) -> None:
        """Ask lifecycle for a lane when pending work has no live dispatch target."""
        if self._process_map.num_post_process_processes() > 0:
            return

        pause_owner = self._process_lifecycle.post_process_pause_owner
        if pause_owner is PauseOwner.WHOLE_CARD:
            if (
                not self._whole_card_residency_active()
                and not self._job_tracker.jobs_pending_inference
                and not self._job_tracker.jobs_in_progress
            ):
                self._process_lifecycle.restore_post_process_off_gpu(owner=PauseOwner.WHOLE_CARD)
            return

        if pause_owner is None:
            self._process_lifecycle.start_post_process_processes()

    async def _try_dispatch_first_fittable(
        self,
        *,
        pending: tuple[HordeJobInfo, ...],
        post_process_process: HordeProcessInfo,
        now: float,
    ) -> bool:
        """Dispatch the first fittable pending job, deferring the ones ahead of it. Return whether one went.

        Faults on a job with no deliverable identity or result are terminal (re-running post-processing
        cannot fix them); the scan continues past a faulted job rather than letting it block the queue.
        """
        for completed_job_info in list(pending):
            if not self._is_deliverable(completed_job_info, post_process_process):
                await self._fault_and_abandon(completed_job_info, post_process_process)
                continue

            reserve_vram_mb = self._estimate_post_processing_vram_mb(completed_job_info, post_process_process)
            if await self._fault_if_exceeds_lane_cap(
                completed_job_info=completed_job_info,
                post_process_process=post_process_process,
                reserve_vram_mb=reserve_vram_mb,
            ):
                continue

            if (
                self._sampling_coresidency_check is not None
                and self._process_map.num_busy_with_inference(device_index=post_process_process.device_index) > 0
                and not self._sampling_coresidency_check(reserve_vram_mb)
            ):
                # The card cannot hold this chain alongside the sampling in progress; starting it now
                # would silently demand-page both for the whole overlap. Wait for the sampling to finish
                # (seconds; the dispatch-side gate keeps the next sampling job from jumping in over an
                # already-running chain). The patience record still arms so a pathological never-idle
                # card ages the job out to a no-image fault rather than parking it forever.
                key = str(completed_job_info.sdk_api_job_info.id_)
                if key not in self._deferrals:
                    self._deferrals[key] = _DeferralRecord(
                        first_deferred_at=now,
                        last_logged_at=now,
                        reclaim_requested=True,
                    )
                    logger.debug(
                        f"Deferring post-processing for job {completed_job_info.sdk_api_job_info.id_}: "
                        f"its chain ({reserve_vram_mb:.0f}MB) cannot share the card with the sampling in "
                        "progress; waiting for the card.",
                    )
                continue

            verdict = self._arbiter_admits_post_processing(
                completed_job_info=completed_job_info,
                post_process_process=post_process_process,
                reserve_vram_mb=reserve_vram_mb,
            )
            budget_enforced = bool(self._runtime_config.bridge_data.enable_vram_budget)
            if verdict is None or verdict.admits or not budget_enforced:
                if verdict is not None and not verdict.admits:
                    # With the budget off the verdict is advisory. Its cheapest rung that acts still runs, and
                    # the job dispatches regardless.
                    self._execute_next_actuation(
                        verdict=verdict,
                        applied=set(),
                        post_process_process=post_process_process,
                        now=now,
                        job_id=str(completed_job_info.sdk_api_job_info.id_),
                    )
                self._deferrals.pop(str(completed_job_info.sdk_api_job_info.id_), None)
                return await self._dispatch(
                    completed_job_info=completed_job_info,
                    post_process_process=post_process_process,
                    reserve_vram_mb=reserve_vram_mb,
                )

            self._note_deferral(
                job_id=completed_job_info.sdk_api_job_info.id_,
                post_process_process=post_process_process,
                reserve_vram_mb=reserve_vram_mb,
                verdict=verdict,
                now=now,
            )
        return False

    async def _age_out_unfittable(self, *, now: float) -> None:
        """Fault any job that has been unfittable past the admission-patience window.

        This is an admission decision, not a lane fault, but it still feeds the lane's fault breaker because
        the worker accepted post-processing work it could not host.
        """
        for job_info in list(self._job_tracker.jobs_pending_post_processing):
            job_id = job_info.sdk_api_job_info.id_
            record = self._deferrals.get(str(job_id))
            if record is None or (now - record.first_deferred_at) < _ADMISSION_PATIENCE_SECONDS:
                continue

            waited = now - record.first_deferred_at
            reason = (
                f"post-processing could not be admitted within {waited:.0f}s: no lane process, or its "
                "estimated peak never fit the lane card's free VRAM after commitments"
            )
            logger.warning(
                f"Post-processing for job {job_id} could not be admitted within {waited:.0f}s; faulting it."
            )
            await self._fault_without_images(job_info, reason=reason, feeds_breaker=True)
            self._deferrals.pop(str(job_id), None)

    async def _fault_without_images(self, job_info: HordeJobInfo, *, reason: str, feeds_breaker: bool) -> None:
        """Terminally fault a post-inference job without submitting raw images.

        Args:
            job_info: The job to fault.
            reason: Operator-facing reason recorded on the fault.
            feeds_breaker: Whether the fault counts toward the post-processing fault breaker's window. True only
                for work the worker accepted and could not host. The faults the latch itself issues must not
                count, or the breaker could never see a quiet window to recover on.
        """
        logger.error(
            f"Faulting job {job_info.sdk_api_job_info.id_} without images: {reason}. "
            "The horde will reissue it to another worker.",
        )
        if feeds_breaker:
            self._job_tracker.note_post_processing_overcommit_fault(PostProcessingFaultCause.VRAM_OVERCOMMIT)
        await self._job_tracker.fault_post_inference_job(job_info, reason=reason)
        self._deferrals.pop(str(job_info.sdk_api_job_info.id_), None)

    def _is_deliverable(self, completed_job_info: HordeJobInfo, post_process_process: HordeProcessInfo) -> bool:
        """Return whether the job has the identity, result, and operations post-processing needs."""
        if completed_job_info.job_image_results is None:
            logger.error("completed_job_info.job_image_results is None")
            return False
        if completed_job_info.sdk_api_job_info.id_ is None:
            logger.error("completed_job_info.sdk_api_job_info.id_ is None")
            return False
        if not completed_job_info.sdk_api_job_info.payload.post_processing:
            logger.error("Job queued for post-processing has no post-processing operations")
            return False
        return True

    async def _fault_and_abandon(
        self,
        completed_job_info: HordeJobInfo,
        post_process_process: HordeProcessInfo,
    ) -> None:
        """Terminally fault an undeliverable job and remove it from the pending post-processing queue."""
        reason = "job could not be started on the post-processing lane"
        await self._job_tracker.fault_post_inference_job(
            completed_job_info,
            reason=reason,
        )
        logger.error(f"Failed to start post-processing for job {completed_job_info.sdk_api_job_info.id_}")
        await self._job_tracker.abandon_pending_post_processing(completed_job_info)
        self._deferrals.pop(str(completed_job_info.sdk_api_job_info.id_), None)

    async def _dispatch(
        self,
        *,
        completed_job_info: HordeJobInfo,
        post_process_process: HordeProcessInfo,
        reserve_vram_mb: float,
    ) -> bool:
        """Send the job to the lane, reserving its peak; on send failure signal a lane replacement.

        Returns True when the job was handed to the lane (so the caller stops scanning), False when the
        send failed and the lane could not be marked for replacement (a starting/dead lane the caller
        should leave to recovery).
        """
        # Background removal is not run here: it has no in-graph path (its ``rembg`` stack is not in the
        # main venv) and is applied last on the image-utilities lane after this pass. Only the pure-torch
        # transforms (upscale/face-fix) go to the post-processing child.
        payload = completed_job_info.sdk_api_job_info.payload
        post_processing = payload.post_processing or []
        lane_forms = [form for form in post_processing if not is_strip_background_form(form)]
        message_sent_succeeded = post_process_process.safe_send_message(
            HordePostProcessControlMessage(
                control_flag=HordeControlFlag.START_POST_PROCESS,
                job_id=completed_job_info.sdk_api_job_info.id_,
                images_bytes=completed_job_info.images_bytes,
                post_processing=lane_forms,
                facefixer_strength=payload.facefixer_strength,
            ),
        )

        if not message_sent_succeeded:
            live_process = self._process_map.get_post_process_process()
            if live_process is None:
                return False

            if (
                not live_process.is_process_alive()
                or live_process.last_process_state == HordeProcessState.PROCESS_STARTING
            ):
                return False

            logger.error(f"Failed to start post-processing for job {completed_job_info.sdk_api_job_info.id_}")
            self._process_lifecycle.post_process_processes_should_be_replaced = True
            return True

        self._process_map.on_process_state_change(
            post_process_process.process_id,
            HordeProcessState.POST_PROCESSING,
        )
        # The chain loads its modules onto the card, so an unload the lane served earlier no longer describes
        # what it holds. The flag is the last command sent, as the inference and alchemy dispatches record
        # theirs. Left standing, the VRAM sweep would read the served unload as one in flight and never ask the
        # lane to give the modules back.
        post_process_process.last_control_flag = HordeControlFlag.START_POST_PROCESS
        self._process_map.on_last_job_reference_change(
            post_process_process.process_id,
            completed_job_info.sdk_api_job_info,
        )
        book_post_process_chain(
            self._reserve_ledger,
            job_id=str(completed_job_info.sdk_api_job_info.id_),
            reserve_vram_mb=reserve_vram_mb,
            ram_mb=self._estimate_post_processing_ram_mb(completed_job_info),
            lane=post_process_process,
        )
        await self._job_tracker.begin_post_processing(
            completed_job_info,
            process_id=post_process_process.process_id,
            process_launch_identifier=post_process_process.process_launch_identifier,
        )
        return True
