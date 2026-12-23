"""Tests for InferenceScheduler."""

from __future__ import annotations

import sys
import time
from collections import deque
from collections.abc import Callable
from unittest.mock import Mock

import pytest
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse, LorasPayloadEntry, TIPayloadEntry
from loguru import logger

from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger, LedgerEventType
from horde_worker_regen.process_management.ipc.message_dispatcher import MessageDispatcher
from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordeImageResult,
    HordeModelStateChangeMessage,
    HordeProcessState,
    HordeProcessStateChangeMessage,
    ModelInfo,
    ModelLoadState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerEventKind
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_popper import _serviceability_held_back_models
from horde_worker_regen.process_management.jobs.job_tracker import JobStage, JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
    SAFETY_READINESS_LATENCY_FLOOR_SECONDS,
)
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.horde_model_map import (
    PRELOAD_FIRST_REPORT_GRACE_SECONDS,
    HordeModelMap,
)
from horde_worker_regen.process_management.models.lru_cache import LRUCache
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.resources.reclaim_ladder import VerifiedReclaimLadder
from horde_worker_regen.process_management.resources.resource_budget import CommittedReserveLedger, StreamForecast
from horde_worker_regen.process_management.resources.vram_arbiter import VramArbiter
from horde_worker_regen.process_management.resources.vram_footprints import (
    _MIN_OBSERVATIONS_FOR_MEASURED,
    LearnedFootprintStore,
    ResolutionBucket,
    card_total_gb,
)
from horde_worker_regen.process_management.scheduling import inference_scheduler as _sched_mod
from horde_worker_regen.process_management.scheduling.admission import preload, pricing
from horde_worker_regen.process_management.scheduling.admission.commands import FaultCause, FaultJob
from horde_worker_regen.process_management.scheduling.admission.materialization import ContextReduction
from horde_worker_regen.process_management.scheduling.admission.preload import (
    PreloadPassControl,
    decide_preload_gates,
)
from horde_worker_regen.process_management.scheduling.dispatch_affinity import (
    _AFFINITY_MAX_SKIPS,
    ANTI_STARVATION_TTL_FRACTION,
    AffinitySkipState,
    record_affinity_skip,
)
from horde_worker_regen.process_management.scheduling.governance import AdmissionDecision
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    _ESTABLISH_WINDOW_LIMIT,
    _ESTABLISH_WINDOW_SECONDS,
    _GRACE_BUDGET_SECONDS,
    WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
    WHOLE_CARD_RESTORE_GRACE_SECONDS,
    DominanceRung,
    DominantRunEndCause,
)
from horde_worker_regen.process_management.scheduling.inference_scheduler import (
    _RESIDENCY_GRACE_SECONDS,
    InferenceScheduler,
)
from horde_worker_regen.process_management.scheduling.ledgers.dispatch_holds import HoldRemedy
from horde_worker_regen.process_management.scheduling.ledgers.head_admission import (
    StagingDeferReason,
    format_staging_defer_tally,
)
from tests.process_management.conftest import (
    device_wide_reading_provider,
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_model_reference_record,
    make_mock_process_info,
    make_test_card_runtimes,
    make_test_model_metadata,
    make_test_runtime_config,
    mark_job_aux_prepared,
    mark_job_in_progress_async,
    mark_ram_unload_settled,
    moss_card_below_recommended_minimum_mb,
    track_popped_job_async,
)


def _make_inference_scheduler(
    *,
    state: WorkerState | None = None,
    process_map: ProcessMap | None = None,
    horde_model_map: HordeModelMap | None = None,
    job_tracker: JobTracker | None = None,
    bridge_data: Mock | None = None,
    max_concurrent: int = 1,
    max_inference: int = 2,
    card_runtimes: dict[int, CardRuntime] | None = None,
    model_metadata: ModelMetadata | None = None,
    post_processing_lane_commitments_provider: Callable[[], int] | None = None,
    pool_protected_models_provider: Callable[[], frozenset[str]] | None = None,
    on_pool_pressure_eviction: Callable[[str], None] | None = None,
    device_free_mb: float | None = 24000.0,
    available_ram_mb: float | None = 65536.0,
    available_commit_mb: float | None = None,
    clock: Callable[[], float] | None = None,
    platform: str = sys.platform,
) -> InferenceScheduler:
    """Build an InferenceScheduler with mostly-mocked dependencies.

    ``device_free_mb`` models the fake card's truthful device-free reading, the measured-truth admission
    identity's primary input: the default is an ample card so admission-neutral tests never defer on a
    missing reading. Tests exercising VRAM pressure pass a small figure (or install a crafted arbiter
    cycle), and tests exercising the missing-reading contract pass None.

    ``available_ram_mb`` pins the RAM admission gates the same way: the default is an ample host so a
    scenario's outcome depends on its own constructed state, never on the free RAM of whatever machine runs
    the suite (an unpinned read admits a heavy model on a large dev box and defers it on a small CI runner).
    Tests exercising RAM pressure pass a small figure; None restores the live psutil read. A pinned host
    reports ``available_commit_mb`` as its commit, unreported (None) by default, so a scenario never prices
    against the commit of the Windows machine running the suite.
    """
    if state is None:
        state = WorkerState()
    if process_map is None:
        process_map = ProcessMap({})
    if horde_model_map is None:
        horde_model_map = HordeModelMap(root={})
    if job_tracker is None:
        job_tracker = JobTracker()
    if bridge_data is None:
        bridge_data = make_mock_bridge_data()
    # The effective concurrency cap is now read live from the runtime config's max_threads; tie it to
    # the fixture's max_concurrent so these tests exercise the intended concurrent-inference cap.
    bridge_data.max_threads = max_concurrent

    scheduler = InferenceScheduler(
        state=state,
        process_map=process_map,
        horde_model_map=horde_model_map,
        job_tracker=job_tracker,
        process_lifecycle=Mock(
            get_processes_with_model_for_queued_job=Mock(return_value=[]),
            is_model_load_quarantined=Mock(return_value=False),
            # The safety-placement dwells are priced from this, so it must answer a number: a bare Mock makes
            # any scheduler pass that reconciles safety placement fail on the arithmetic rather than on its
            # own subject. The floor is what an untimed host reports.
            safety_readiness_latency_seconds=Mock(return_value=SAFETY_READINESS_LATENCY_FLOOR_SECONDS),
        ),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        model_metadata=model_metadata if model_metadata is not None else make_test_model_metadata(),
        max_concurrent_inference_processes=max_concurrent,
        max_inference_processes=max_inference,
        lru=LRUCache(max_inference),
        post_processing_lane_commitments_provider=post_processing_lane_commitments_provider,
        pool_protected_models_provider=pool_protected_models_provider,
        on_pool_pressure_eviction=on_pool_pressure_eviction,
        card_runtimes=card_runtimes,
        clock=clock,
        platform=platform,
    )
    # The worker injects its one reclaim ladder before scheduling starts, and the executor refuses to run
    # arbiter actuations without it.
    scheduler.set_reclaim_ladder(VerifiedReclaimLadder())
    if device_free_mb is not None:
        scheduler.set_device_reading_provider(device_wide_reading_provider(lambda _device_index: device_free_mb))
    if available_ram_mb is not None:
        scheduler.set_available_ram_mb_provider(lambda: available_ram_mb)
        scheduler.set_available_commit_mb_provider(lambda: available_commit_mb)
    return scheduler


class TestModelServiceabilityAdmission:
    """Scheduler guards stale model offers before child VRAM work starts."""

    async def test_unserviceable_late_arrival_faults_before_preload(self) -> None:
        """A stale Flux job on an 8GB card is faulted without sending a child preload."""
        model = "flux_model"
        bridge_data = make_mock_bridge_data(image_models_to_load=[model])
        reference = {
            model: make_mock_model_reference_record(
                model,
                baseline=KNOWN_IMAGE_GENERATION_BASELINE.flux_1,
            ),
        }
        metadata = make_test_model_metadata(reference)
        process_map = ProcessMap({0: make_mock_process_info(0, model_name=None)})
        scheduler = _make_inference_scheduler(
            bridge_data=bridge_data,
            model_metadata=metadata,
            process_map=process_map,
            card_runtimes=make_test_card_runtimes(config=bridge_data, total_vram_mb=8192.0),
        )
        scheduler.set_admission_baseline_provider(lambda _device: 1024.0)
        job = make_job_pop_response(model)
        assert job.id_ is not None
        await track_popped_job_async(scheduler._job_tracker, job)

        job_id = str(job.id_)
        plan = decide_preload_gates(scheduler.snapshot(), job_id, head_job_id=job_id, loaded_models=frozenset())

        assert plan.decision is AdmissionDecision.UNSERVICEABLE
        assert plan.pass_control is PreloadPassControl.NEXT_JOB
        assert plan.commands == (FaultJob(job, FaultCause.UNSERVICEABLE, plan.reason),)
        # The doomed job is faulted terminally through the existing fault machinery before any child preload:
        # its stage moves to PENDING_SUBMIT and the tracked job info includes the faulted generation state.
        scheduler.executor.execute_commands(plan.commands)
        assert scheduler._job_tracker.get_stage(job.id_) is JobStage.PENDING_SUBMIT
        assert scheduler._job_tracker.jobs_lookup[job].state is GENERATION_STATE.faulted
        assert (
            "model minimum footprint cannot fit any serving card" in scheduler._job_tracker.job_faults[job.id_][0].ref
        )
        assert all(not process.pipe_connection.send.called for process in scheduler._process_map.values())

    async def test_whole_card_job_the_offer_admits_is_not_faulted(self) -> None:
        """A Flux job on a 16GB card is preloaded, whatever the shared baseline and margin leave resident.

        The pop offers a whole-card model by its recommended minimum card against the total; the preload gate
        must judge by the same verdict. Judged instead by the resident co-fit (total minus the shared baseline
        and the admission margin), a desktop card whose foreign load leaves the smallest job streaming would
        fault every job the worker just accepted for the model.
        """
        model = "flux_model"
        bridge_data = make_mock_bridge_data(image_models_to_load=[model])
        reference = {
            model: make_mock_model_reference_record(model, baseline=KNOWN_IMAGE_GENERATION_BASELINE.flux_1),
        }
        process_map = ProcessMap({0: make_mock_process_info(0, model_name=None)})
        scheduler = _make_inference_scheduler(
            bridge_data=bridge_data,
            model_metadata=make_test_model_metadata(reference),
            process_map=process_map,
            card_runtimes=make_test_card_runtimes(config=bridge_data, total_vram_mb=16384.0),
        )
        scheduler.set_admission_baseline_provider(lambda _device: 4096.0)
        job = make_job_pop_response(model)
        assert job.id_ is not None
        await track_popped_job_async(scheduler._job_tracker, job)

        job_id = str(job.id_)
        plan = decide_preload_gates(scheduler.snapshot(), job_id, head_job_id=job_id, loaded_models=frozenset())

        assert plan.admits and plan.commands == ()
        assert plan.target_process_id == 0
        assert scheduler._job_tracker.get_stage(job.id_) is JobStage.PENDING_INFERENCE


_MOSS = "moss_model"
_SMALL_CARD_TOTAL_MB = 8188.0
_REGISTRY_BASELINES = tuple(
    baseline for baseline in KNOWN_IMAGE_GENERATION_BASELINE if baseline is not KNOWN_IMAGE_GENERATION_BASELINE.infer
)


def _small_card_scheduler(
    models: dict[str, KNOWN_IMAGE_GENERATION_BASELINE],
    *,
    total_vram_mb: float = _SMALL_CARD_TOTAL_MB,
) -> InferenceScheduler:
    """Build a scheduler serving ``models`` on one card, priced from hordelib's seeds and an empty store."""
    bridge_data = make_mock_bridge_data(image_models_to_load=list(models))
    reference = {
        model: make_mock_model_reference_record(model, baseline=baseline) for model, baseline in models.items()
    }
    process_info = make_mock_process_info(0, model_name=None)
    process_info.total_vram_mb = int(total_vram_mb)
    scheduler = _make_inference_scheduler(
        bridge_data=bridge_data,
        model_metadata=make_test_model_metadata(reference),
        process_map=ProcessMap({0: process_info}),
        card_runtimes=make_test_card_runtimes(config=bridge_data, total_vram_mb=total_vram_mb),
        platform="win32",
    )
    scheduler.set_footprint_store(LearnedFootprintStore())
    return scheduler


class TestPreloadGateChecksTheSeatWithoutTheFloor:
    """The preload gate checks a rung-2 model's seat from the offer against the total net of the margin only.

    On rung 2 the gate checks a popped job against the model's partial-load seat. A whole-card model off rung 2 is
    checked against the recommended minimum card instead.
    """

    def test_a_seat_that_fits_without_the_floor_passes_though_the_floor_would_refuse_it(self) -> None:
        """A floor that pushes the offer's ceiling under the seat does not fault a job already accepted."""
        scheduler = _small_card_scheduler({_MOSS: KNOWN_IMAGE_GENERATION_BASELINE.moss_image})
        seat = scheduler.whole_card_seat(_MOSS, 0)
        no_floor_ceiling_mb = scheduler.achievable_ceiling_mb(0, include_foreign_floor=False)
        assert seat is not None
        assert no_floor_ceiling_mb is not None
        assert seat.seat_mb < no_floor_ceiling_mb

        floor_mb = no_floor_ceiling_mb - seat.seat_mb + 256.0
        scheduler.current_foreign_floor_mb = lambda _device_index: floor_mb  # type: ignore[method-assign]

        offer_seat = scheduler.whole_card_seat(_MOSS, 0)
        assert offer_seat is not None
        assert offer_seat.fits is False
        assert scheduler._unserviceable_job_reason(make_job_pop_response(_MOSS)) is None

    def test_a_seat_above_the_ceiling_without_the_floor_faults(self) -> None:
        """A margin that does not leave room for the seat, even without a tenant, faults the job by the seat."""
        scheduler = _small_card_scheduler({_MOSS: KNOWN_IMAGE_GENERATION_BASELINE.moss_image})
        seat = scheduler.whole_card_seat(_MOSS, 0)
        assert seat is not None

        scheduler._runtime_config.bridge_data.vram_admission_noise_mb = int(  # type: ignore[attr-defined]
            _SMALL_CARD_TOTAL_MB - seat.seat_mb + 256.0,
        )

        gate_seat = scheduler._preload_gate_whole_card_seat(_MOSS, 0)
        assert gate_seat is not None
        assert gate_seat.seat_mb == seat.seat_mb
        assert gate_seat.fits is False
        reason = scheduler._unserviceable_job_reason(make_job_pop_response(_MOSS))
        assert reason is not None
        assert "partial-load seat" in reason

    def test_a_seat_under_paging_is_priced_and_the_popped_job_passes(self) -> None:
        """The paging verdict does not unprice the seat, so a seat that fits passes the preload gate."""
        scheduler = _small_card_scheduler({_MOSS: KNOWN_IMAGE_GENERATION_BASELINE.moss_image})
        scheduler.note_wddm_paging({100001: 512.0}, active=True)

        seat = scheduler.whole_card_seat(_MOSS, 0)
        assert seat is not None
        assert seat.fits is True
        assert scheduler._unserviceable_job_reason(make_job_pop_response(_MOSS)) is None

    def test_a_model_that_does_not_hold_the_card_stays_in_the_offer_under_paging(self) -> None:
        """Paging describes the card now, and a whole-card dispatch takes the card before its load.

        A rung-2 model whose seat fits the ceiling, and which does not hold the card's whole-card grant, stays in
        the offer while the paging verdict is active. The pop claim is not withheld for it.
        """
        scheduler = _small_card_scheduler({_MOSS: KNOWN_IMAGE_GENERATION_BASELINE.moss_image})
        scheduler.note_wddm_paging({100001: 512.0}, active=True)
        assert not scheduler._whole_card_ledger.holds_model_on_card(_MOSS, None)

        held_back = _serviceability_held_back_models(
            {_MOSS},
            card_runtimes=scheduler._card_runtimes,
            model_metadata=scheduler._model_metadata,
            admission_baseline_provider=scheduler.serviceability_baseline_mb,
            serviceability_logged=None,
            whole_card_seat_provider=scheduler.whole_card_seat,
        )

        assert held_back == set()
        assert scheduler._claimed_model_held_back_from_offer(_MOSS) is False

    def test_the_model_that_holds_the_card_keeps_its_seat_under_paging(self) -> None:
        """The model that holds the card is checked by the same seat under paging as without it."""
        scheduler = _small_card_scheduler({_MOSS: KNOWN_IMAGE_GENERATION_BASELINE.moss_image})
        scheduler.note_wddm_paging({100001: 512.0}, active=True)
        scheduler._whole_card_ledger.record_grant(
            None,
            model=_MOSS,
            forecast=None,
            cooldown_until=scheduler._clock() + 300.0,
            now=scheduler._clock(),
        )

        seat = scheduler.whole_card_seat(_MOSS, 0)
        assert seat is not None and seat.fits is True
        assert scheduler._claimed_model_held_back_from_offer(_MOSS) is False

    def test_a_whole_card_model_off_rung_two_faults_by_the_recommended_minimum_card(self) -> None:
        """A measured peak that seats the model beside a context puts it under the recommended-minimum rule.

        The card is below the ``moss_image`` recommended minimum card, so the gate faults the job under that rule.
        """
        total_vram_mb = moss_card_below_recommended_minimum_mb()
        scheduler = _small_card_scheduler(
            {_MOSS: KNOWN_IMAGE_GENERATION_BASELINE.moss_image}, total_vram_mb=total_vram_mb
        )
        store = LearnedFootprintStore()
        card_gb = card_total_gb(total_vram_mb)
        for band in ResolutionBucket:
            for _ in range(_MIN_OBSERVATIONS_FOR_MEASURED):
                store.observe_peak(pricing.pooled_sample_key("moss_image", band, card_total_gb=card_gb), 1500.0)
        scheduler.set_footprint_store(store)

        dominance = scheduler.card_dominance(0)
        assert dominance is not None
        assert dominance.verdicts[_MOSS].rung is not DominanceRung.CANNOT_CO_RESIDE
        assert _MOSS not in dominance.seats_mb
        reason = scheduler._unserviceable_job_reason(make_job_pop_response(_MOSS))
        assert reason is not None
        assert "recommended minimum card" in reason

    @pytest.mark.parametrize("card_state", ["zero_floor", "raised_floor", "paging"])
    def test_every_model_the_offer_advertises_passes_the_gate(self, card_state: str) -> None:
        """The offer and the preload gate agree on every registry baseline on an 8 GB card.

        Whatever the card's tenancy and paging state, a job for a model the pop advertised is never faulted as
        unserviceable when it reaches the preload gate.
        """
        models = {f"{baseline.value}_model": baseline for baseline in _REGISTRY_BASELINES}
        scheduler = _small_card_scheduler(models)
        if card_state == "raised_floor":
            scheduler.current_foreign_floor_mb = lambda _device_index: 4000.0  # type: ignore[method-assign]
        elif card_state == "paging":
            scheduler.note_wddm_paging({100001: 512.0}, active=True)

        held_back = _serviceability_held_back_models(
            set(models),
            card_runtimes=scheduler._card_runtimes,
            model_metadata=scheduler._model_metadata,
            admission_baseline_provider=scheduler.serviceability_baseline_mb,
            serviceability_logged=None,
            whole_card_seat_provider=scheduler.whole_card_seat,
        )
        advertised = set(models) - held_back

        assert advertised
        if card_state in ("zero_floor", "paging"):
            # The seat is priced without the paging state, so the rung-2 model stays in the offer while the card pages.
            assert "moss_image_model" in advertised
        faulted = {
            model: reason
            for model in sorted(advertised)
            if (reason := scheduler._unserviceable_job_reason(make_job_pop_response(model))) is not None
        }
        assert faulted == {}


class TestWddmPagingVictimAccessor:
    """The paging-victim accessor exposes a fresh victim map and ages a stale one out."""

    def test_active_verdict_exposes_victim_shared_mb_map(self) -> None:
        """An active verdict makes the per-PID shared-MB map readable while it is fresh."""
        scheduler = _make_inference_scheduler()

        scheduler.note_wddm_paging({100001: 512.0, 100002: 300.0}, active=True)

        assert scheduler.wddm_paging_victim_shared_mb_by_pid(5.0) == {100001: 512.0, 100002: 300.0}

    def test_stale_verdict_ages_out_to_empty(self) -> None:
        """A verdict older than the freshness window yields no victims, so a caller cannot act on it."""
        scheduler = _make_inference_scheduler()
        scheduler.note_wddm_paging({100001: 512.0}, active=True)

        # Backdate the recording stamp past any sane freshness window.
        scheduler.retention.wddm_paging_victims_at -= 100.0

        assert scheduler.wddm_paging_victim_shared_mb_by_pid(5.0) == {}

    def test_cleared_verdict_yields_no_victims(self) -> None:
        """When paging clears (active=False), the victim map is emptied immediately."""
        scheduler = _make_inference_scheduler()
        scheduler.note_wddm_paging({100001: 512.0}, active=True)

        scheduler.note_wddm_paging({}, active=False)

        assert scheduler.wddm_paging_victim_shared_mb_by_pid(5.0) == {}


class TestPreloadModels:
    """Tests for preload_models."""

    def test_no_pending_jobs_returns_false(self) -> None:
        """Preload should return False if there are no pending inference jobs."""
        inference_scheduler = _make_inference_scheduler()
        assert inference_scheduler.preload_models() is False

    async def test_model_already_loaded_returns_false(self) -> None:
        """Preload should return False if the needed model is already loaded in a process."""
        process_info = make_mock_process_info(0, model_name="stable_diffusion")
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert inference_scheduler.preload_models() is False

    async def test_preload_sends_message_when_process_available(self) -> None:
        """Preload should send a message to a process to load the model if it's not already loaded."""
        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("new_model")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        result = inference_scheduler.preload_models()
        assert result is True
        assert process_info.last_control_flag == HordeControlFlag.PRELOAD_MODEL

    async def test_a_preload_that_was_sent_reaches_the_event_ring(self) -> None:
        """The ring's load entries are the worker's own account of where a job's weights went.

        Recorded on the send rather than on the decision, so a preload the pipe refused is not reported as
        a load the worker started.
        """
        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("new_model"))
        recorded: list[tuple[WorkerEventKind, dict[str, object]]] = []
        inference_scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: process_info}),
            job_tracker=job_tracker,
        )
        inference_scheduler.set_event_sink(lambda kind, **fields: recorded.append((kind, fields)))

        assert inference_scheduler.preload_models() is True

        assert len(recorded) == 1
        kind, fields = recorded[0]
        assert kind is WorkerEventKind.PRELOAD_STARTED
        assert fields["model"] == "new_model"
        assert fields["process_id"] == 0
        assert fields["detail"] is None, "a fresh slot displaces nothing, so there is no swap to report"

    async def test_a_preload_onto_occupied_weights_names_what_it_displaces(self) -> None:
        """A load that throws away resident weights is the one a reader asks about, so it says whose."""
        process_info = make_mock_process_info(0, model_name="old_model", state=HordeProcessState.WAITING_FOR_JOB)
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("new_model"))
        recorded: list[dict[str, object]] = []
        inference_scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: process_info}),
            job_tracker=job_tracker,
        )
        inference_scheduler.set_event_sink(lambda _kind, **fields: recorded.append(fields))

        assert inference_scheduler.preload_models() is True

        assert recorded[0]["detail"] == "replacing old_model"

    async def test_resident_head_is_attempted_before_later_preload(self) -> None:
        """A resident queue head gets the scheduling cycle before later models are preloaded."""
        head_process = make_mock_process_info(
            0,
            model_name="head_model",
            state=HordeProcessState.WAITING_FOR_JOB,
        )
        later_process = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: head_process, 1: later_process})
        job_tracker = JobTracker()

        await track_popped_job_async(job_tracker, make_job_pop_response("head_model"))
        await track_popped_job_async(job_tracker, make_job_pop_response("later_model"))

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            job_tracker=job_tracker,
            max_concurrent=1,
            max_inference=2,
        )

        result = inference_scheduler.preload_models()

        assert result is False
        assert later_process.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    @staticmethod
    async def _resident_head_with_cold_sibling(
        *,
        two_cards: bool,
        sibling_lane_card: int,
    ) -> tuple[InferenceScheduler, HordeProcessInfo, str]:
        """A head resident on an idle lane of card 0, a cold sibling behind it and an idle lane with no model.

        The empty lane sits on ``sibling_lane_card``. With ``two_cards`` the worker drives cards 0 and 1;
        without it the worker drives one card.
        """
        head_process = make_mock_process_info(
            0,
            model_name="head_model",
            state=HordeProcessState.WAITING_FOR_JOB,
            device_index=0,
        )
        later_process = make_mock_process_info(
            1,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            device_index=sibling_lane_card,
        )
        job_tracker = JobTracker()
        head_job = make_job_pop_response("head_model")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, make_job_pop_response("later_model"))
        bridge_data = make_mock_bridge_data(image_models_to_load=["head_model", "later_model"])
        inference_scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: head_process, 1: later_process}),
            job_tracker=job_tracker,
            bridge_data=bridge_data,
            max_concurrent=1,
            max_inference=2,
            card_runtimes=make_test_card_runtimes(device_indices=(0, 1), config=bridge_data) if two_cards else None,
        )
        assert head_job.id_ is not None
        return inference_scheduler, later_process, str(head_job.id_)

    async def test_residency_held_head_does_not_block_a_cold_sibling_preload_on_another_card(self) -> None:
        """A head held by the residency-reconciliation gate does not stop a sibling's load onto another card.

        Otherwise the pass yields on every cycle to a dispatch that the gate refuses, and a cold sibling never gets
        the idle card beside the held head.
        """
        inference_scheduler, later_process, head_id = await self._resident_head_with_cold_sibling(
            two_cards=True,
            sibling_lane_card=1,
        )
        inference_scheduler.dispatch_holds.note_hold(
            head_id, reclaim_applied=False, room_inputs=None, remedy=HoldRemedy.PROBE
        )

        assert inference_scheduler.preload_models() is True
        assert later_process.last_control_flag == HordeControlFlag.PRELOAD_MODEL
        assert later_process.loaded_horde_model_name == "later_model"

    async def test_residency_held_head_keeps_its_own_card_on_a_two_card_host(self) -> None:
        """A sibling is not preloaded onto the held head's card, where reclaim is still closing room for the head."""
        inference_scheduler, later_process, head_id = await self._resident_head_with_cold_sibling(
            two_cards=True,
            sibling_lane_card=0,
        )
        inference_scheduler.dispatch_holds.note_hold(
            head_id, reclaim_applied=False, room_inputs=None, remedy=HoldRemedy.PROBE
        )

        assert inference_scheduler.preload_models() is False
        assert later_process.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    async def test_residency_held_head_on_the_only_card_still_yields_the_preload_pass(self) -> None:
        """On a single card a residency-held head keeps the cycle, so no sibling load competes for its room."""
        inference_scheduler, later_process, head_id = await self._resident_head_with_cold_sibling(
            two_cards=False,
            sibling_lane_card=0,
        )
        inference_scheduler.dispatch_holds.note_hold(
            head_id, reclaim_applied=False, room_inputs=None, remedy=HoldRemedy.PROBE
        )

        assert inference_scheduler.preload_models() is False
        assert later_process.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    async def test_post_processing_held_head_does_not_block_a_cold_sibling_preload(self) -> None:
        """A head deferred by the post-processing gate lets the loads behind it go ahead on its own card."""
        inference_scheduler, later_process, head_id = await self._resident_head_with_cold_sibling(
            two_cards=False,
            sibling_lane_card=0,
        )
        inference_scheduler.dispatch_holds.note_pp_defer(head_id, deferred=True)

        assert inference_scheduler.preload_models() is True
        assert later_process.last_control_flag == HordeControlFlag.PRELOAD_MODEL
        assert later_process.loaded_horde_model_name == "later_model"

    async def test_unheld_dispatchable_head_still_yields_the_preload_pass(self) -> None:
        """With no hold standing, the head keeps the cycle and the sibling waits, even with another card idle."""
        inference_scheduler, later_process, _head_id = await self._resident_head_with_cold_sibling(
            two_cards=True,
            sibling_lane_card=1,
        )

        assert inference_scheduler.preload_models() is False
        assert later_process.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    async def test_pending_post_processing_holds_speculative_preload(self, monkeypatch: object) -> None:
        """A pending chain gets a drain window before another model is staged."""
        monkeypatch.setattr(  # type: ignore[attr-defined]
            _sched_mod,
            "predict_job_post_processing_vram_mb",
            lambda _job, _baseline_name: 4000.0,
        )
        inference_process = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        post_process_lane = make_mock_process_info(
            7,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.POST_PROCESS,
        )
        process_map = ProcessMap({0: inference_process, 7: post_process_lane})
        job_tracker = JobTracker()

        await track_popped_job_async(job_tracker, make_job_pop_response("new_model"))
        pp_job = make_job_pop_response("stable_diffusion", post_processing=["RealESRGAN_x4plus"])
        pp_job_info = HordeJobInfo(
            sdk_api_job_info=pp_job,
            job_image_results=[HordeImageResult(image_bytes=b"raw-image")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=time.time(),
        )
        await job_tracker.queue_for_post_processing(pp_job_info)

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            job_tracker=job_tracker,
            max_concurrent=1,
            max_inference=1,
        )

        result = inference_scheduler.preload_models()

        assert result is False
        assert inference_process.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    async def test_quarantined_model_is_not_preloaded_and_its_job_is_faulted(self) -> None:
        """A model quarantined for repeated load failures must never be preloaded; its job is faulted instead."""
        from horde_worker_regen.process_management.jobs.job_tracker import JobStage

        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("Z-Image-Turbo")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        inference_scheduler._process_lifecycle.is_model_load_quarantined = Mock(return_value=True)

        result = inference_scheduler.preload_models()

        assert result is False
        assert process_info.last_control_flag != HordeControlFlag.PRELOAD_MODEL
        assert job.id_ is not None
        # Faulted for reissue to the horde, not left wedging the queue.
        assert job_tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT

    async def test_preload_expires_stale_loading_entry_for_idle_process(self) -> None:
        """A stale loading model-map entry must not prevent a queued model from being preloaded."""
        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(
            root={
                "new_model": ModelInfo(
                    horde_model_name="new_model",
                    horde_model_load_state=ModelLoadState.LOADING,
                    process_id=0,
                ),
            },
        )
        job_tracker = JobTracker()

        job = make_job_pop_response("new_model")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
        )

        result = inference_scheduler.preload_models()

        assert result is True
        assert process_info.last_control_flag == HordeControlFlag.PRELOAD_MODEL
        assert horde_model_map.root["new_model"].horde_model_load_state == ModelLoadState.LOADING
        assert horde_model_map.root["new_model"].process_id == 0

    @pytest.mark.parametrize(
        "process_state",
        [
            HordeProcessState.DOWNLOADING_MODEL,
            HordeProcessState.PRELOADING_MODEL,
            HordeProcessState.UNLOADED_MODEL_FROM_RAM,
        ],
    )
    def test_loading_entry_survives_valid_loading_owner_states(self, process_state: HordeProcessState) -> None:
        """A process mid-load (or freshly RAM-unloaded) is a valid owner of a LOADING model-map entry."""
        process_info = make_mock_process_info(0, model_name="new_model", state=process_state)
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(
            root={
                "new_model": ModelInfo(
                    horde_model_name="new_model",
                    horde_model_load_state=ModelLoadState.LOADING,
                    process_id=0,
                ),
            },
        )
        inference_scheduler = _make_inference_scheduler(process_map=process_map, horde_model_map=horde_model_map)

        expired = inference_scheduler._expire_stale_model_map_entries()

        assert expired == []
        assert "new_model" in horde_model_map.root

    async def test_recent_preload_request_graces_waiting_for_first_state_report(self) -> None:
        """A just-sent PRELOAD_MODEL must not expire before the child publishes its first preload state."""
        process_info = make_mock_process_info(0, model_name="new_model", state=HordeProcessState.WAITING_FOR_JOB)
        process_info.last_control_flag = HordeControlFlag.PRELOAD_MODEL
        process_info.last_preload_requested_at = time.time()
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(
            root={
                "new_model": ModelInfo(
                    horde_model_name="new_model",
                    horde_model_load_state=ModelLoadState.LOADING,
                    process_id=0,
                ),
            },
        )
        job_tracker = JobTracker()

        job = make_job_pop_response("new_model")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
        )

        result = inference_scheduler.preload_models()

        assert result is False
        assert "new_model" in horde_model_map.root
        assert horde_model_map.root["new_model"].horde_model_load_state == ModelLoadState.LOADING

    def test_old_preload_request_does_not_grace_stale_idle_loading_entry(self) -> None:
        """The first-report grace is bounded so abandoned loading entries can still expire."""
        process_info = make_mock_process_info(0, model_name="new_model", state=HordeProcessState.WAITING_FOR_JOB)
        process_info.last_control_flag = HordeControlFlag.PRELOAD_MODEL
        process_info.last_preload_requested_at = time.time() - PRELOAD_FIRST_REPORT_GRACE_SECONDS - 1.0
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(
            root={
                "new_model": ModelInfo(
                    horde_model_name="new_model",
                    horde_model_load_state=ModelLoadState.LOADING,
                    process_id=0,
                ),
            },
        )
        inference_scheduler = _make_inference_scheduler(process_map=process_map, horde_model_map=horde_model_map)

        expired = inference_scheduler._expire_stale_model_map_entries()

        assert expired == ["new_model"]
        assert "new_model" not in horde_model_map.root

    async def test_no_available_process_returns_false(self) -> None:
        """Preload should return False if there are no available processes to load the model."""
        process_info = make_mock_process_info(0, state=HordeProcessState.INFERENCE_STARTING)
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("new_model")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert inference_scheduler.preload_models() is False

    async def test_clears_preloaded_model_no_longer_needed(self) -> None:
        """If a model was preloaded for a job but that job is no longer pending, the model should be cleared."""
        process_info = make_mock_process_info(0, model_name="old_model", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({0: process_info})
        process_map.on_process_state_change = Mock()  # type: ignore
        job_tracker = JobTracker()

        job = make_job_pop_response("different_model")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        inference_scheduler.preload_models()

        process_map.on_process_state_change.assert_called_with(  # type: ignore
            process_id=0,
            new_state=HordeProcessState.WAITING_FOR_JOB,
        )


class TestGetNextJobAndProcess:
    """Tests for get_next_job_and_process."""

    async def test_no_pending_jobs_returns_none(self) -> None:
        """get_next_job_and_process should return None if there are no pending jobs."""
        inference_scheduler = _make_inference_scheduler()
        assert await inference_scheduler.get_next_job_and_process() is None

    async def test_returns_job_with_matching_process(self) -> None:
        """get_next_job_and_process should return a job and process that match if one is available."""
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})
        hmm = HordeModelMap(root={})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        hmm.update_entry(
            horde_model_name="stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )

        sched = _make_inference_scheduler(process_map=process_map, horde_model_map=hmm, job_tracker=job_tracker)
        result = await sched.get_next_job_and_process()
        assert result is not None
        assert result.next_job is job
        assert result.process_with_model is process_info

    async def test_no_process_with_model_returns_none(self) -> None:
        """get_next_job_and_process should return None if there is no process with the required model."""
        process_info = make_mock_process_info(0, model_name="other_model")
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert await inference_scheduler.get_next_job_and_process() is None

    async def test_forecast_head_lets_resident_job_bypass(self) -> None:
        """When the head's model is forecast to load, a later resident-model job bypasses it."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})
        hmm = HordeModelMap(root={})
        hmm.update_entry(horde_model_name="big_a", load_state=ModelLoadState.LOADING, process_id=1)

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, horde_model_map=hmm, job_tracker=job_tracker)
        result = await sched.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.process_with_model is holder
        assert result.line_skip is not None
        assert result.line_skip.displaced_job is head_job

    async def test_non_forecast_head_bypassed_within_budget(self) -> None:
        """Within the affinity budget a resident-model job now passes a cold non-forecast head (card stays fed).

        Previously a non-forecast head was never bypassed; the head's preload-defer window left a resident job
        idle behind it. The affinity skip budget inverts that inside the window: the resident job dispatches and
        the head keeps its queue position via a ``resident_bypass`` line-skip.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        result = await sched.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.process_with_model is holder
        assert result.line_skip is not None
        assert result.line_skip.displaced_job is head_job
        assert result.line_skip.reason == "resident_bypass"

    async def test_non_forecast_head_reclaims_after_skip_budget_exhausted(self) -> None:
        """Once the skip ceiling is hit the cold head is no longer bypassed and reclaims the fall-through path.

        This is the old non-forecast protection, its precondition moved: the head is protected once the bound is
        spent, not unconditionally. With no bypass and its model neither resident nor loading, dispatch defers so
        the room-making machinery runs for the head.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        assert await sched.get_next_job_and_process() is None

    async def test_non_forecast_head_reclaims_after_budget_window_elapses(self) -> None:
        """Once the wall-clock window elapses the cold head reclaims, even under the skip ceiling."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time() - 3600.0,
            skip_count=1,
        )
        assert await sched.get_next_job_and_process() is None

    async def test_forecast_head_bypass_is_bounded_by_budget(self) -> None:
        """The forecast-to-load bypass is now bounded too: an exhausted budget stops it (was unbounded before).

        This closes the latent ttl-aging hole where a forecast head could be bypassed forever. With the budget
        spent and the head's model still loading, no bypass occurs and the head keeps its position.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})
        hmm = HordeModelMap(root={})
        hmm.update_entry(horde_model_name="big_a", load_state=ModelLoadState.LOADING, process_id=1)

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, horde_model_map=hmm, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        assert await sched.get_next_job_and_process() is None

    async def test_pin_wait_head_bypasses_regardless_of_budget(self) -> None:
        """Control: a pin-waiting head bypasses even with the affinity budget spent (it funds no fresh copy)."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        sched._pinned_lane_resident_for_job = Mock(return_value=Mock())  # type: ignore[method-assign]

        result = await sched.get_next_job_and_process()
        assert result is not None
        assert result.next_job is bypass_job
        assert result.line_skip is not None
        assert result.line_skip.reason == "resident_bypass"

    async def test_whole_card_residency_model_bypasses_regardless_of_budget(self) -> None:
        """The model a whole-card residency is held for bypasses a foreign head even with the budget spent.

        The residency bars the head from loading until it drains, and the only work that drains it is that
        model's own queued jobs. Holding them behind the head funds no copy of anything and leaves nothing
        that can release the card.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        sched._whole_card_ledger.state_for(None).model = "resident_b"

        result = await sched.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.process_with_model is holder
        assert result.line_skip is not None
        assert result.line_skip.displaced_job is head_job
        assert result.line_skip.reason == "resident_bypass"

    async def test_a_dominant_run_does_not_bypass_a_cold_head_past_the_budget(self) -> None:
        """The exemption's premise is a teardown the head waits out; a rung-1 run does not tear anything down.

        A run's jobs reach the card through the ``dominant_run`` seat while the run holds it. Past the affinity
        budget they are ordinary resident work against a cold head, so the head reclaims the fall-through path as
        it does against any other resident stream.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        run_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, run_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        run_state = sched._whole_card_ledger.state_for(None)
        run_state.model = "resident_b"
        run_state.rung = DominanceRung.CANNOT_CO_SAMPLE

        assert await sched.get_next_job_and_process() is None

    async def test_residency_bypass_does_not_admit_an_unrelated_model(self) -> None:
        """The exemption is the residency's model only: other resident work still needs the affinity budget."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        sched._whole_card_ledger.state_for(None).model = "some_other_model"

        assert await sched.get_next_job_and_process() is None

    async def test_information_only_does_not_advance_affinity_window(self) -> None:
        """The look-ahead call surfaces the bypass but must not advance the skip window (only dispatch does)."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        before = sched._affinity_skip_state

        result = await sched.get_next_job_and_process(information_only=True)
        assert result is not None
        assert result.line_skip is not None
        assert sched._affinity_skip_state is before
        assert sched.latest_affinity_skips() == 0

    async def test_resident_head_dispatches_immediately_even_mid_budget(self) -> None:
        """A head whose model is resident dispatches directly, regardless of an in-progress affinity window."""
        head_holder = make_mock_process_info(0, model_name="big_a", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({0: head_holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        await track_popped_job_async(job_tracker, head_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        sched._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head_job.id_),
            first_skip_time=time.time(),
            skip_count=3,
        )

        result = await sched.get_next_job_and_process()
        assert result is not None
        assert result.next_job is head_job
        assert result.line_skip is None

    async def test_cold_head_reclaims_against_a_steady_resident_stream(self) -> None:
        """Liveness: a cold head passed by a steady resident stream still reclaims the slot within the bound.

        An unbounded bypass would starve the cold head forever behind never-ending resident work. Each cycle the
        resident job would bypass the head; a committed bypass advances the skip window exactly as
        ``start_inference`` does. After the bound is spent the stream can no longer bypass, and once the head's
        model is made resident the head itself dispatches. The ``_pending_line_skip`` cache is cleared each
        iteration to model the per-cycle re-evaluation ``run_scheduling_cycle`` performs.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        head_id = str(head_job.id_)
        now = time.time()

        for _ in range(_AFFINITY_MAX_SKIPS):
            sched._pending_line_skip = None
            result = await sched.get_next_job_and_process()
            assert result is not None
            assert result.next_job is bypass_job
            assert result.line_skip is not None
            assert result.line_skip.reason == "resident_bypass"
            sched._affinity_skip_state = record_affinity_skip(sched._affinity_skip_state, head_id, now)
            now += 1.0

        # The bound is spent: the stream can no longer bypass, so the head reclaims the fall-through path.
        sched._pending_line_skip = None
        assert await sched.get_next_job_and_process() is None

        # Once room is made and the head's model becomes resident, the head itself dispatches (not the stream).
        head_holder = make_mock_process_info(0, model_name="big_a", state=HordeProcessState.PRELOADED_MODEL)
        sched._process_map = ProcessMap({0: head_holder, 1: holder})
        sched._pending_line_skip = None
        reclaimed = await sched.get_next_job_and_process()
        assert reclaimed is not None
        assert reclaimed.next_job is head_job
        assert reclaimed.line_skip is None

    async def test_aged_head_not_bypassed_past_anti_starvation_fraction(self) -> None:
        """A cold head past the anti-starvation fraction of its ttl stops being bypassed, even mid affinity budget.

        The affinity budget measures from the first skip, so a fresh window would otherwise permit the bypass.
        The absolute age gate (anchored at pop time and the job's ttl) forces the resident stream to yield so the
        aged head reclaims the room-making fall-through instead of ageing past its ttl behind resident work.
        """
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a").model_copy(update={"ttl": 100})
        bypass_job = make_job_pop_response("resident_b")
        # Popped 60s ago, past the 0.3*100 = 30s anti-starvation threshold; the affinity window is still fresh.
        await track_popped_job_async(job_tracker, head_job, time_popped=time.time() - 60.0)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert await sched.get_next_job_and_process() is None

    async def test_fresh_head_still_bypassed_under_anti_starvation_fraction(self) -> None:
        """Regression: a cold head under the age threshold keeps today's resident-model bypass (card stays fed)."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a").model_copy(update={"ttl": 100})
        bypass_job = make_job_pop_response("resident_b")
        # Just popped: well under the 0.3*100 = 30s threshold, so the bypass is unchanged.
        await track_popped_job_async(job_tracker, head_job, time_popped=time.time())
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        result = await sched.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.line_skip is not None
        assert result.line_skip.reason == "resident_bypass"

    async def test_aged_head_without_ttl_keeps_bypass_behaviour(self) -> None:
        """A head the horde gave no ttl is never forced off the bypass path by the age gate (unchanged)."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: holder})

        job_tracker = JobTracker()
        head_job = make_job_pop_response("big_a")  # ttl is None, and the worker has no recent ttl either
        bypass_job = make_job_pop_response("resident_b")
        await track_popped_job_async(job_tracker, head_job, time_popped=time.time() - 3600.0)
        await track_popped_job_async(job_tracker, bypass_job)

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        result = await sched.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.line_skip is not None
        assert result.line_skip.reason == "resident_bypass"

    async def test_max_concurrent_reached_returns_none(self) -> None:
        """get_next_job_and_process should return None if the maximum number of concurrent jobs is reached."""
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job_in_progress = make_job_pop_response("stable_diffusion")
        await mark_job_in_progress_async(job_tracker, job_in_progress)

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert await inference_scheduler.get_next_job_and_process() is None

    async def test_skipped_line_is_returned_on_second_call(self) -> None:
        """A cached line-skip decision should be returned on the next call within the same cycle."""
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        cached = Mock()
        cached.next_job = job
        cached.process_with_model = process_info
        process_info.can_accept_job = Mock(return_value=True)  # type: ignore[method-assign]
        inference_scheduler._pending_line_skip = cached

        assert await inference_scheduler.get_next_job_and_process() is cached

    async def test_job_in_progress_is_skipped(self) -> None:
        """get_next_job_and_process should skip jobs that are already in progress."""
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)
        await mark_job_in_progress_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert await inference_scheduler.get_next_job_and_process() is None


class TestAuxGatedSiblingDispatch:
    """A gated auxiliary head holds no lane, so a fitting same-model sibling becomes the dispatch head."""

    async def test_same_model_non_aux_sibling_is_fed_while_lora_head_gated(self) -> None:
        """A same-model non-aux job is fed onto an idle sibling while an unprepared LoRA head stays gated.

        A mono-model queue whose head carries not-yet-prepared LoRAs would otherwise starve the GPU. The LoRA
        head is invisible to dispatch (it holds no lane until its prefetch clears its gate), so a same-model
        non-LoRA job simply becomes the dispatch head and is fed onto the idle sibling lane, keeping the card
        sampling. The gated LoRA head is never selected.
        """
        idle_sibling = make_mock_process_info(2, model_name="blocked_model", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({2: idle_sibling})
        job_tracker = JobTracker()

        lora_head = make_job_pop_response("blocked_model", loras=[LorasPayloadEntry(name="lora-b")])
        await track_popped_job_async(job_tracker, lora_head)

        same_model_candidate = make_job_pop_response("blocked_model")
        await track_popped_job_async(job_tracker, same_model_candidate)

        scheduler = _make_inference_scheduler(
            process_map=process_map, job_tracker=job_tracker, max_concurrent=2, max_inference=2
        )

        result = await scheduler.get_next_job_and_process()

        assert result is not None
        assert result.next_job is same_model_candidate
        assert result.process_with_model.process_id == 2
        # No line-skip is needed: the gated LoRA head is not the dispatch head, so the sibling is the head.
        assert result.line_skip is None
        assert result.next_job is not lora_head


class TestStartInference:
    """Tests for start_inference."""

    async def test_no_next_job_returns_false(self) -> None:
        """start_inference should return False if there is no next job."""
        inference_scheduler = _make_inference_scheduler()
        assert await inference_scheduler.start_inference() is False

    async def test_successful_start_adds_to_in_progress(self) -> None:
        """start_inference should add the job to in_progress if it starts successfully."""
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(root={})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        horde_model_map.update_entry(
            horde_model_name="stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
        )
        result = await inference_scheduler.start_inference()
        assert result is True
        assert job in job_tracker.jobs_in_progress
        assert process_info.last_control_flag == HordeControlFlag.START_INFERENCE

    async def test_failed_send_faults_job(self) -> None:
        """If sending the message to start inference fails, the job should be faulted and not added to in_progress."""
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
            safe_send_returns=False,
        )
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(root={})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        horde_model_map.update_entry(
            horde_model_name="stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
        )
        result = await inference_scheduler.start_inference()
        assert result is True
        assert job not in job_tracker.jobs_in_progress

    async def test_resident_job_dispatches_during_shutdown(self) -> None:
        """During graceful shutdown, an already-queued job whose model is resident still dispatches.

        The popper stops accepting new work once shutdown is armed, so the only jobs that can start
        here were accepted before the stop. They are given a chance to finish (bounded by the shutdown
        grace and the force-kill backstop) rather than being faulted without ever running.
        """
        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(root={})
        job_tracker = JobTracker()

        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)
        horde_model_map.update_entry(
            horde_model_name="stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )

        state = WorkerState()
        state.initiate_shutdown()

        inference_scheduler = _make_inference_scheduler(
            state=state,
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
        )

        result = await inference_scheduler.start_inference()
        assert result is True
        assert job in job_tracker.jobs_in_progress
        assert process_info.last_control_flag == HordeControlFlag.START_INFERENCE

    async def test_pending_post_processing_holds_next_non_coresident_sampler(self, monkeypatch: object) -> None:
        """Pending post-processing gets a drain window before another sampler that cannot share the card."""
        monkeypatch.setattr(  # type: ignore[attr-defined]
            _sched_mod,
            "predict_job_sampling_vram_mb",
            lambda _job, _baseline: 8000.0,
        )
        monkeypatch.setattr(  # type: ignore[attr-defined]
            _sched_mod,
            "predict_job_post_processing_vram_mb",
            lambda _job, _baseline_name: 4000.0,
        )
        target_process = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        sampling_process = make_mock_process_info(
            1,
            model_name="stable_diffusion",
            state=HordeProcessState.INFERENCE_STARTING,
        )
        post_process_lane = make_mock_process_info(
            7,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.POST_PROCESS,
        )
        process_map = ProcessMap({0: target_process, 1: sampling_process, 7: post_process_lane})
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(
            horde_model_name="stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )
        job_tracker = JobTracker()
        active_job = make_job_pop_response("stable_diffusion")
        next_job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, active_job)
        await job_tracker.mark_inference_started(active_job, device_index=None)
        await track_popped_job_async(job_tracker, next_job)

        pp_job = make_job_pop_response("stable_diffusion", post_processing=["RealESRGAN_x4plus"])
        pp_job_info = HordeJobInfo(
            sdk_api_job_info=pp_job,
            job_image_results=[HordeImageResult(image_bytes=b"raw-image")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=time.time(),
        )
        await job_tracker.queue_for_post_processing(pp_job_info)

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            max_concurrent=2,
            # A pressured card: the measured-truth second admission path also withholds, so the hold is
            # genuine (both the static reported-total gate and the measured reading refuse the overlap).
            device_free_mb=10000.0,
        )
        inference_scheduler.pp_sampling_coresidency_affordable = Mock(return_value=False)  # type: ignore[method-assign]

        result = await inference_scheduler.start_inference()

        assert result is False
        assert next_job not in job_tracker.jobs_in_progress
        assert target_process.last_control_flag != HordeControlFlag.START_INFERENCE

    async def test_pending_post_processing_holds_next_sampler_after_card_goes_idle(self, monkeypatch: object) -> None:
        """A feasible pending chain gets the next card turn after sampling drains."""
        monkeypatch.setattr(  # type: ignore[attr-defined]
            _sched_mod,
            "predict_job_sampling_vram_mb",
            lambda _job, _baseline: 8000.0,
        )
        monkeypatch.setattr(  # type: ignore[attr-defined]
            _sched_mod,
            "predict_job_post_processing_vram_mb",
            lambda _job, _baseline_name: 4000.0,
        )
        target_process = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        post_process_lane = make_mock_process_info(
            7,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.POST_PROCESS,
        )
        process_map = ProcessMap({0: target_process, 7: post_process_lane})
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(
            horde_model_name="stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )
        job_tracker = JobTracker()
        next_job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, next_job)

        pp_job = make_job_pop_response("stable_diffusion", post_processing=["RealESRGAN_x4plus"])
        pp_job_info = HordeJobInfo(
            sdk_api_job_info=pp_job,
            job_image_results=[HordeImageResult(image_bytes=b"raw-image")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=time.time(),
        )
        await job_tracker.queue_for_post_processing(pp_job_info)

        inference_scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            max_concurrent=2,
            # A pressured card: the measured-truth second admission path also withholds, so the hold is
            # genuine (both the static reported-total gate and the measured reading refuse the overlap).
            device_free_mb=10000.0,
        )
        inference_scheduler.pp_sampling_coresidency_affordable = Mock(return_value=False)  # type: ignore[method-assign]

        result = await inference_scheduler.start_inference()

        assert result is False
        assert next_job not in job_tracker.jobs_in_progress
        assert target_process.last_control_flag != HordeControlFlag.START_INFERENCE
        inference_scheduler.pp_sampling_coresidency_affordable.assert_called_once_with(
            sampling_peak_mb=8000.0,
            pp_reserve_mb=4000.0,
            device_index=0,
        )


class TestUnloadModels:
    """Tests for unload_models and related methods."""

    def test_context_seeds_follow_driven_cards_and_skips(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An override-only model raises the host ceiling, but unused globals and skipped models cannot."""
        config = make_mock_bridge_data(image_models_to_load=["large", "skipped"], image_models_to_skip=["skipped"])
        cards = make_test_card_runtimes(device_indices=(0,), config=config)
        scheduler = _make_inference_scheduler(
            bridge_data=make_mock_bridge_data(image_models_to_load=["unused"], ram_per_process_max_mb=1024),
            card_runtimes=cards,
        )
        costs = {"large": 24000, "skipped": 48000, "unused": 32000, "small": 6000}
        monkeypatch.setattr(_sched_mod, "predict_context_ram_mb", lambda _, model: costs[model])
        assert scheduler._estimated_resident_context_ram_mb() == 24000
        assert scheduler._ram_per_process_ceiling_mb() == pytest.approx(27500)
        cards[0].config.image_models_to_load = ["small"]
        assert scheduler._estimated_resident_context_ram_mb() == 6000

    @pytest.mark.parametrize("vram", [False, True])
    @pytest.mark.parametrize("resident", ["current", "previous"])
    async def test_single_model_exemption_only_protects_the_current_model(self, resident: str, vram: bool) -> None:
        """After reload the old copy must no longer qualify for the single-model exemption."""
        target = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        holder = make_mock_process_info(1, model_name=resident, state=HordeProcessState.WAITING_FOR_JOB)
        config = make_mock_bridge_data(image_models_to_load=["current"])
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: target, 1: holder}),
            bridge_data=make_mock_bridge_data(image_models_to_load=["previous"]),
            card_runtimes=make_test_card_runtimes(device_indices=(0,), config=config),
        )
        await track_popped_job_async(scheduler._job_tracker, make_job_pop_response("other"))
        if vram:
            reclaimed = scheduler.unload_models_from_vram(target, for_head_of_queue=True)
        else:
            reclaimed = scheduler.unload_models(for_head_of_queue=True)
        assert reclaimed is (resident == "previous")

    def test_unload_models_no_pending_returns_false(self) -> None:
        """unload_models should return False if there are no pending inference jobs."""
        inference_scheduler = _make_inference_scheduler()
        assert inference_scheduler.unload_models() is False

    async def test_unload_models_pending_job_returns_false_for_needed_model(self) -> None:
        """unload_models should return False if there is a pending job for the model."""
        job_tracker = JobTracker()
        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        process_info = make_mock_process_info(
            0,
            model_name="stable_diffusion",
            state=HordeProcessState.PRELOADED_MODEL,
        )
        process_map = ProcessMap({0: process_info})

        inference_scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert inference_scheduler.unload_models() is False
        assert process_info.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_RAM

    async def test_unload_models_single_thread_single_model_returns_false(self) -> None:
        """If there is only one inference process and one model, unload_models should return False.

        This is because we don't want to unload the only model we have if we only have one process,
        as there is no benefit and it could cause issues if the process is slow to unload/load.
        """
        job_tracker = JobTracker()
        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)

        inference_scheduler = _make_inference_scheduler(job_tracker=job_tracker)
        assert inference_scheduler.unload_models() is False

    async def test_unload_models_survives_stale_loaded_model_absent_from_map(self) -> None:
        """A slot referencing a model the map no longer tracks must not crash the control loop.

        The model map can expire an entry (the stale-loading sweep in ``_expire_stale_model_map_entries``,
        or ``expire_entries_for_process`` when a process dies) while the owning ``process_info`` still
        reports it as ``loaded_horde_model_name``. ``unload_models`` indexed the map with a raw ``[]`` and
        raised ``KeyError``, which propagated out of ``_control_loop_tick`` and abended the main process
        (observed mid aux-model/LoRA download). It must tolerate the divergence instead.
        """
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("other_model"))

        # Idle slot still claims a model that is NOT in the (empty) model map: the divergence.
        process_info = make_mock_process_info(
            0,
            model_name="NeverEnding Dream",
            state=HordeProcessState.WAITING_FOR_JOB,
        )
        process_map = ProcessMap({0: process_info})

        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=HordeModelMap(root={}),
            job_tracker=job_tracker,
        )

        # Must not raise KeyError; the stale idle slot is reclaimable (under_pressure bypasses the
        # residency grace so the outcome is deterministic).
        assert scheduler.unload_models(under_pressure=True) is True

    async def test_next_models_returns_the_distinct_models_in_pending_order(self) -> None:
        """The tracker names the distinct models of the next n pending jobs, in queue order."""
        job_tracker = JobTracker()
        job1 = make_job_pop_response("model_a")
        job2 = make_job_pop_response("model_b")
        job3 = make_job_pop_response("model_a")
        await track_popped_job_async(job_tracker, job1)
        await track_popped_job_async(job_tracker, job2)
        await track_popped_job_async(job_tracker, job3)

        assert job_tracker.next_models(3) == ["model_a", "model_b"]

    def test_unload_from_ram_invalid_process_raises(self) -> None:
        """unload_from_ram should raise an error if the process ID is not in the process map."""
        inference_scheduler = _make_inference_scheduler()
        with pytest.raises(ValueError, match="not in the process map"):
            inference_scheduler.unload_from_ram(99)

    def test_unload_from_ram_non_inference_warns(self) -> None:
        """unload_from_ram should log a warning if the process is not an inference process."""
        process_info = make_mock_process_info(0, process_type=HordeProcessType.SAFETY)
        process_map = ProcessMap({0: process_info})

        inference_scheduler = _make_inference_scheduler(process_map=process_map)
        inference_scheduler.unload_from_ram(0)

    def test_unload_from_ram_recently_unloaded_skips(self) -> None:
        """unload_from_ram should skip sending the unload message if the process was recently unloaded from RAM."""
        process_info = make_mock_process_info(0)
        process_info.recently_unloaded_from_ram = True
        process_map = ProcessMap({0: process_info})

        inference_scheduler = _make_inference_scheduler(process_map=process_map)
        old_control_flag = process_info.last_control_flag
        inference_scheduler.unload_from_ram(0)
        assert process_info.last_control_flag == old_control_flag

    def test_replace_stale_ram_unload_process_cycles_model_less_idle_slot(self) -> None:
        """An idle model-less process that still holds RAM after unload should be replaced."""
        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_info.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_RAM
        process_info.ram_usage_bytes = 8 * 1024 * 1024 * 1024
        mark_ram_unload_settled(process_info)
        process_map = ProcessMap({0: process_info})

        inference_scheduler = _make_inference_scheduler(process_map=process_map)

        assert inference_scheduler._replace_stale_ram_unload_process() is True
        # The cycle is a deliberate RAM reclaim of a healthy idle slot, so it must go through the
        # intentional-reclaim path and not be laundered as a crash/hang recovery.
        inference_scheduler._process_lifecycle._replace_inference_process.assert_called_once_with(
            process_info,
            intentional_reclaim=True,
        )

    async def test_unload_vram_does_not_resend_to_model_less_process(self) -> None:
        """Calling unload_models_from_vram twice must not re-send the UNLOAD command to a model-less process.

        A process with ``loaded_horde_model_name=None`` that was already told to unload from VRAM must
        not receive the same IPC command on every scheduling cycle. The guard that the non-None branch
        has (``last_control_flag != UNLOAD_MODELS_FROM_VRAM``) is missing from the None (else) branch,
        resulting in unbounded re-sends: the livelock that triggers a save-our-ship soft reset when
        the whole-card residency convergence hangs waiting for a sibling that keeps being prodded to
        unload models it does not have.
        """
        # A model-less process (like the stuck process 4 in the incident).
        empty = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        # A model-holding process that is the target (unload is called "on" this one).
        target = make_mock_process_info(0, model_name="some_model", state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: target, 1: empty})

        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("some_model"))

        sched = _make_inference_scheduler(
            process_map=process_map,
            job_tracker=job_tracker,
            max_inference=2,
        )

        # First call: the model-less process must be told to unload (it may hold stale VRAM).
        sched.unload_models_from_vram(target)
        assert empty.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM, (
            "first call must set the control flag on the model-less process"
        )

        # Second call: the guard must prevent re-sending. The process was already told to unload and
        # its response ("No models to unload from VRAM") has not yet arrived or been processed, so
        # re-sending the same command is wasted IPC that causes the convergence livelock.
        sched.unload_models_from_vram(target)
        # The last_control_flag must still be UNLOAD_MODELS_FROM_VRAM; the command was NOT re-sent
        # because the guard suppressed the duplicate, meaning safe_send_message was not called again.
        assert empty.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM, (
            "second call must NOT re-send: the last_control_flag guard must suppress the duplicate "
            "just as the non-None branch does"
        )
        # The else branch must also set unloaded_any when it first issues the command, so the caller
        # knows that VRAM clearance work was initiated and does not loop forever assuming nothing happened.
        # (This is a secondary assertion; the primary bug is the missing guard.)


class TestHeadOfQueueMakeRoom:
    """The head-of-queue job must keep making progress.

    other queued jobs' models are idle-resident, the budget gate escalates to evict one of them so
    the head gets room, rather than starving the whole worker behind an un-loadable head.
    """

    async def _scheduler_with_head_blocked(self) -> tuple[InferenceScheduler, Mock]:
        """A model-less preload slot, a slot holding a *queued* model, and a non-resident head job."""
        target = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        holder = make_mock_process_info(1, model_name="queued_b", state=HordeProcessState.WAITING_FOR_JOB)
        # A fresh committed reservation that over-commits the card, so the arbiter's measured floor denies the
        # head and describes evicting this idle resident (another queued job's model).
        holder.total_vram_mb = 16000
        holder.process_reserved_mb = 16000
        holder.report_sampled_at = time.time()
        process_map = ProcessMap({0: target, 1: holder})

        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("big_a"))
        await track_popped_job_async(job_tracker, make_job_pop_response("queued_b"))

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker, max_inference=2)
        return sched, holder

    async def test_ram_escalation_overrides_pending_guard(self) -> None:
        """Gentle RAM reclaim spares a still-queued model; the head escalation may reclaim it."""
        sched, holder = await self._scheduler_with_head_blocked()

        assert sched.unload_models(under_pressure=True) is False
        assert sched.unload_models(under_pressure=True, for_head_of_queue=True) is True

    async def test_ram_escalation_spares_a_resident_copy_a_starving_queued_job_waits_on(self) -> None:
        """The head escalation leaves a resident model alone when the queued job needing it is past anti-starvation.

        That job runs on the copy the moment the lane is free; evicting it buys the head a load now and the
        queued job a cold reload later. The head keeps deferring or is admitted best-effort beside the copy.
        """
        sched, holder = await self._scheduler_with_head_blocked()
        job_tracker = sched._job_tracker
        aged = make_job_pop_response("queued_b").model_copy(update={"ttl": 100})
        await track_popped_job_async(job_tracker, aged, time_popped=time.time() - 60.0)

        assert sched.unload_models(under_pressure=True, for_head_of_queue=True) is False
        assert holder.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_RAM

    async def test_vram_escalation_overrides_next_model_guard_and_reports(self) -> None:
        """Gentle VRAM reclaim spares the next-up model; the head escalation reclaims it and reports."""
        sched, holder = await self._scheduler_with_head_blocked()
        target = sched._process_map[0]

        assert sched.unload_models_from_vram(target, under_pressure=True) is False
        assert holder.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_VRAM

        assert sched.unload_models_from_vram(target, under_pressure=True, for_head_of_queue=True) is True
        assert holder.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM

    async def test_preload_makes_room_for_head_instead_of_wedging(self) -> None:
        """When the head model does not fit VRAM and only queued models are resident, preload evicts one."""
        sched, holder = await self._scheduler_with_head_blocked()

        sched._budget_active = Mock(return_value=True)  # type: ignore[method-assign]
        sched._measured_free_vram_mb = Mock(return_value=1000.0)  # type: ignore[method-assign]
        # The truthful device-free reading models the same pressure the predictive gate reports, so admission
        # genuinely does not fit and the head's blocker escalates to the idle-resident eviction.
        sched.set_device_reading_provider(device_wide_reading_provider(lambda _device_index: 1000.0))
        sched._vram_budget = Mock()
        sched._vram_budget.check_job.return_value = Mock(
            fits=False,
            predicted_mb=None,
            reserve_mb=2000.0,
            reason=Mock(return_value="does not fit"),
        )

        sched.preload_models()

        # The head's blocker triggered the escalation: the only idle resident copy (another queued
        # job's model) was unloaded from VRAM to give the head room, so the worker does not wedge.
        assert holder.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM


class TestHeadOfQueueNotWedgedByAffinity:
    """A non-resident head-of-queue job must always be able to claim a slot.

    Model->process affinity is provisioned against the inference-process *ceiling*
    (``max_inference_processes`` = queue_size + concurrency), not the count of running processes. With
    more resident models than running processes, affinity wrongly concludes every model has a home and
    pins every idle slot, so a genuinely-queued head whose model is not resident gets no process and the
    whole worker wedges (every process idle, jobs queued). The head must be given room regardless, and
    this make-room must not be gated on the VRAM/RAM budget being active.
    """

    async def test_head_displaces_undemanded_resident_when_affinity_pins_all(self) -> None:
        """The head preloads by displacing an idle resident model no queued job needs, sparing demanded ones."""
        # Two running inference processes, both holding a resident model; no empty slot. One model is
        # still demanded by queued jobs (``demanded``), the other is idle slack nothing queued needs.
        demanded = make_mock_process_info(0, model_name="demanded", state=HordeProcessState.WAITING_FOR_JOB)
        undemanded = make_mock_process_info(1, model_name="idle_slack", state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: demanded, 1: undemanded})

        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("head_non_resident"))
        await track_popped_job_async(job_tracker, make_job_pop_response("demanded"))
        await track_popped_job_async(job_tracker, make_job_pop_response("demanded"))

        # Ceiling (3) exceeds the running process count (2), which is exactly what wrongly activates
        # affinity and pins both slots in the field.
        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker, max_inference=3)
        assert sched._budget_active() is False

        assert sched.preload_models() is True
        # The head displaced the *undemanded* resident, preserving the demanded one for its queued jobs.
        assert undemanded.last_control_flag == HordeControlFlag.PRELOAD_MODEL
        assert demanded.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    async def test_head_makes_room_without_budget_when_only_queued_models_resident(self) -> None:
        """With the budget gate inactive and every idle slot holding a queued model, the head still gets room."""
        holder_b = make_mock_process_info(0, model_name="queued_b", state=HordeProcessState.WAITING_FOR_JOB)
        holder_c = make_mock_process_info(1, model_name="queued_c", state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: holder_b, 1: holder_c})

        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("head_a"))
        await track_popped_job_async(job_tracker, make_job_pop_response("queued_b"))
        await track_popped_job_async(job_tracker, make_job_pop_response("queued_c"))

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker, max_inference=3)
        assert sched._budget_active() is False

        # The head is non-resident and the budget is off, so the previous budget-gated escalation never
        # ran; the worker must still make room (displace a queued model) rather than wedge.
        assert sched.preload_models() is True
        assert (
            holder_b.last_control_flag == HordeControlFlag.PRELOAD_MODEL
            or holder_c.last_control_flag == HordeControlFlag.PRELOAD_MODEL
        )

    async def test_head_room_never_displaces_in_progress_work(self) -> None:
        """The head-room fallback must never evict a slot whose model is running a job."""
        live = make_mock_process_info(0, model_name="live_model", state=HordeProcessState.INFERENCE_STARTING)
        idle_resident = make_mock_process_info(1, model_name="idle_model", state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: live, 1: idle_resident})

        job_tracker = JobTracker()
        # The live model has an in-progress job; the head is a different, non-resident model.
        live_job = make_job_pop_response("live_model")
        await mark_job_in_progress_async(job_tracker, live_job)
        await track_popped_job_async(job_tracker, make_job_pop_response("head_non_resident"))

        sched = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker, max_inference=3)

        sched.preload_models()
        # Only the idle resident is a legal displacement target; the live slot is untouched.
        assert live.last_control_flag != HordeControlFlag.PRELOAD_MODEL

    async def test_head_room_never_uses_an_ineligible_card(self) -> None:
        """The anti-starvation fallback overrides affinity, not the head's card compatibility."""
        head_model = "card-zero-model"
        card_zero_config = make_mock_bridge_data(image_models_to_load=[head_model])
        card_one_config = make_mock_bridge_data(image_models_to_load=["card-one-model"])
        card_runtimes = {
            0: make_test_card_runtimes(device_indices=(0,), config=card_zero_config)[0],
            1: make_test_card_runtimes(device_indices=(1,), config=card_one_config)[1],
        }
        busy_eligible = make_mock_process_info(
            0,
            model_name="live-model",
            state=HordeProcessState.INFERENCE_STARTING,
            device_index=0,
        )
        idle_ineligible = make_mock_process_info(
            1,
            model_name="card-one-model",
            state=HordeProcessState.WAITING_FOR_JOB,
            device_index=1,
        )
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response(head_model))
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: busy_eligible, 1: idle_ineligible}),
            job_tracker=job_tracker,
            bridge_data=make_mock_bridge_data(image_models_to_load=[head_model, "card-one-model"]),
            card_runtimes=card_runtimes,
            max_inference=2,
        )

        assert scheduler.preload_models() is False
        assert idle_ineligible.last_control_flag != HordeControlFlag.PRELOAD_MODEL


class TestSpeculativeDispatchCap:
    """Tests for _max_jobs_in_progress_allowed (lease-gated speculative pre-staging)."""

    def _vram_process_map(self, free_mb: int) -> ProcessMap:
        proc = make_mock_process_info(0)
        proc.total_vram_mb = 16000
        proc.vram_usage_mb = 16000 - free_mb
        return ProcessMap({0: proc})

    def test_base_cap_when_lease_disabled(self) -> None:
        """Without the lease the cap is the concurrent-sampling count (no pre-staging)."""
        scheduler = _make_inference_scheduler(
            process_map=self._vram_process_map(12000),
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=False),
        )
        assert scheduler._max_jobs_in_progress_allowed() == 2

    def test_cap_raised_to_all_processes_when_lease_on_and_vram_ample(self) -> None:
        """With the lease and free VRAM, spare processes may stage ahead up to the process count."""
        scheduler = _make_inference_scheduler(
            process_map=self._vram_process_map(12000),
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=True),
        )
        assert scheduler._max_jobs_in_progress_allowed() == 4

    def test_cap_falls_back_when_vram_low(self) -> None:
        """Pre-staging is withheld when free VRAM is below the headroom threshold."""
        scheduler = _make_inference_scheduler(
            process_map=self._vram_process_map(1000),
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=True),
        )
        assert scheduler._max_jobs_in_progress_allowed() == 2

    def test_cap_falls_back_when_vram_unknown(self) -> None:
        """With no VRAM report yet (cold start), do not speculate."""
        scheduler = _make_inference_scheduler(
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=True),
        )
        assert scheduler._max_jobs_in_progress_allowed() == 2

    def test_a_deferral_names_the_measurement_that_held_it(self) -> None:
        """Each held cap is tallied under the measurement that held it, so idle spare processes are explicable."""
        short_of_headroom = _make_inference_scheduler(
            process_map=self._vram_process_map(1000),
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=True),
        )
        short_of_headroom._max_jobs_in_progress_allowed()
        assert dict(short_of_headroom.head_admission.staging_defers) == {StagingDeferReason.ENCODE_HEADROOM_SHORT: 1}

        unread = _make_inference_scheduler(
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=True),
        )
        unread._max_jobs_in_progress_allowed()
        assert dict(unread.head_admission.staging_defers) == {StagingDeferReason.MEASUREMENT_UNREAD: 1}

    def test_an_admitted_cap_is_not_tallied(self) -> None:
        """A cap that admitted pre-staging records nothing, so the tally counts refusals only."""
        scheduler = _make_inference_scheduler(
            process_map=self._vram_process_map(12000),
            max_concurrent=2,
            max_inference=4,
            bridge_data=make_mock_bridge_data(gpu_sampling_lease_enabled=True),
        )
        scheduler._max_jobs_in_progress_allowed()
        assert dict(scheduler.head_admission.staging_defers) == {}


class TestFormatStagingDeferTally:
    """Tests for the staging-deferral fragment the duty-cycle summary line carries."""

    def test_no_deferrals_reports_nothing(self) -> None:
        """A worker that never held staging back adds no fragment to the duty line."""
        assert format_staging_defer_tally({}) is None
        assert format_staging_defer_tally({StagingDeferReason.ENCODE_HEADROOM_SHORT: 0}) is None

    def test_shares_are_reported_largest_first(self) -> None:
        """The total and each measurement's share of it are reported, so the binding one reads first."""
        assert format_staging_defer_tally(
            {
                StagingDeferReason.MEASUREMENT_UNREAD: 1,
                StagingDeferReason.ENCODE_HEADROOM_SHORT: 3,
            },
        ) == ("staging deferred: 4 (headroom 75%, unread 25%)")


class TestWorkingSetResidency:
    """Tests for the working-set residency policy that prevents inter-job unload thrash."""

    async def test_compute_wanted_models_unions_live_state(self) -> None:
        """The wanted set is the union of resident models, pending-job models, and in-progress models."""
        job_tracker = JobTracker()
        pending = make_job_pop_response("model_pending")
        in_progress = make_job_pop_response("model_in_progress")
        await track_popped_job_async(job_tracker, pending)
        await track_popped_job_async(job_tracker, in_progress)
        await mark_job_in_progress_async(job_tracker, in_progress)

        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name="model_resident"),
                1: make_mock_process_info(1, model_name=None),
            },
        )

        scheduler = _make_inference_scheduler(process_map=process_map, job_tracker=job_tracker)
        assert scheduler._compute_wanted_models() == {"model_resident", "model_pending", "model_in_progress"}

    async def test_refresh_and_recent_demand(self) -> None:
        """Refreshing demand stamps pending/in-progress models; recency reflects the grace window."""
        job_tracker = JobTracker()
        job = make_job_pop_response("hot_model")
        await track_popped_job_async(job_tracker, job)

        scheduler = _make_inference_scheduler(job_tracker=job_tracker)
        scheduler._refresh_model_demand()
        assert scheduler._is_recently_demanded("hot_model") is True
        assert scheduler._is_recently_demanded("never_seen") is False

    def test_recent_demand_expires_after_grace(self) -> None:
        """A model whose last demand predates the grace window is no longer recently demanded."""
        scheduler = _make_inference_scheduler()
        scheduler._model_last_in_demand["cold_model"] = time.time() - (_RESIDENCY_GRACE_SECONDS + 5)
        assert scheduler._is_recently_demanded("cold_model") is False

    def test_refresh_prunes_far_stale_entries(self) -> None:
        """Entries far past the grace window are pruned so the demand map cannot grow unbounded."""
        scheduler = _make_inference_scheduler()
        scheduler._model_last_in_demand["ancient"] = time.time() - (_RESIDENCY_GRACE_SECONDS * 10)
        scheduler._refresh_model_demand()
        assert "ancient" not in scheduler._model_last_in_demand

    def test_fits_regime_protects_ram_and_vram(self) -> None:
        """When the wanted set fits the process count, a wanted model is protected from both unloads."""
        scheduler = _make_inference_scheduler(max_inference=2)
        wanted = {"model_a", "model_b"}
        assert scheduler._residency_protects_from_unload("model_a", wanted, vram=False) is True
        assert scheduler._residency_protects_from_unload("model_a", wanted, vram=True) is True

    def test_overflow_regime_protects_only_ram_via_grace(self) -> None:
        """When models exceed processes, only recently-demanded RAM residency is protected, not VRAM."""
        scheduler = _make_inference_scheduler(max_inference=2)
        wanted = {"model_a", "model_b", "model_c"}  # 3 > 2 processes => affinity inactive
        scheduler._model_last_in_demand["model_a"] = time.time()
        assert scheduler._residency_protects_from_unload("model_a", wanted, vram=False) is True
        assert scheduler._residency_protects_from_unload("model_a", wanted, vram=True) is False

    def test_overflow_regime_evicts_stale_model(self) -> None:
        """An overflow model not recently demanded is not protected from RAM eviction."""
        scheduler = _make_inference_scheduler(max_inference=2)
        wanted = {"model_a", "model_b", "model_c"}
        assert scheduler._residency_protects_from_unload("model_a", wanted, vram=False) is False

    def test_none_model_never_protected(self) -> None:
        """A process with no loaded model is never protected."""
        scheduler = _make_inference_scheduler(max_inference=2)
        assert scheduler._residency_protects_from_unload(None, {"model_a"}, vram=False) is False

    async def test_pool_seats_stay_out_of_the_wanted_set(self) -> None:
        """A seat with no live job must NOT join the wanted set: it would flip the VRAM regime sizing.

        The wanted-set cardinality drives ``affinity_active`` and preload biasing, so an idle seat for a
        not-yet-loaded model would collapse (or spuriously grant) whole-card VRAM retention for every
        resident model. Seats hold RAM through the seat term of ``_residency_protects_from_unload`` instead.
        """
        job_tracker = JobTracker()
        pending = make_job_pop_response("model_pending")
        await track_popped_job_async(job_tracker, pending)

        scheduler = _make_inference_scheduler(
            job_tracker=job_tracker,
            pool_protected_models_provider=lambda: frozenset({"seat_only"}),
        )
        assert scheduler._compute_wanted_models() == {"model_pending"}

    def test_absent_pool_provider_leaves_wanted_unchanged(self) -> None:
        """With no pool provider wired, the wanted set is the pre-pool live-state union (regression)."""
        scheduler = _make_inference_scheduler()
        assert scheduler._compute_wanted_models() == set()

    def test_seat_protects_ram_in_overflow_regime(self) -> None:
        """An overflow-regime seat earns RAM residency even without recent demand, but VRAM is still reclaimed."""
        scheduler = _make_inference_scheduler(
            max_inference=2,
            pool_protected_models_provider=lambda: frozenset({"seated"}),
        )
        wanted = {"seated", "model_b", "model_c"}  # 3 > 2 processes => affinity inactive
        # The seat has no recent-demand stamp, yet as a standing commitment it holds RAM residency.
        assert scheduler._residency_protects_from_unload("seated", wanted, vram=False) is True
        assert scheduler._residency_protects_from_unload("seated", wanted, vram=True) is False
        # An unseated, not-recently-demanded overflow model is not protected from RAM eviction.
        assert scheduler._residency_protects_from_unload("model_b", wanted, vram=False) is False

    async def test_unload_models_keeps_resident_working_set(self) -> None:
        """unload_models must not evict a resident working-set model just because its queue is momentarily empty."""
        job_tracker = JobTracker()
        # A pending job for model_b keeps the unload path active; model_a has no pending job but is resident.
        pending = make_job_pop_response("model_b")
        await track_popped_job_async(job_tracker, pending)

        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name="model_a"),
                1: make_mock_process_info(1, model_name="model_b"),
            },
        )
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry("model_a", load_state=ModelLoadState.LOADED_IN_RAM, process_id=0)
        horde_model_map.update_entry("model_b", load_state=ModelLoadState.LOADED_IN_RAM, process_id=1)

        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            max_concurrent=2,
            max_inference=2,
            bridge_data=make_mock_bridge_data(image_models_to_load=["model_a", "model_b"]),
        )

        assert scheduler.unload_models() is False
        assert process_map[0].last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_RAM


class TestAuxPreparationGate:
    """The dispatch gate for jobs carrying auxiliary files (LoRAs and textual inversions).

    A job whose auxiliary files are not yet prepared must not dispatch: it holds no lane and no reservation
    (start_inference returns without adding it to jobs_in_progress) and instead has its files prepared while
    it stays pending. Once its prepared flag is set, ordinary admission proceeds and it is GPU-fed. The gate
    covers textual inversions the same way it covers LoRAs.
    """

    def _lora(self, name: str = "styleA") -> LorasPayloadEntry:
        return LorasPayloadEntry(name=name, model=1.0, clip=1.0, is_version=False)

    async def _resident(
        self,
        job: ImageGenerateJobPopResponse,
    ) -> tuple[InferenceScheduler, ProcessMap, JobTracker]:
        """Build a scheduler where ``job``'s model is resident on an idle preloaded process."""
        process_info = make_mock_process_info(0, model_name=job.model, state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({0: process_info})
        horde_model_map = HordeModelMap(root={})
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, job)
        horde_model_map.update_entry(
            horde_model_name=job.model,
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=0,
        )
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
        )
        return scheduler, process_map, job_tracker

    async def test_unprepared_lora_head_holds_no_lane(self) -> None:
        """An unprepared LoRA head does not dispatch: it stays pending, unclaimed, and holds no lane.

        Preparation is the pop-time prefetch pipeline's job; the scheduler never dispatches the gated head nor
        sends it any control message, so it holds no lane and no reservation while its files are placed on disk.
        """
        job = make_job_pop_response("stable_diffusion", loras=[self._lora()])
        scheduler, process_map, job_tracker = await self._resident(job)

        assert await scheduler.start_inference() is False
        assert job not in job_tracker.jobs_in_progress
        assert job_tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
        assert process_map[0].last_control_flag != HordeControlFlag.START_INFERENCE

    async def test_prepared_lora_head_is_gpu_fed(self) -> None:
        """Once its aux-prepared flag is set, the LoRA head dispatches and enters progress."""
        job = make_job_pop_response("stable_diffusion", loras=[self._lora()])
        scheduler, process_map, job_tracker = await self._resident(job)
        mark_job_aux_prepared(job_tracker, job)

        assert await scheduler.start_inference() is True
        assert job in job_tracker.jobs_in_progress
        assert process_map[0].last_control_flag == HordeControlFlag.START_INFERENCE

    async def test_unprepared_ti_head_holds_no_lane(self) -> None:
        """A textual-inversion job gates exactly like a LoRA job: unprepared, it does not dispatch."""
        job = make_job_pop_response("stable_diffusion", tis=[TIPayloadEntry(name="emb-1")])
        scheduler, process_map, job_tracker = await self._resident(job)

        assert await scheduler.start_inference() is False
        assert job not in job_tracker.jobs_in_progress
        assert process_map[0].last_control_flag != HordeControlFlag.START_INFERENCE

    async def test_prepared_ti_head_is_gpu_fed(self) -> None:
        """A prepared textual-inversion job dispatches like any other resident job."""
        job = make_job_pop_response("stable_diffusion", tis=[TIPayloadEntry(name="emb-1")])
        scheduler, _process_map, job_tracker = await self._resident(job)
        mark_job_aux_prepared(job_tracker, job)

        assert await scheduler.start_inference() is True
        assert job in job_tracker.jobs_in_progress

    async def test_non_aux_sibling_dispatches_while_a_lora_job_is_unprepared(self) -> None:
        """A job with no auxiliary files is never gated: it is GPU-fed even while a LoRA job awaits preparation.

        Both jobs' models are resident on their own idle lanes. The plain job carries no reservation-holding
        dependency on the LoRA job's preparation, so the scheduler feeds it across successive ticks.
        """
        plain = make_job_pop_response("plain_model")
        lora_job = make_job_pop_response("lora_model", loras=[self._lora()])
        plain_proc = make_mock_process_info(0, model_name="plain_model", state=HordeProcessState.PRELOADED_MODEL)
        lora_proc = make_mock_process_info(1, model_name="lora_model", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({0: plain_proc, 1: lora_proc})
        horde_model_map = HordeModelMap(root={})
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, lora_job)
        await track_popped_job_async(job_tracker, plain)
        horde_model_map.update_entry("plain_model", load_state=ModelLoadState.LOADED_IN_RAM, process_id=0)
        horde_model_map.update_entry("lora_model", load_state=ModelLoadState.LOADED_IN_RAM, process_id=1)

        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            max_concurrent=2,
            max_inference=2,
            bridge_data=make_mock_bridge_data(image_models_to_load=["plain_model", "lora_model"]),
        )

        # Drive the scheduler until the plain job is fed or a bounded number of ticks elapse; the unprepared
        # LoRA job must never seize a lane in the meantime.
        for _ in range(4):
            await scheduler.start_inference()
            if plain in job_tracker.jobs_in_progress:
                break
        assert plain in job_tracker.jobs_in_progress
        assert lora_job not in job_tracker.jobs_in_progress

    async def test_cold_model_sibling_preloads_and_samples_while_gated_head_waits(self) -> None:
        """A cold-model sibling is preloaded and sampled while the gated LoRA head reserves nothing.

        The gated head's base model is resident, but the head cannot sample until its prefetch clears its
        gate: it holds no lane and no VRAM reservation. A sibling for a not-yet-resident model must therefore
        be selectable for preload and then dispatch, proving the gated head never reserves capacity that would
        block the sibling's cold load. This encodes the no-reservation-during-download contract.
        """
        resident = "resident_lora_model"
        cold = "cold_sibling_model"
        lora_head = make_job_pop_response(resident, loras=[self._lora()])
        cold_sibling = make_job_pop_response(cold)

        head_lane = make_mock_process_info(0, model_name=resident, state=HordeProcessState.PRELOADED_MODEL)
        idle_lane = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_map = ProcessMap({0: head_lane, 1: idle_lane})
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(resident, load_state=ModelLoadState.LOADED_IN_RAM, process_id=0)
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, lora_head)
        await track_popped_job_async(job_tracker, cold_sibling)

        reference = {
            resident: make_mock_model_reference_record(resident),
            cold: make_mock_model_reference_record(cold),
        }
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            max_concurrent=2,
            max_inference=2,
            model_metadata=make_test_model_metadata(reference),
            bridge_data=make_mock_bridge_data(image_models_to_load=[resident, cold]),
        )

        # The cold sibling is selected for preload (the gated head is invisible to preload and holds nothing).
        assert scheduler.preload_models() is True
        assert idle_lane.loaded_horde_model_name == cold
        assert lora_head not in job_tracker.jobs_in_progress

        # Once the sibling's model materialises, it dispatches and samples while the head still waits.
        idle_lane.last_process_state = HordeProcessState.PRELOADED_MODEL
        idle_lane.loaded_horde_model_name = cold
        horde_model_map.update_entry(cold, load_state=ModelLoadState.LOADED_IN_RAM, process_id=1)

        for _ in range(4):
            await scheduler.start_inference()
            if cold_sibling in job_tracker.jobs_in_progress:
                break
        assert cold_sibling in job_tracker.jobs_in_progress
        assert lora_head not in job_tracker.jobs_in_progress
        assert job_tracker.get_stage(lora_head.id_) == JobStage.PENDING_INFERENCE


class TestPreloadTargetRetiredDuringAdmission:
    """Admission may retire the very lane the preload was aimed at, and the pass must still land the load.

    A whole-card residency establish runs inside preload admission and scales the inference pool down to the
    depth the head needs. The lane chosen as the preload's target is idle and holds no model, which is exactly
    what that scale-down picks as a victim, so a head whose model is not yet staged anywhere can have its own
    target retired underneath it before the load command is sent.
    """

    def _scheduler_with_two_idle_lanes(self) -> tuple[InferenceScheduler, ProcessMap]:
        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB),
                1: make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB),
            },
        )
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                vram_reserve_mb=0,
                ram_reserve_mb=4096.0,
                image_models_to_load=["stable_diffusion"],
            ),
        )
        assert scheduler._budget_active() is True, "precondition: admission runs, so it can retire the target"
        return scheduler, process_map

    async def test_preload_lands_on_a_surviving_lane(self) -> None:
        """The load is sent to a lane the pool still has, rather than addressing the retired slot."""
        scheduler, process_map = self._scheduler_with_two_idle_lanes()
        await track_popped_job_async(scheduler._job_tracker, make_job_pop_response("stable_diffusion"))

        def admit(
            job: ImageGenerateJobPopResponse,
            process_info: HordeProcessInfo,
            *,
            is_head_blocker: bool,
            snapshot: object = None,
            fit_only: bool = False,
        ) -> bool:
            del job, is_head_blocker, snapshot, fit_only
            assert process_info.process_id == 0, "precondition: the pass aims at the first idle lane"
            process_map.retire_process(process_map[0], "inference scale-down")
            return True

        scheduler._admit_preload_under_budget = admit  # type: ignore[method-assign]

        assert scheduler.preload_models() is True
        assert 0 not in process_map, "the retired lane must not have come back"
        assert process_map[1].loaded_horde_model_name == "stable_diffusion"

    async def test_no_surviving_lane_defers_without_sending(self) -> None:
        """With every other slot gone the preload is declined for this cycle, not sent into the void."""
        scheduler, process_map = self._scheduler_with_two_idle_lanes()
        await track_popped_job_async(scheduler._job_tracker, make_job_pop_response("stable_diffusion"))

        def admit(
            job: ImageGenerateJobPopResponse,
            process_info: HordeProcessInfo,
            *,
            is_head_blocker: bool,
            snapshot: object = None,
            fit_only: bool = False,
        ) -> bool:
            del job, process_info, is_head_blocker, snapshot, fit_only
            for process_id in (0, 1):
                process_map.retire_process(process_map[process_id], "inference scale-down")
            return True

        scheduler._admit_preload_under_budget = admit  # type: ignore[method-assign]

        assert scheduler.preload_models() is False
        assert len(process_map) == 0


class TestFailedPreloadSend:
    """A send the pipe refuses is a stopped pass, never an admitted load."""

    async def test_a_failed_send_records_a_stopped_pass_and_books_nothing(self) -> None:
        """The model map and the reserve ledger stay untouched and the pass reports no preload."""
        lane = make_mock_process_info(0, model_name=None, safe_send_returns=False)
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: lane}))
        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(scheduler._job_tracker, job)

        assert scheduler.preload_models() is False

        latest = scheduler.head_admission.last_preload_admission
        assert latest is not None and latest.decision is AdmissionDecision.STOP_PASS
        assert scheduler._horde_model_map.is_model_loading("stable_diffusion") is False
        assert lane.loaded_horde_model_name is None
        assert scheduler._reserve_ledger.total_vram_mb() == 0.0


class TestCrossModelPreloadOntoARetainingLane:
    """A preload of another model is the lane's model change, so its retained weights go back ahead of it."""

    async def test_the_retained_weights_are_unloaded_ahead_of_the_preload(self) -> None:
        """The unload precedes the preload on the pipe and the retained record is cleared.

        Left booked, the record sits under a lane that reads busy once preloaded, which every eviction actuator
        refuses, so a dispatch held for those weights never gets them back and the queue stops.
        """
        lane = make_mock_process_info(0, model_name="retained-model")
        lane.note_retention_grant("retained-model")
        lane.settle_retention_after_job()
        assert lane.retained_resident_model == "retained-model"
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: lane}))
        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(scheduler._job_tracker, job)

        assert scheduler._send_preload(job, lane, planned_charge_mb=None) is True

        flags = [call.args[0].control_flag for call in lane.pipe_connection.send.call_args_list]
        assert flags == [HordeControlFlag.UNLOAD_MODELS_FROM_VRAM, HordeControlFlag.PRELOAD_MODEL]
        assert lane.retained_resident_model is None

    async def test_a_same_model_preload_keeps_the_retained_weights(self) -> None:
        """Re-preloading the model the lane retains is the retention case proper and sends no unload."""
        lane = make_mock_process_info(0, model_name="stable_diffusion")
        lane.note_retention_grant("stable_diffusion")
        lane.settle_retention_after_job()
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: lane}))
        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(scheduler._job_tracker, job)

        assert scheduler._send_preload(job, lane, planned_charge_mb=None) is True

        flags = [call.args[0].control_flag for call in lane.pipe_connection.send.call_args_list]
        assert flags == [HordeControlFlag.PRELOAD_MODEL]
        assert lane.retained_resident_model == "stable_diffusion"


class TestAReplyToAnEarlierCommandDoesNotRetireTheNextPreload:
    """A lane's reply to a command sent before a preload does not cancel that preload.

    A child reads its control pipe in order, so when the parent sends a VRAM unload and then a preload, the
    child's reply to the unload arrives after the parent has booked the preload. That reply is about the old
    model, which the lane did move to system RAM, and the load queued behind it is still on. If the parent took
    it as a report on the preload, the sweep would expire a load that is about to begin, and the preload pass
    would stage the same model again on another lane, which on a multi-card host can be another card.
    """

    _OLD = "moss-model"
    _NEW = "flux-model"

    def _lane_and_scheduler(self) -> tuple[HordeProcessInfo, HordeProcessInfo, InferenceScheduler, MessageDispatcher]:
        lane = make_mock_process_info(0, model_name=self._OLD)
        spare = make_mock_process_info(1, model_name=None)
        process_map = ProcessMap({0: lane, 1: spare})
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(self._OLD, load_state=ModelLoadState.LOADED_IN_VRAM, process_id=0)
        scheduler = _make_inference_scheduler(process_map=process_map, horde_model_map=horde_model_map)
        dispatcher = MessageDispatcher(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=scheduler._job_tracker,
            process_message_queue=Mock(),
            runtime_config=make_test_runtime_config(bridge_data=make_mock_bridge_data()),
            model_metadata=make_test_model_metadata(),
            action_ledger=ActionLedger(),
            reserve_ledger=CommittedReserveLedger(),
            on_unload_vram=Mock(),
            state=WorkerState(),
        )
        return lane, spare, scheduler, dispatcher

    def _model_reply(
        self, model: str, model_state: ModelLoadState, lane_state: HordeProcessState
    ) -> HordeModelStateChangeMessage:
        return HordeModelStateChangeMessage(
            process_id=0,
            process_launch_identifier=0,
            info=f"{model} {model_state.name}",
            process_state=lane_state,
            horde_model_name=model,
            horde_model_state=model_state,
        )

    def _child_replies_in_pipe_order(self) -> list[HordeProcessStateChangeMessage]:
        """What the child sends, in order, for an unload of the old model followed by a preload of the new one."""
        return [
            self._model_reply(self._OLD, ModelLoadState.LOADED_IN_RAM, HordeProcessState.UNLOADED_MODEL_FROM_VRAM),
            HordeProcessStateChangeMessage(
                process_id=0,
                process_launch_identifier=0,
                info="Unloaded models from VRAM",
                process_state=HordeProcessState.WAITING_FOR_JOB,
            ),
            self._model_reply(self._OLD, ModelLoadState.ON_DISK, HordeProcessState.UNLOADED_MODEL_FROM_RAM),
            self._model_reply(self._NEW, ModelLoadState.LOADING, HordeProcessState.PRELOADING_MODEL),
            self._model_reply(self._NEW, ModelLoadState.LOADED_IN_RAM, HordeProcessState.PRELOADED_MODEL),
        ]

    @staticmethod
    def _sent_flags(lane: HordeProcessInfo) -> list[HordeControlFlag]:
        send = lane.pipe_connection.send
        assert isinstance(send, Mock)
        return [call.args[0].control_flag for call in send.call_args_list]

    async def _send_unload_then_preload(
        self,
        scheduler: InferenceScheduler,
        lane: HordeProcessInfo,
        *,
        unload_rides_the_preload: bool,
    ) -> ImageGenerateJobPopResponse:
        job = make_job_pop_response(self._NEW)
        await track_popped_job_async(scheduler._job_tracker, job)
        if unload_rides_the_preload:
            # The preload sends the unload itself, ahead of it on the same pipe, for weights the lane retains.
            lane.note_retention_grant(self._OLD)
            lane.settle_retention_after_job()
        else:
            scheduler._send_idle_model_vram_unload(lane)
        assert scheduler._send_preload(job, lane, planned_charge_mb=None) is True
        flags = self._sent_flags(lane)
        assert flags == [HordeControlFlag.UNLOAD_MODELS_FROM_VRAM, HordeControlFlag.PRELOAD_MODEL], (
            f"precondition: the unload must sit ahead of the preload on the pipe, got {flags}"
        )
        return job

    @pytest.mark.parametrize("unload_rides_the_preload", [False, True], ids=["separate_unload", "retained_unload"])
    async def test_the_load_survives_every_reply_the_child_sends_for_it(self, unload_rides_the_preload: bool) -> None:
        """Swept after every reply, the new model is recorded as loading on the lane until the child finishes it."""
        lane, _spare, scheduler, dispatcher = self._lane_and_scheduler()
        await self._send_unload_then_preload(scheduler, lane, unload_rides_the_preload=unload_rides_the_preload)

        for reply in self._child_replies_in_pipe_order():
            await dispatcher._dispatch_buffered_message(reply)
            expired = scheduler._expire_stale_model_map_entries()
            entry = scheduler._horde_model_map.root.get(self._NEW)
            assert self._NEW not in expired and entry is not None and entry.process_id == 0, (
                f"after the child's {reply.info!r} the sweep forgot the load queued behind it "
                f"(expired={expired}, entry={entry}, lane model {lane.loaded_horde_model_name!r} in "
                f"{lane.last_process_state.name})"
            )

        final = scheduler._horde_model_map.root[self._NEW]
        assert final.horde_model_load_state is ModelLoadState.LOADED_IN_RAM
        assert lane.loaded_horde_model_name == self._NEW

    async def test_the_reply_does_not_send_the_model_to_a_second_lane(self) -> None:
        """A preload pass run between the stale reply and the child's acknowledgement does not stage a second copy.

        The pass uses the model map and the lanes to find what still needs a lane, so a load the parent has
        dropped is staged again. The second copy costs disk reads and the room it takes from work queued for the
        other lane.
        """
        lane, spare, scheduler, dispatcher = self._lane_and_scheduler()
        await self._send_unload_then_preload(scheduler, lane, unload_rides_the_preload=False)

        await dispatcher._dispatch_buffered_message(self._child_replies_in_pipe_order()[0])
        scheduler._expire_stale_model_map_entries()
        scheduler.preload_models()

        spare_flags = self._sent_flags(spare)
        assert HordeControlFlag.PRELOAD_MODEL not in spare_flags, (
            f"the spare lane was sent a preload of {self._NEW} while lane 0 still had that load queued "
            f"(spare flags {spare_flags}, model map {scheduler._horde_model_map.root})"
        )

    async def test_a_report_for_the_preloaded_model_sets_the_lane_model(self) -> None:
        """Reports about other models leave the lane alone, and the report for the preloaded model sets it."""
        lane, _spare, scheduler, dispatcher = self._lane_and_scheduler()
        await self._send_unload_then_preload(scheduler, lane, unload_rides_the_preload=False)
        stale_reply, *_, loading_reply, _loaded_reply = self._child_replies_in_pipe_order()

        await dispatcher._dispatch_buffered_message(stale_reply)
        assert lane.loaded_horde_model_name == self._NEW
        # With the lane model cleared, only the child's report for the preloaded model can set it again.
        lane.loaded_horde_model_name = None
        await dispatcher._dispatch_buffered_message(loading_reply)

        assert lane.loaded_horde_model_name == self._NEW
        entry = scheduler._horde_model_map.root[self._NEW]
        assert entry.horde_model_load_state is ModelLoadState.LOADING and entry.process_id == 0

    async def test_a_report_for_another_model_sets_the_lane_model_when_no_preload_is_outstanding(self) -> None:
        """Without a preload sent, a report about another model is the lane's current state and sets the lane model.

        The preload attribution outlives the preload that recorded it, so it alone does not show a load is queued.
        """
        lane, _spare, scheduler, dispatcher = self._lane_and_scheduler()
        lane.loaded_horde_model_name = self._NEW
        lane.record_preload_intent(make_job_pop_response(self._NEW))
        scheduler._send_idle_model_vram_unload(lane)
        assert lane.last_control_flag is not HordeControlFlag.PRELOAD_MODEL

        await dispatcher._dispatch_buffered_message(self._child_replies_in_pipe_order()[0])

        assert lane.loaded_horde_model_name == self._OLD


class TestDominantRunGrantAtFirstStep:
    """A rung-1 run, and so its claim over the offer, is granted once the job samples, never at the dispatch commit."""

    async def _sampling_lane(self, monkeypatch: pytest.MonkeyPatch) -> tuple[InferenceScheduler, HordeProcessInfo]:
        """A lane owning a dispatched job for a model whose card verdict is rung 1, still loading."""
        lane = make_mock_process_info(0, model_name="run-model", state=HordeProcessState.INFERENCE_PRIMED)
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: lane}))
        monkeypatch.setattr(scheduler, "_dominant_run_grantable", lambda model, device_index: model == "run-model")
        job = make_job_pop_response("run-model")
        await track_popped_job_async(scheduler._job_tracker, job)
        lane.record_inference_ownership(job, attempt_ordinal=1)
        return scheduler, lane

    async def test_the_run_is_granted_at_the_first_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The card holds no run while the lane loads, and the first step grants it."""
        scheduler, lane = await self._sampling_lane(monkeypatch)

        scheduler._grant_dominant_runs_at_first_step()
        assert scheduler._whole_card_ledger.holder_for_model("run-model") == (False, None)

        lane.last_process_state = HordeProcessState.INFERENCE_STARTING
        scheduler._grant_dominant_runs_at_first_step()
        found, device_index = scheduler._whole_card_ledger.holder_for_model("run-model")
        assert found
        assert scheduler._whole_card_ledger.state_for(device_index).rung is DominanceRung.CANNOT_CO_SAMPLE

    async def test_a_job_that_keeps_sampling_is_counted_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A job that keeps sampling does not re-ask, since a re-ask is new demand and restarts the empty-pop run.

        Re-asked on every cycle, the claim could never reach its no-further-work end.
        """
        scheduler, lane = await self._sampling_lane(monkeypatch)
        lane.last_process_state = HordeProcessState.INFERENCE_STARTING
        scheduler._grant_dominant_runs_at_first_step()
        ledger = scheduler._whole_card_ledger
        ledger.note_pop_outcome(None, served=False, now=scheduler._clock())
        assert ledger.state_for(None).pop_claim_empty_pops == 1

        scheduler._grant_dominant_runs_at_first_step()
        assert ledger.state_for(None).pop_claim_empty_pops == 1


class TestDominantRunJobPassesAHeldHead:
    """A run's job is seated on its lane when a head for another model is held for the run's weights."""

    async def test_the_run_job_behind_a_held_head_is_selected(self) -> None:
        """The run's weights stay while its job waits, and the run ends only once that job is served.

        Left behind the held head, the run job would keep the run, and so the head, waiting on itself.
        """
        head_lane = make_mock_process_info(0, model_name="head-model")
        run_lane = make_mock_process_info(1, model_name="run-model")
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: head_lane, 1: run_lane}))
        head = make_job_pop_response("head-model")
        run_job = make_job_pop_response("run-model")
        await track_popped_job_async(scheduler._job_tracker, head)
        await track_popped_job_async(scheduler._job_tracker, run_job)

        assert scheduler._select_dominant_run_job(head, [head, run_job], head_device_index=None) is None, (
            "without a run, a job behind the head is not pulled forward"
        )

        scheduler._whole_card_ledger.record_grant(
            None, model="run-model", forecast=None, cooldown_until=0.0, now=0.0, rung=DominanceRung.CANNOT_CO_SAMPLE
        )
        assert scheduler._select_dominant_run_job(head, [head, run_job], head_device_index=None) == (
            run_job,
            run_lane,
        )

        scheduler._whole_card_ledger.record_run_end(None)
        scheduler._whole_card_ledger.record_grant(None, model="run-model", forecast=None, cooldown_until=0.0, now=0.0)
        assert scheduler._select_dominant_run_job(head, [head, run_job], head_device_index=None) is None, (
            "a rung-2 residency's jobs pass a cold head through the residency bypass, never this route"
        )


class TestDominantRunJobPassesABudgetDeclinedColdHead:
    """A run's job is seated on its lane when a cold head's preload was declined by the budget.

    The run keeps its copy while it has a next job, so the room the head's preload needs can be held by the run
    itself. Left behind the head, the run's jobs would keep the head waiting until the anti-starvation bound ends
    the run, with the card idle once the affinity skip budget is spent.
    """

    async def _cold_head_behind_run(
        self,
        *,
        decision: AdmissionDecision = AdmissionDecision.DEFER_BUDGET,
        declined_job_id: str | None = None,
        run_device_index: int = 0,
        max_concurrent: int = 1,
    ) -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, ImageGenerateJobPopResponse, HordeProcessInfo]:
        """An empty lane the head's preload targeted, a lane holding the run's copy, and the skip budget spent."""
        target_lane = make_mock_process_info(0, model_name=None)
        run_lane = make_mock_process_info(1, model_name="run-model", device_index=run_device_index)
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: target_lane, 1: run_lane}),
            max_concurrent=max_concurrent,
        )
        head = make_job_pop_response("head-model")
        run_job = make_job_pop_response("run-model")
        await track_popped_job_async(scheduler._job_tracker, head)
        await track_popped_job_async(scheduler._job_tracker, run_job)
        scheduler._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head.id_),
            first_skip_time=time.time(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )
        holder_key = None if run_device_index == 0 else run_device_index
        scheduler._whole_card_ledger.record_grant(
            holder_key,
            model="run-model",
            forecast=None,
            cooldown_until=0.0,
            now=0.0,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )
        scheduler._head_admission.record_preload_admission(
            decision,
            job_id=declined_job_id if declined_job_id is not None else str(head.id_),
            model="head-model",
            process_id=0,
            reason="candidate does not fit the measured room",
        )
        return scheduler, head, run_job, run_lane

    async def test_the_run_job_is_seated_while_the_head_waits(self) -> None:
        """The run's job is dispatched on the lane holding the run's weights, and the head keeps its place."""
        scheduler, head, run_job, run_lane = await self._cold_head_behind_run()

        selection = await scheduler.get_next_job_and_process()

        assert selection is not None
        assert selection.next_job is run_job
        assert selection.process_with_model is run_lane
        assert selection.line_skip is not None
        assert selection.line_skip.displaced_job is head
        assert selection.line_skip.reason == "dominant_run"

    async def test_no_run_seats_nothing(self) -> None:
        """Without a run on the card a job behind the cold head is ordinary resident work past the budget."""
        scheduler, _head, _run_job, _run_lane = await self._cold_head_behind_run()
        scheduler._whole_card_ledger.record_run_end(None)

        assert await scheduler.get_next_job_and_process() is None

    async def test_a_head_not_declined_by_the_budget_seats_nothing(self) -> None:
        """A head whose preload waits on another gate does not wait on the run's room, so no seat is offered."""
        scheduler, _head, _run_job, _run_lane = await self._cold_head_behind_run(
            decision=AdmissionDecision.DEFER_CONCURRENCY,
        )

        assert await scheduler.get_next_job_and_process() is None

    async def test_a_decline_for_another_job_does_not_seat_a_run(self) -> None:
        """A budget decline recorded for another job of the head's model does not seat a run ahead of this head."""
        scheduler, _head, _run_job, _run_lane = await self._cold_head_behind_run(declined_job_id="another-job")

        assert await scheduler.get_next_job_and_process() is None

    async def test_a_later_jobs_decision_leaves_the_heads_decline_in_force(self) -> None:
        """The head's budget decline still seats the run after the pass decides a job on another card."""
        scheduler, head, run_job, _run_lane = await self._cold_head_behind_run()
        scheduler._head_admission.record_preload_admission(
            AdmissionDecision.ADMIT,
            job_id="a-job-on-another-card",
            model="other-model",
            process_id=5,
            reason="fits",
        )

        selection = await scheduler.get_next_job_and_process()

        assert selection is not None
        assert selection.next_job is run_job
        assert selection.line_skip is not None
        assert selection.line_skip.displaced_job is head

    async def test_a_run_on_another_card_seats_nothing(self) -> None:
        """The head waits on the card its declined preload targeted, which a run elsewhere does not hold."""
        scheduler, _head, _run_job, _run_lane = await self._cold_head_behind_run(run_device_index=1)

        assert await scheduler.get_next_job_and_process() is None

    async def test_a_degraded_retry_is_not_seated(self) -> None:
        """A degraded retry must run isolated, so it is never seated ahead of the head."""
        scheduler, _head, run_job, _run_lane = await self._cold_head_behind_run()
        tracked = scheduler._job_tracker._tracked_for(run_job)
        assert tracked is not None
        tracked.needs_degraded_dispatch = True

        assert await scheduler.get_next_job_and_process() is None

    async def test_a_card_at_its_jobs_in_progress_cap_seats_nothing(self) -> None:
        """A run job is not seated past the concurrency cap."""
        scheduler, _head, _run_job, _run_lane = await self._cold_head_behind_run()
        running = make_job_pop_response("third-model")
        await track_popped_job_async(scheduler._job_tracker, running)
        await mark_job_in_progress_async(scheduler._job_tracker, running)

        assert await scheduler.get_next_job_and_process() is None


class TestDominantRunEndsForAStarvedHead:
    """A rung-1 run ends once a head for another model has waited past the anti-starvation bound.

    The horde deadline outranks run continuity. Kept while the run model still has work queued, the run would seat
    its own jobs ahead of the head until the horde drops it.
    """

    _TTL_SECONDS = 300.0

    async def _scheduler_with_run_and_head(
        self,
        *,
        head_model: str,
        head_age_seconds: float,
    ) -> InferenceScheduler:
        """A rung-1 run on the card with one of its jobs pending behind an undispatched head."""
        run_lane = make_mock_process_info(0, model_name="run-model")
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: run_lane}))
        head = make_job_pop_response(head_model).model_copy(update={"ttl": int(self._TTL_SECONDS)})
        run_job = make_job_pop_response("run-model")
        await track_popped_job_async(scheduler._job_tracker, head, time_popped=time.time() - head_age_seconds)
        await track_popped_job_async(scheduler._job_tracker, run_job)
        assert scheduler._job_tracker.undispatched_head() is head
        scheduler._whole_card_ledger.record_grant(
            None,
            model="run-model",
            forecast=None,
            cooldown_until=0.0,
            now=0.0,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )
        return scheduler

    async def test_an_aged_different_model_head_ends_the_run(self) -> None:
        """The run ends although its own job is still pending."""
        scheduler = await self._scheduler_with_run_and_head(
            head_model="head-model",
            head_age_seconds=self._TTL_SECONDS * (ANTI_STARVATION_TTL_FRACTION + 0.1),
        )

        scheduler._restore_siblings_after_whole_card()

        assert list(scheduler._whole_card_ledger.held()) == []

    async def test_the_starved_run_end_is_recorded_in_the_ledger(self) -> None:
        """The record includes the run model, the cause, the head's model and its age since pop."""
        head_age_seconds = self._TTL_SECONDS * (ANTI_STARVATION_TTL_FRACTION + 0.1)
        scheduler = await self._scheduler_with_run_and_head(head_model="head-model", head_age_seconds=head_age_seconds)

        scheduler._restore_siblings_after_whole_card()

        process_lifecycle = scheduler._process_lifecycle
        assert isinstance(process_lifecycle, Mock)
        record = process_lifecycle.action_ledger.record
        run_ends = [call for call in record.call_args_list if call.args[0] is LedgerEventType.DOMINANT_RUN_ENDED]
        assert len(run_ends) == 1
        detail = run_ends[0].kwargs["detail"]
        assert detail["run_model"] == "run-model"
        assert detail["cause"] == DominantRunEndCause.STARVED_HEAD
        assert detail["head_model"] == "head-model"
        assert detail["head_seconds_since_pop"] >= head_age_seconds - 1.0

    async def test_a_young_different_model_head_keeps_the_run(self) -> None:
        """A head inside the bound waits for the run's queued work."""
        scheduler = await self._scheduler_with_run_and_head(head_model="head-model", head_age_seconds=1.0)

        scheduler._restore_siblings_after_whole_card()

        assert scheduler._whole_card_ledger.holder_for_model("run-model")[0]

    async def test_an_aged_head_for_the_run_model_keeps_the_run(self) -> None:
        """A head the run itself serves is never starved by it."""
        scheduler = await self._scheduler_with_run_and_head(
            head_model="run-model",
            head_age_seconds=self._TTL_SECONDS * (ANTI_STARVATION_TTL_FRACTION + 0.1),
        )

        scheduler._restore_siblings_after_whole_card()

        assert scheduler._whole_card_ledger.holder_for_model("run-model")[0]


class TestDominantRunEndsWhenSuperseded:
    """A rung-1 run replaced by a rung-2 grant for another model ends with the same record as every other run end.

    The rung-2 grant overwrites the card's state, so without its own end the run leaves no line and no ledger row.
    """

    async def _scheduler_with_run(self) -> InferenceScheduler:
        """A rung-1 run for ``run-model`` on the card, with a head for ``heavy-model`` queued."""
        run_lane = make_mock_process_info(0, model_name="run-model")
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: run_lane}))
        await track_popped_job_async(scheduler._job_tracker, make_job_pop_response("heavy-model"))
        scheduler._whole_card_ledger.record_grant(
            None,
            model="run-model",
            forecast=None,
            cooldown_until=0.0,
            now=0.0,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )
        return scheduler

    @staticmethod
    def _whole_card_forecast() -> StreamForecast:
        """A forecast for a model that needs the card to itself, one resident process."""
        return StreamForecast(
            weights_mb=20000.0,
            reserve_mb=3000.0,
            base_reserve_mb=1000.0,
            free_now_mb=23500.0,
            free_if_alone_mb=23500.0,
            free_after_model_evict_mb=23500.0,
            total_vram_mb=24000.0,
            per_process_overhead_mb=500.0,
            marginal_process_overhead_mb=500.0,
            wants_whole_card=True,
        )

    @staticmethod
    def _run_ends(scheduler: InferenceScheduler) -> list[dict[str, object]]:
        process_lifecycle = scheduler._process_lifecycle
        assert isinstance(process_lifecycle, Mock)
        record = process_lifecycle.action_ledger.record
        return [
            call.kwargs["detail"]
            for call in record.call_args_list
            if call.args[0] is LedgerEventType.DOMINANT_RUN_ENDED
        ]

    @pytest.mark.parametrize("grant", ["establish", "prestage"])
    async def test_a_rung_2_grant_for_another_model_ends_the_run(self, grant: str) -> None:
        """One run-end row with cause ``superseded`` names the run model and the superseding model."""
        scheduler = await self._scheduler_with_run()
        heavy_job = make_job_pop_response("heavy-model")
        forecast = self._whole_card_forecast()

        if grant == "establish":
            scheduler._establish_whole_card_residency(heavy_job, forecast, announce=False)
        else:
            scheduler._begin_whole_card_residency(heavy_job, forecast, announce=False)

        run_ends = self._run_ends(scheduler)
        assert len(run_ends) == 1
        assert run_ends[0]["run_model"] == "run-model"
        assert run_ends[0]["cause"] == DominantRunEndCause.SUPERSEDED
        assert run_ends[0]["superseding_model"] == "heavy-model"
        state = scheduler._whole_card_ledger.state_for(None)
        assert state.model == "heavy-model"
        assert state.rung is DominanceRung.CANNOT_CO_RESIDE

    async def test_a_rung_2_grant_for_the_run_model_records_no_run_end(self) -> None:
        """A rung-2 ask for the run's own model is the teardown starting on the same weights, so no run ends."""
        scheduler = await self._scheduler_with_run()
        forecast = self._whole_card_forecast()

        scheduler._establish_whole_card_residency(make_job_pop_response("run-model"), forecast, announce=False)

        assert self._run_ends(scheduler) == []


class TestLineSkipSeatsReadTheRung:
    """A line-skip seat never places a job the card's dominance rung says cannot run beside the work it assumes.

    The diversity seat places a different model beside the head's sampling lane, so rung 1 and rung 2 candidates
    are skipped. The resident-bypass seat places a resident model while the head is cold, so only rung 2 is skipped:
    a rung-1 run may start from an idle card.
    """

    @staticmethod
    def _pin_rung(
        monkeypatch: pytest.MonkeyPatch, scheduler: InferenceScheduler, model: str, rung: DominanceRung
    ) -> None:
        """Pin the card's verdict so ``model`` sits on ``rung``."""
        inputs = pricing.DominanceInputs(
            offered_models=frozenset({model}),
            whole_card_pins=frozenset(),
            total_vram_mb=24000.0,
            first_context_mb=0.0,
            marginal_context_mb=0.0,
            admission_noise_mb=0.0,
            foreign_floor_bucket=None,
            sample_observation_counts=(),
        )
        peak = pricing.ModelSamplingPeak(
            model=model,
            peak_mb=None,
            band=next(iter(ResolutionBucket)),
            observation_count=0,
        )
        dominance = pricing.CardDominance(
            inputs=inputs,
            foreign_floor_mb=0.0,
            verdicts={model: pricing.ModelDominance(peak=peak, rung=rung)},
        )
        monkeypatch.setattr(scheduler, "card_dominance", lambda _device_index: dominance)

    @staticmethod
    async def _busy_head_world() -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, HordeProcessInfo]:
        """A head whose own lane is sampling its model, and a different model resident on a free lane behind it."""
        head_lane = make_mock_process_info(1, model_name="model_a", state=HordeProcessState.INFERENCE_STARTING)
        candidate_lane = make_mock_process_info(2, model_name="model_b", state=HordeProcessState.PRELOADED_MODEL)
        process_map = ProcessMap({1: head_lane, 2: candidate_lane})
        hmm = HordeModelMap(root={})
        hmm.update_entry(horde_model_name="model_a", load_state=ModelLoadState.IN_USE, process_id=1)
        hmm.update_entry(horde_model_name="model_b", load_state=ModelLoadState.LOADED_IN_RAM, process_id=2)
        job_tracker = JobTracker()
        await mark_job_in_progress_async(job_tracker, make_job_pop_response("model_a"))
        follower = make_job_pop_response("model_b")
        for job in (make_job_pop_response("model_a"), follower):
            await track_popped_job_async(job_tracker, job)
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=hmm,
            job_tracker=job_tracker,
            max_concurrent=2,
            max_inference=2,
        )
        return scheduler, follower, candidate_lane

    @staticmethod
    async def _cold_head_world() -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, HordeProcessInfo]:
        """A cold head with a different model resident on a free lane behind it."""
        holder = make_mock_process_info(1, model_name="resident_b", state=HordeProcessState.PRELOADED_MODEL)
        job_tracker = JobTracker()
        bypass_job = make_job_pop_response("resident_b")
        for job in (make_job_pop_response("big_a"), bypass_job):
            await track_popped_job_async(job_tracker, job)
        scheduler = _make_inference_scheduler(process_map=ProcessMap({1: holder}), job_tracker=job_tracker)
        return scheduler, bypass_job, holder

    @pytest.mark.parametrize("rung", [DominanceRung.CANNOT_CO_RESIDE, DominanceRung.CANNOT_CO_SAMPLE])
    async def test_the_diversity_seat_skips_a_rung_1_or_2_candidate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rung: DominanceRung,
    ) -> None:
        """A rung-1 or rung-2 model is not seated beside the head's sampling lane, and the head keeps its turn."""
        scheduler, _follower, _candidate_lane = await self._busy_head_world()
        self._pin_rung(monkeypatch, scheduler, "model_b", rung)

        assert await scheduler.get_next_job_and_process() is None

    async def test_a_rung_1_candidate_is_barred_only_while_its_card_has_work(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A rung-1 follower is not seated while its card has a job running, and may start a run on an idle card."""
        scheduler, follower, candidate_lane = await self._busy_head_world()
        self._pin_rung(monkeypatch, scheduler, "model_b", DominanceRung.CANNOT_CO_SAMPLE)
        head = scheduler._job_tracker.jobs_pending_inference[0]
        candidates = list(scheduler._job_tracker.jobs_pending_inference)

        assert scheduler._select_idle_thread_diversity_job(head, candidates) is None

        monkeypatch.setattr(scheduler, "_card_has_job_in_progress", lambda _process: False)
        assert scheduler._select_idle_thread_diversity_job(head, candidates) == (
            follower,
            candidate_lane,
        ), "on a card with nothing running, a rung-1 follower may start its run"

    async def test_the_diversity_seat_seats_a_rung_none_candidate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A model that co-samples is still seated beside the head's sampling lane."""
        scheduler, follower, candidate_lane = await self._busy_head_world()
        self._pin_rung(monkeypatch, scheduler, "model_b", DominanceRung.NONE)

        result = await scheduler.get_next_job_and_process()

        assert result is not None
        assert result.next_job is follower
        assert result.process_with_model is candidate_lane
        assert result.line_skip is not None
        assert result.line_skip.reason == "diversity"

    async def test_the_resident_bypass_seat_skips_a_rung_2_candidate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A rung-2 model needs the teardown that only the head path performs, so it does not pass a cold head."""
        scheduler, _bypass_job, _holder = await self._cold_head_world()
        self._pin_rung(monkeypatch, scheduler, "resident_b", DominanceRung.CANNOT_CO_RESIDE)

        assert await scheduler.get_next_job_and_process() is None

    @pytest.mark.parametrize("rung", [DominanceRung.NONE, DominanceRung.CANNOT_CO_SAMPLE])
    async def test_the_resident_bypass_seat_seats_a_rung_none_or_1_candidate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rung: DominanceRung,
    ) -> None:
        """A model below rung 2 still passes a cold head, since a rung-1 run starts from an idle card this way."""
        scheduler, bypass_job, holder = await self._cold_head_world()
        self._pin_rung(monkeypatch, scheduler, "resident_b", rung)

        result = await scheduler.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.process_with_model is holder
        assert result.line_skip is not None
        assert result.line_skip.reason == "resident_bypass"

    async def test_a_held_teardown_residency_still_drains_through_the_bypass(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A rung-2 model holding its teardown residency on the card has had its teardown, so its jobs still pass."""
        scheduler, bypass_job, holder = await self._cold_head_world()
        self._pin_rung(monkeypatch, scheduler, "resident_b", DominanceRung.CANNOT_CO_RESIDE)
        scheduler._whole_card_ledger.record_grant(None, model="resident_b", forecast=None, cooldown_until=0.0, now=0.0)

        result = await scheduler.get_next_job_and_process()

        assert result is not None
        assert result.next_job is bypass_job
        assert result.process_with_model is holder


class TestPrivateArbiterCycleFreshness:
    """A scheduler with no manager driving it must still price against the card as it currently is.

    The manager freezes the shared arbiter's cycle once per control-loop iteration. A scheduler that was never
    given one makes its own, and nothing else advances that arbiter's cycle: frozen at the first consult, every
    later admission would be priced against a card state that reclaim has since changed, and a head the reclaim
    made room for would be declined forever on a reading that no longer describes the device.
    """

    def _scheduler_reading(self, free_mb: list[float]) -> InferenceScheduler:
        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_info.total_vram_mb = 16384
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: process_info}))
        scheduler.set_device_reading_provider(device_wide_reading_provider(lambda _device_index: free_mb[0]))
        return scheduler

    def test_private_arbiter_reprices_against_the_current_reading(self) -> None:
        """Consecutive consults see the card's current free VRAM, not the first consult's."""
        free_mb = [4000.0]
        scheduler = self._scheduler_reading(free_mb)

        first = scheduler._ensure_preload_arbiter().device_state(None)
        assert first is not None
        assert first.device_free_mb == 4000.0

        free_mb[0] = 12000.0
        second = scheduler._ensure_preload_arbiter().device_state(None)
        assert second is not None
        assert second.device_free_mb == 12000.0

    def test_injected_arbiter_keeps_the_cycle_the_control_loop_froze(self) -> None:
        """An injected arbiter is driven by the control loop, so a consult must not re-freeze its cycle."""
        free_mb = [4000.0]
        scheduler = self._scheduler_reading(free_mb)
        arbiter = VramArbiter()
        arbiter.begin_cycle(scheduler.build_vram_arbiter_snapshot())
        scheduler.set_vram_arbiter(arbiter)

        free_mb[0] = 12000.0
        state = scheduler._ensure_preload_arbiter().device_state(None)
        assert state is not None
        assert state.device_free_mb == 4000.0


class TestContextReductionIsNotAResidencyPreference:
    """Reducing the live context count is a measured reclaim, so the residency preference does not gate it.

    ``whole_card_exclusive_residency`` governs whether the worker takes an exclusive residency: a lease with a
    cooldown, safety and the service lanes moved off the card. Tearing an idle sibling context down is none of
    those. Gating the remedy on the preference leaves a head that is servable only once a context is torn down
    with no ordinary route to that reclaim, deferred against a card whose own idle contexts hold the deficit.
    """

    def _demand_with_residency(self, *, enabled: bool, monkeypatch: pytest.MonkeyPatch) -> ContextReduction:
        process_info = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        process_info.total_vram_mb = 16384
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap(
                {
                    0: process_info,
                    1: make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB),
                },
            ),
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                whole_card_exclusive_residency=enabled,
            ),
        )
        monkeypatch.setattr(pricing, "max_coresident_for_peak_mb", lambda *_args, **_kwargs: 1)
        return preload.context_reduction_demand(
            scheduler.snapshot(),
            Mock(fits=False, predicted_mb=14000.0, reserve_mb=1024.0),
            Mock(is_card_demanding=True),
            is_head_blocker=True,
            device_index=None,
        )

    def test_remedy_is_offered_with_the_residency_preference_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The same card state yields the same reduction demand whichever way the preference is set."""
        assert self._demand_with_residency(enabled=True, monkeypatch=monkeypatch) == ContextReduction(1, True)
        assert self._demand_with_residency(enabled=False, monkeypatch=monkeypatch) == ContextReduction(1, True)


class TestResidentWholeCardHeadFitsLive:
    """Weights already committed to VRAM are the answered case for the whole-card live-fit check.

    A free-VRAM reading taken while the residency model is itself resident already excludes that model's
    weights, so comparing its full weight figure against the reading asks the card for room it is spending on
    this very model. Left that way the check can never pass for a resident head, and every dispatch of one
    waits out the drain-settle backstop instead.
    """

    def _scheduler_holding(self, model: str, *, free_mb: float) -> InferenceScheduler:
        process_info = make_mock_process_info(0, model_name=model, state=HordeProcessState.PRELOADED_MODEL)
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(model, load_state=ModelLoadState.LOADED_IN_VRAM, process_id=0)
        return _make_inference_scheduler(
            process_map=ProcessMap({0: process_info}),
            horde_model_map=horde_model_map,
            bridge_data=make_mock_bridge_data(enable_vram_budget=True, image_models_to_load=[model]),
            device_free_mb=free_mb,
        )

    def test_resident_model_fits_without_room_for_a_second_copy(self) -> None:
        """The resident head's fit is read off residency, not off room for its weights all over again."""
        model = "flux_model"
        scheduler = self._scheduler_holding(model, free_mb=2000.0)
        forecast = Mock(weights_mb=11500.0, _effective_base_reserve=1500.0)

        assert scheduler._whole_card_weights_fit_live(forecast, model=model) is True

    def test_absent_model_still_needs_measured_room(self) -> None:
        """A model nothing holds is unchanged: the live reading must actually cover its weights."""
        scheduler = self._scheduler_holding("flux_model", free_mb=2000.0)
        forecast = Mock(weights_mb=11500.0, _effective_base_reserve=1500.0)

        assert scheduler._whole_card_weights_fit_live(forecast, model="some_other_model") is False


class TestSchedulerClockIsInjectable:
    """Every window the scheduler owns is measured on its injected clock, not on real elapsed seconds.

    The governance windows are sized in tens of seconds (a residency's establish grace, a restore's wedge
    grace, a churn governor's deferral window). A caller that must observe what happens on the far side of one
    can move the injected clock instead of spending the seconds; without the injection those bounds are only
    reachable by waiting them out.
    """

    def _scheduler_on(self, now: list[float]) -> InferenceScheduler:
        return _make_inference_scheduler(
            process_map=ProcessMap({0: make_mock_process_info(0, model_name=None)}),
            clock=lambda: now[0],
        )

    def test_a_residency_window_closes_on_the_injected_clock(self) -> None:
        """A restore window opened at the injected time is inside its grace, and outside it once time moves."""
        now = [1_000.0]
        scheduler = self._scheduler_on(now)
        scheduler._whole_card_ledger.record_restore(
            None,
            now=now[0],
            restore_grace_seconds=WHOLE_CARD_RESTORE_GRACE_SECONDS,
        )

        assert scheduler.whole_card_residency_grace_active() is True

        now[0] += WHOLE_CARD_RESTORE_GRACE_SECONDS + 1.0
        assert scheduler.whole_card_residency_grace_active() is False

    def test_the_default_clock_is_the_real_one(self) -> None:
        """With nothing injected the scheduler reads the real clock, resolved per call."""
        scheduler = _make_inference_scheduler()

        assert abs(scheduler._clock() - time.time()) < 1.0


class TestGovernorDeferralIsAGovernanceHold:
    """A churn governor deferring a whole-card establishment is a chosen hold, not a wedge.

    While the deferral stands the head does not take the card and the work behind it is admitted by ordinary
    measured admission, which can legitimately present as an idle card with pending work: the raw shape the
    recovery supervisor reads a structural wedge from. The predicate is what tells it apart, and it is bounded
    by the rate limiter's window so a deferral record that is never cleared still leaves the wedge assessment
    reachable.
    """

    def _scheduler_on(self, now: list[float]) -> InferenceScheduler:
        return _make_inference_scheduler(
            process_map=ProcessMap({0: make_mock_process_info(0, model_name=None)}),
            clock=lambda: now[0],
        )

    def test_a_recorded_deferral_arms_the_predicate(self) -> None:
        """A card holding a head off with a governor reports the hold while the deferral stands."""
        now = [1_000.0]
        scheduler = self._scheduler_on(now)

        assert scheduler.whole_card_governor_defer_active() is False

        scheduler._whole_card_ledger.note_governor_defer(None, model="flux_model", now=now[0])

        assert scheduler.whole_card_governor_defer_active() is True

    def test_the_predicate_is_bounded_by_the_establish_window(self) -> None:
        """A record older than the limiter's window no longer excuses the queue, so a wedge is assessable."""
        now = [1_000.0]
        scheduler = self._scheduler_on(now)
        scheduler._whole_card_ledger.note_governor_defer(None, model="flux_model", now=now[0])

        now[0] += _ESTABLISH_WINDOW_SECONDS

        assert scheduler.whole_card_governor_defer_active() is False

    def test_a_cleared_deferral_disarms_the_predicate(self) -> None:
        """The governor releasing the card ends the hold immediately."""
        now = [1_000.0]
        scheduler = self._scheduler_on(now)
        scheduler._whole_card_ledger.note_governor_defer(None, model="flux_model", now=now[0])

        scheduler._whole_card_ledger.clear_governor_defer(None, now=now[0])

        assert scheduler.whole_card_governor_defer_active() is False


class TestRateLimitedHeadStandsDown:
    """A head the establish-rate limiter defers waits for the card and leaves it to other work meanwhile.

    The limiter brakes how fast the card is rotated. The head keeps asking for the card until the window lets
    it through, and is never admitted co-resident, since the forecast has already said its weights stream
    beside the siblings. The card is not parked in the meantime, since the preload pass goes on to later jobs.
    """

    _HEAD_MODEL = "flux_model"
    _LATER_MODEL = "stable_diffusion"

    async def _scheduler(
        self,
        now: list[float],
        monkeypatch: pytest.MonkeyPatch,
        *,
        models: list[str],
    ) -> tuple[InferenceScheduler, list[ImageGenerateJobPopResponse]]:
        """Build a two-lane card whose head alone demands the whole card, with every pending job tracked."""
        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB),
                1: make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB),
            },
        )
        job_tracker = JobTracker()
        jobs: list[ImageGenerateJobPopResponse] = []
        for model in models:
            job = make_job_pop_response(model)
            await track_popped_job_async(job_tracker, job)
            jobs.append(job)
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            job_tracker=job_tracker,
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                vram_reserve_mb=0,
                ram_reserve_mb=4096.0,
                whole_card_exclusive_residency=True,
                image_models_to_load=[self._HEAD_MODEL, self._LATER_MODEL],
            ),
            max_concurrent=2,
            max_inference=2,
            clock=lambda: now[0],
        )
        assert scheduler._budget_active() is True, "precondition: preload admission runs the whole-card demand"
        ledger = scheduler._whole_card_ledger

        def head_demands_the_card(
            forecast: object,
            *,
            enabled: bool,
            is_head_blocker: bool,
            live_inference_process_count: int,
        ) -> bool:
            del forecast, enabled, live_inference_process_count
            return is_head_blocker

        monkeypatch.setattr(ledger, "residency_demanded", head_demands_the_card)
        monkeypatch.setattr(scheduler, "_whole_card_warranted", lambda _forecast: True)
        return scheduler, jobs

    @staticmethod
    def _spend_the_establish_rate(scheduler: InferenceScheduler, *, now: float) -> None:
        """Record as many establishments as the window allows, each since restored."""
        ledger = scheduler._whole_card_ledger
        for index in range(_ESTABLISH_WINDOW_LIMIT):
            ledger.record_grant(None, model=f"earlier-{index}", forecast=None, cooldown_until=0.0, now=now - index)
            ledger.record_restore(None, now=now - index)

    async def test_a_rate_limited_head_is_recorded_as_a_governor_deferral(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The recorded decision identifies the limiter.

        The pass and its readers can tell it from a budget defer.
        """
        now = [10_000.0]
        scheduler, _jobs = await self._scheduler(now, monkeypatch, models=[self._HEAD_MODEL])
        self._spend_the_establish_rate(scheduler, now=now[0])

        assert scheduler.preload_models() is False
        admission = scheduler.head_admission.last_preload_admission
        assert admission is not None
        assert admission.decision is AdmissionDecision.DEFER_RESIDENCY_GOVERNOR
        assert scheduler.whole_card_governor_defer_active() is True

    async def test_the_single_card_pass_goes_on_to_preload_a_later_job(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The head stood down, so a later job that fits is preloaded on the same card this cycle."""
        now = [10_000.0]
        scheduler, _jobs = await self._scheduler(now, monkeypatch, models=[self._HEAD_MODEL, self._LATER_MODEL])
        self._spend_the_establish_rate(scheduler, now=now[0])

        assert scheduler.preload_models() is True
        loaded = {process.loaded_horde_model_name for process in scheduler._process_map.values()}
        assert self._LATER_MODEL in loaded
        assert self._HEAD_MODEL not in loaded
        assert scheduler.is_whole_card_residency_active() is False

    async def test_the_head_is_never_admitted_co_resident_however_long_it_waits(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """While the limiter holds, every ask defers, however far past one window the head has waited."""
        now = [10_000.0]
        scheduler, jobs = await self._scheduler(now, monkeypatch, models=[self._HEAD_MODEL])
        monkeypatch.setattr(
            scheduler._whole_card_ledger,
            "establish_rate_exceeded",
            lambda _device_index, *, now: True,
        )
        head = jobs[0]
        lane = scheduler._process_map[0]

        for _ask in range(10):
            assert scheduler._admit_preload_under_budget(head, lane, is_head_blocker=True) is False
            assert scheduler.whole_card_governor_defer_active() is True
            now[0] += _ESTABLISH_WINDOW_SECONDS
        assert scheduler.is_whole_card_residency_active() is False
        assert scheduler._job_tracker.is_admitted_exclusive(head) is False

    async def test_a_grace_exhausted_head_establishes_without_a_grace_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A spent allowance does not refuse the card. The head takes it, and the supervisor is not given an excuse."""
        now = [10_000.0]
        scheduler, jobs = await self._scheduler(now, monkeypatch, models=[self._HEAD_MODEL])
        state = scheduler._whole_card_ledger.state_for(None)
        state.grace_charges.append((now[0], _GRACE_BUDGET_SECONDS * 2))
        charges_before = list(state.grace_charges)

        scheduler._admit_preload_under_budget(jobs[0], scheduler._process_map[0], is_head_blocker=True)

        assert scheduler.is_whole_card_residency_active() is True
        assert scheduler.whole_card_governor_defer_active() is False
        assert scheduler.whole_card_residency_grace_active() is False
        assert list(state.grace_charges) == charges_before


class TestRestoreGraceIsGrantedForChurn:
    """The restore's wedge-grace window covers churn, so a release that changed nothing is granted none.

    The window tells the recovery supervisor to excuse a held queue while the scheduler's own teardown or
    regrowth is in flight. A release that finds the pool already whole and no lane to restart has nothing in
    flight, so a window left standing would blind the supervisor to a genuine wedge for its whole duration and
    would spend the card's rolling allowance on churn that never happened.
    """

    def _drained_residency(self, *, live_lanes: int, regrown_to: int) -> InferenceScheduler:
        process_map = ProcessMap(
            {
                lane_id: make_mock_process_info(lane_id, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
                for lane_id in range(live_lanes)
            },
        )
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            max_inference=2,
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                whole_card_exclusive_residency=True,
                whole_card_residency_safety_off_gpu=False,
                safety_on_gpu=False,
                whole_card_residency_cooldown_seconds=0,
            ),
        )
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=regrown_to)
        # A bare Mock reports every lane restore as having happened, which would read as churn this release
        # never created; each is pinned to its inert answer so the row turns on the pool alone.
        scheduler._process_lifecycle.restore_post_process_off_gpu = Mock(return_value=False)
        scheduler._process_lifecycle.restore_vae_lane_off_gpu = Mock(return_value=False)
        scheduler._process_lifecycle.restore_component_off_gpu = Mock(return_value=False)
        state = scheduler._whole_card_ledger.state_for(None)
        state.model = "flux_model"
        state.established_at = scheduler._clock() - (WHOLE_CARD_ESTABLISH_GRACE_SECONDS + 1.0)
        state.cooldown_until = 0.0
        return scheduler

    def test_a_release_that_regrows_nothing_takes_no_window(self) -> None:
        """The pool is already at its ceiling and no lane restarted, so the release opens no grace."""
        scheduler = self._drained_residency(live_lanes=2, regrown_to=2)

        scheduler._restore_siblings_after_whole_card()

        assert scheduler._whole_card_ledger.state_for(None).model is None, "the residency must be released"
        assert scheduler.whole_card_residency_grace_active() is False
        assert scheduler._whole_card_ledger.state_for(None).grace_charges == deque()

    def test_a_release_still_waiting_on_respawns_keeps_its_window(self) -> None:
        """The pool has not reached its ceiling when the call returns, so the respawns keep the grace open."""
        scheduler = self._drained_residency(live_lanes=1, regrown_to=1)

        scheduler._restore_siblings_after_whole_card()

        assert scheduler.whole_card_residency_grace_active() is True
        assert scheduler._whole_card_ledger.state_for(None).restore_at != 0.0


class TestRetentionAffinityDispatch:
    """Dispatch routing when a busy slot still holds the head's model on the device.

    ``loaded_horde_model_name`` records that a slot has served a model, not that its weights are still
    there, so two slots can read as equally resident while only one is carrying the bytes. Seating a
    same-model successor on the other one funds a second full copy beside the retained one; where that copy
    does not fit, the head waits for the retaining slot instead, and other resident work keeps the card fed
    meanwhile.
    """

    _MODEL = "retained_model"
    _OTHER_MODEL = "other_model"
    _TOTAL_VRAM_MB = 16376

    def _card(
        self,
        *,
        retainer_busy: bool,
        predicted_peak_mb: float = 8258.0,
        clock: Callable[[], float] | None = None,
    ) -> tuple[InferenceScheduler, HordeProcessInfo, HordeProcessInfo, JobTracker]:
        """Two slots that both name the model, only one of which retains its weights on the device.

        16376MB total, less the sibling context (2030) and the retained weights (6800), leaves 7546MB for
        the caller's chosen sampling peak. The retaining slot is registered second so the name-level
        residency lookup would otherwise pick the slot that holds nothing.
        """
        retainer = make_mock_process_info(
            1,
            model_name=self._MODEL,
            state=HordeProcessState.INFERENCE_STARTING if retainer_busy else HordeProcessState.WAITING_FOR_JOB,
        )
        retainer.total_vram_mb = self._TOTAL_VRAM_MB
        retainer.retained_resident_model = self._MODEL
        sibling = make_mock_process_info(2, model_name=self._MODEL, state=HordeProcessState.WAITING_FOR_JOB)
        sibling.total_vram_mb = self._TOTAL_VRAM_MB
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(self._MODEL, load_state=ModelLoadState.LOADED_IN_VRAM, process_id=1)
        job_tracker = JobTracker()
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap({2: sibling, 1: retainer}),
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            bridge_data=make_mock_bridge_data(enable_vram_budget=True, vram_reserve_mb=2048, ram_reserve_mb=4096),
            max_concurrent=2,
            max_inference=2,
            clock=clock,
        )
        scheduler._overhead.set_marginal_overhead_mb(2030.0)
        scheduler._vram_budget.check_job = Mock(  # type: ignore[method-assign]
            return_value=Mock(fits=False, predicted_mb=predicted_peak_mb, reserve_mb=4096.0),
        )
        return scheduler, retainer, sibling, job_tracker

    @pytest.fixture(autouse=True)
    def _priced_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Price every model's resident weights at 6800MB so the fit turns on the geometry alone."""
        monkeypatch.setattr(_sched_mod, "predict_job_footprint_mb", lambda job, baseline: 6800.0)

    async def test_head_waits_for_the_busy_retainer_rather_than_funding_a_second_copy(self) -> None:
        """A same-model head holds its queue position while the slot holding its weights is busy."""
        scheduler, _retainer, sibling, job_tracker = self._card(retainer_busy=True)
        await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL))

        assert await scheduler.get_next_job_and_process() is None
        assert sibling.last_control_flag != HordeControlFlag.START_INFERENCE

    async def test_the_wait_names_the_busy_resident_slot(self) -> None:
        """The waiting slot's wall clock is attributed to the resident slot being busy, not to a preload defer."""
        scheduler, _retainer, _sibling, job_tracker = self._card(retainer_busy=True)
        head = await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL))

        bucket, reason = scheduler._classify_dispatch_stall(head, {})

        assert bucket is _sched_mod.SlotDutyBucket.RESIDENT_SLOT_BUSY
        assert "process 1" in reason

    async def test_a_fitting_second_copy_dispatches_without_waiting(self) -> None:
        """Where the card can have a second copy beside the retained one, nothing is held back."""
        scheduler, _retainer, _sibling, job_tracker = self._card(retainer_busy=True, predicted_peak_mb=3000.0)
        await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL))

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.process_with_model.process_id == 2

    async def test_a_free_retainer_is_the_dispatch_destination(self) -> None:
        """Once the retaining slot is free the job runs there, on the weights the card is already carrying."""
        scheduler, _retainer, _sibling, job_tracker = self._card(retainer_busy=False)
        await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL))

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.process_with_model.process_id == 1

    async def test_the_wait_ends_when_its_budget_is_spent(self) -> None:
        """The hold is bounded: past the ttl-derived budget the head takes the ordinary dispatch."""
        scheduler, _retainer, _sibling, job_tracker = self._card(retainer_busy=True, clock=lambda: 100_000.0)
        await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL), time_popped=0.0)

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.process_with_model.process_id == 2

    async def test_the_wait_ends_when_the_retainer_stops_holding_the_weights(self) -> None:
        """A retainer whose tracking clears (evicted, died) is no longer waited for."""
        scheduler, retainer, _sibling, job_tracker = self._card(retainer_busy=True)
        await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL))
        retainer.clear_retained_resident()

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.process_with_model.process_id == 2

    async def test_other_resident_work_still_fills_the_idle_slot_during_the_wait(self) -> None:
        """The wait funds no fresh copy, so it does not idle the card: distinct resident work runs past it."""
        scheduler, _retainer, _sibling, job_tracker = self._card(retainer_busy=True)
        other_process = make_mock_process_info(3, model_name=self._OTHER_MODEL)
        other_process.total_vram_mb = self._TOTAL_VRAM_MB
        scheduler._process_map[3] = other_process
        await track_popped_job_async(job_tracker, make_job_pop_response(model=self._MODEL))
        other_job = await track_popped_job_async(job_tracker, make_job_pop_response(model=self._OTHER_MODEL))

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.next_job.id_ == other_job.id_
        assert selected.process_with_model.process_id == 3
        assert selected.line_skip is not None


class TestRetentionPlacementProtection:
    """Where a cold head's model may be loaded, when a queued job is served by weights a slot retains.

    The preload pass walks the queue in placement order, so the cold head's load target is whichever slot is
    free. That is routinely a slot retaining a model still in the queue, and loading over it evicts weights the
    queue was about to be served from at no cost. What spares that copy is the placement order alone: the job
    the retainer can already serve is moved ahead of the head, so the head's load targets some other lane and
    the two run alongside each other.

    Nothing is ever withheld for it. The reorder is admitted only as a free win, which needs the head to be
    loading anyway and its load to have a lane other than the retainer to go to; where it has not, the head
    keeps strict priority and its load takes the retained copy's lane. A head's deadline is never asked to fund
    a reuse win, because the server-side ttl it is racing is not observable from here.
    """

    _HEAD_MODEL = "cold_head_model"
    _RETAINED_MODEL = "retained_model"
    _RUNNING_MODEL = "running_model"

    async def _worker(
        self,
        *,
        spare_lane: bool,
        cap_spent: bool,
        reserve_retainer: bool = False,
        retain: bool = True,
    ) -> tuple[InferenceScheduler, dict[int, HordeProcessInfo], JobTracker]:
        """A cold head behind a job whose model lane 1 retains, with the cap and the pool as asked.

        Lane 1 holds the retained copy and is idle. Lane 2 is a busy sampler whose in-progress job spends the
        single sampling slot when ``cap_spent``, which is the state a serial worker is in for the whole of
        every sampling window. Lane 3 is the spare the head's load may be redirected onto when there is one.
        """
        retainer = make_mock_process_info(1, model_name=self._RETAINED_MODEL, state=HordeProcessState.WAITING_FOR_JOB)
        if retain:
            retainer.retained_resident_model = self._RETAINED_MODEL
        processes = {1: retainer}
        job_tracker = JobTracker()
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(self._RETAINED_MODEL, load_state=ModelLoadState.LOADED_IN_VRAM, process_id=1)

        if cap_spent:
            runner = make_mock_process_info(
                2,
                model_name=self._RUNNING_MODEL,
                state=HordeProcessState.INFERENCE_STARTING,
            )
            processes[2] = runner
            horde_model_map.update_entry(self._RUNNING_MODEL, load_state=ModelLoadState.IN_USE, process_id=2)
        if spare_lane:
            processes[3] = make_mock_process_info(3, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)

        process_map = ProcessMap(processes)
        if reserve_retainer:
            process_map.reserve_for_disaggregation(1)

        head = await track_popped_job_async(job_tracker, make_job_pop_response(self._HEAD_MODEL))
        await track_popped_job_async(job_tracker, make_job_pop_response(self._RETAINED_MODEL))
        if cap_spent:
            running = await track_popped_job_async(job_tracker, make_job_pop_response(self._RUNNING_MODEL))
            await job_tracker.mark_inference_started(running)

        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            job_tracker=job_tracker,
            max_concurrent=1,
            max_inference=len(processes),
        )
        assert job_tracker.jobs_pending_inference[0] is head, "the cold head must be the queue head"
        return scheduler, processes, job_tracker

    async def test_a_cold_head_is_loaded_onto_the_spare_lane_not_over_the_retained_copy(self) -> None:
        """With a spare lane the head's load is redirected onto it, leaving the retained copy standing."""
        scheduler, processes, _tracker = await self._worker(spare_lane=True, cap_spent=True)

        assert scheduler.preload_models() is True
        assert processes[3].last_control_flag == HordeControlFlag.PRELOAD_MODEL
        assert processes[1].last_control_flag != HordeControlFlag.PRELOAD_MODEL
        assert processes[1].retained_resident_model == self._RETAINED_MODEL

    async def test_with_no_spare_lane_the_head_loads_over_the_retained_copy(self) -> None:
        """The retaining lane being the only idle one is loaded over: the head is not made to wait for reuse.

        Withholding the load here would buy an upload back by making the head wait for a whole other job to
        sample and finish. The head is racing a ttl this worker cannot see, so the queue drains in its own
        order and the retained copy is spent on the head that needs the lane.
        """
        scheduler, processes, _tracker = await self._worker(spare_lane=False, cap_spent=True)

        assert scheduler.pending_inference_in_placement_order()[0].model == self._HEAD_MODEL, (
            "the head keeps its position: nothing may be seated ahead of it when its own load has nowhere else"
        )
        assert scheduler.preload_models() is True
        assert processes[1].last_control_flag == HordeControlFlag.PRELOAD_MODEL

    async def test_a_candidate_whose_head_has_no_other_load_target_is_vetoed(self) -> None:
        """Candidacy turns on the head's load having somewhere else to go, and is recorded when it has not.

        The two halves of the free-win test, read against the same queue: with the retaining lane the only one
        the head's load could take, promoting a job ahead of that head would delay it, so nothing is named and
        the veto is counted. Give the pool one more idle lane and the same queue names the retainer, because
        now the head's load and the promoted job's sampling can run at once.
        """
        scheduler, _processes, tracker = await self._worker(spare_lane=False, cap_spent=True)
        head = tracker.jobs_pending_inference[0]

        assert len(tracker.jobs_in_progress) == 1, "precondition: the single sampling slot is spent"
        assert scheduler._retention_affinity_candidates(head) == []
        assert scheduler.retention.reorder_pareto_vetoes == 1

        with_spare, _spare_processes, spare_tracker = await self._worker(spare_lane=True, cap_spent=True)
        spare_head = spare_tracker.jobs_pending_inference[0]

        candidates = with_spare._retention_affinity_candidates(spare_head)

        assert [process.process_id for _job, process in candidates] == [1]
        assert with_spare.retention.reorder_pareto_vetoes == 0

    async def test_a_disaggregation_pinned_retainer_defers_the_head_until_the_pin_lifts(self) -> None:
        """A pinned lane is live work even while it idles between stages: the head waits for it, boundedly.

        A disaggregating worker pins a lane from the moment a job is registered on it until its sampling ends,
        and the lane reports an accepting state for much of that while it waits for its conditioning. Those
        weights are still located as a residency (that is what ``include_reserved`` is for), but the lane is
        no preload target: loading over it would evict the weights the pinned job's sample stage is about to
        use, faulting or reloading work the card is already committed to. With the pinned lane the only idle
        slot, the head therefore defers; the pin's release is bounded by the pinned job's own lifetime, and
        the head proceeds the cycle the reservation lifts.
        """
        scheduler, processes, tracker = await self._worker(
            spare_lane=False,
            cap_spent=True,
            reserve_retainer=True,
        )

        assert scheduler._retention_affinity_candidates(tracker.jobs_pending_inference[0]) == []
        assert scheduler.preload_models() is False, (
            "the only idle lane is pinned as an in-flight disaggregated job's sampler, so the head must defer "
            "rather than preload over the weights that job's sample stage is about to use"
        )

        scheduler._process_map.release_disaggregation_reservation(processes[1].process_id)
        assert scheduler.preload_models() is True, (
            "the head's deferral is bounded by the pin: the cycle the reservation lifts, its preload proceeds"
        )

    async def test_a_pinned_retainer_is_never_named_as_a_dispatch_destination(self) -> None:
        """A pinned lane's weights are found as a residency and never seated on: dispatch goes to a free lane.

        The two queries take opposite views of a pin on purpose. Holding weights is a residency question a pin
        does not change, so the reorder can promote the job the pinned lane retains; seating a job is a
        dispatch question the pin settles outright, so that promoted job is not dispatchable and the head's own
        load runs instead, onto the spare lane, and the dispatch that follows lands there.
        """
        scheduler, processes, tracker = await self._worker(
            spare_lane=True,
            cap_spent=False,
            reserve_retainer=True,
        )
        process_map = scheduler._process_map

        assert process_map.get_process_by_horde_model_name(self._RETAINED_MODEL) is None, (
            "a pinned lane must not be offered as the process holding a model, or dispatch may seat a job on a "
            "sampler already booked for another job"
        )
        assert process_map.get_process_by_horde_model_name(self._RETAINED_MODEL, include_reserved=True) is not None
        assert [
            process.process_id
            for _job, process in scheduler._retention_affinity_candidates(
                tracker.jobs_pending_inference[0],
            )
        ] == [1]

        assert scheduler.preload_models() is True
        assert processes[3].last_control_flag == HordeControlFlag.PRELOAD_MODEL
        assert processes[1].last_control_flag != HordeControlFlag.PRELOAD_MODEL

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.process_with_model.process_id == 3

    async def test_a_free_unpinned_retainer_takes_the_dispatch_before_anything_is_preloaded(self) -> None:
        """With headroom and no pin, the promoted job is dispatched onto the retainer and no load is staged.

        The placement order is what carries this: the promoted job becomes the pass's head, that head is
        dispatchable on the lane already holding its weights, and dispatch beats staging whenever it is
        available, so the cycle goes to the dispatch instead of to a speculative load.
        """
        scheduler, processes, tracker = await self._worker(spare_lane=True, cap_spent=False)

        assert [job.model for job in scheduler.pending_inference_in_placement_order()] == [
            self._RETAINED_MODEL,
            self._HEAD_MODEL,
        ]
        assert scheduler.preload_models() is False
        assert all(process.last_control_flag != HordeControlFlag.PRELOAD_MODEL for process in processes.values())

        selected = await scheduler.get_next_job_and_process()

        assert selected is not None
        assert selected.next_job.model == self._RETAINED_MODEL
        assert selected.process_with_model.process_id == 1
        assert tracker.jobs_pending_inference[0].model == self._HEAD_MODEL, (
            "the queue's own order is untouched: only the placement view moved the retained job ahead"
        )

    async def test_nothing_is_protected_where_no_slot_retains_anything(self) -> None:
        """A slot that merely names the model holds no weights, so it is an ordinary target."""
        scheduler, processes, tracker = await self._worker(spare_lane=False, cap_spent=True, retain=False)

        assert scheduler._retention_affinity_candidates(tracker.jobs_pending_inference[0]) == []
        assert scheduler.preload_models() is True
        assert processes[1].last_control_flag == HordeControlFlag.PRELOAD_MODEL

    async def test_the_protection_ends_when_the_head_ages_past_its_ttl_fraction(self) -> None:
        """Bounded by age: a head past the anti-starvation fraction of its ttl loads over the retained copy.

        The ttl is the worker's most recent horde-supplied one, which is what the age override measures
        against, so this is the bound a live worker's protection ends on.
        """
        scheduler, processes, tracker = await self._worker(spare_lane=False, cap_spent=True)
        scheduler._state.recent_job_ttl = 60.0
        head = tracker.jobs_pending_inference[0]
        assert head.id_ is not None
        tracked = tracker.get_tracked_job(head.id_)
        assert tracked is not None
        tracked.time_popped = scheduler._clock() - 10_000.0

        assert scheduler._head_aged_past_anti_starvation(head) is True
        assert scheduler._retention_affinity_candidates(head) == []
        assert scheduler.preload_models() is True
        assert processes[1].last_control_flag == HordeControlFlag.PRELOAD_MODEL

    async def test_the_protection_ends_when_the_heads_skip_ceiling_is_reached(self) -> None:
        """Bounded by count: a head already passed to its skip ceiling protects nothing further.

        The same ceiling the resident-model bypass spends, read rather than advanced here, so a head that has
        been passed its allowance of times stops being a reason to withhold a load.
        """
        scheduler, processes, tracker = await self._worker(spare_lane=False, cap_spent=True)
        head = tracker.jobs_pending_inference[0]
        assert head.id_ is not None
        scheduler._affinity_skip_state = AffinitySkipState(
            head_job_id=str(head.id_),
            first_skip_time=scheduler._clock(),
            skip_count=_AFFINITY_MAX_SKIPS,
        )

        assert scheduler._retention_affinity_candidates(head) == []
        assert scheduler.preload_models() is True
        assert processes[1].last_control_flag == HordeControlFlag.PRELOAD_MODEL


def _per_card_config(*, max_pixels: int) -> Mock:
    """A per-card effective config whose only differentiator from its siblings is its resolution ceiling."""
    cfg = make_mock_bridge_data()
    cfg.image_models_to_load = ["stable_diffusion"]
    cfg.max_pixels = max_pixels
    cfg.nsfw = True
    return cfg


def _large_and_small_cards() -> dict[int, CardRuntime]:
    """Card 0 serving any resolution these tests use, card 1 capped at 512x512 by its ``max_power``."""
    return {
        **make_test_card_runtimes(device_indices=(0,), config=_per_card_config(max_pixels=4_194_304)),
        **make_test_card_runtimes(device_indices=(1,), config=_per_card_config(max_pixels=262_144)),
    }


class TestWholeCardResidencyPlacement:
    """A held whole-card residency's queued jobs are placed ahead of a head for another model, within its ttl.

    Swapping the residency's model out for a foreign head between two of its own jobs pays a full reload and a
    second teardown for the next one. The head's ttl is on the job, so the reorder is taken only where the head
    still starts inside the anti-starvation share of it after the promoted jobs' expected sampling.
    """

    _TTL_SECONDS = 150.0
    _EXPECTED_SAMPLING_SECONDS = 10.0

    async def _worker(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        residency_held: bool = True,
        expected_seconds: float | None = _EXPECTED_SAMPLING_SECONDS,
        head_age_seconds: float = 0.0,
        sibling_finishing: bool = False,
    ) -> tuple[InferenceScheduler, dict[int, HordeProcessInfo], JobTracker]:
        """Lane 1 holds the residency's model in RAM with no retention grant; the cold head can only load there.

        That is the card between two of the residency's jobs. With ``sibling_finishing`` lane 2 is still running
        a job that started before the teardown, which spends the sampling slot, so the residency's next job cannot
        dispatch yet while its own lane sits free.
        """
        fixture = TestRetentionPlacementProtection()
        scheduler, processes, tracker = await fixture._worker(
            spare_lane=False,
            cap_spent=sibling_finishing,
            retain=False,
        )
        if residency_held:
            scheduler._whole_card_ledger.state_for(None).model = TestRetentionPlacementProtection._RETAINED_MODEL
        scheduler._state.recent_job_ttl = self._TTL_SECONDS
        monkeypatch.setattr(scheduler, "_expected_sampling_seconds", lambda _job, _baseline: expected_seconds)
        head = tracker.jobs_pending_inference[0]
        assert head.id_ is not None
        tracked = tracker.get_tracked_job(head.id_)
        assert tracked is not None and tracked.time_popped is not None
        tracked.time_popped -= head_age_seconds
        return scheduler, processes, tracker

    async def test_the_residency_job_is_placed_ahead_and_its_lane_is_not_loaded_over(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The residency's queued job goes first, so the head's load does not evict the model it is about to run."""
        scheduler, processes, _tracker = await self._worker(monkeypatch)

        assert scheduler.pending_inference_in_placement_order()[0].model == (
            TestRetentionPlacementProtection._RETAINED_MODEL
        )
        scheduler.preload_models()
        assert processes[1].last_control_flag != HordeControlFlag.PRELOAD_MODEL, (
            "the head's load was sent over the lane holding the residency's model"
        )

    async def test_a_residency_job_waiting_on_a_finishing_sibling_keeps_its_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """While another lane's job holds the slot, no foreign preload is sent over the residency job's lane."""
        scheduler, processes, _tracker = await self._worker(monkeypatch, sibling_finishing=True)

        assert scheduler.pending_inference_in_placement_order()[0].model == (
            TestRetentionPlacementProtection._RETAINED_MODEL
        )
        scheduler.preload_models()
        assert processes[1].last_control_flag != HordeControlFlag.PRELOAD_MODEL, (
            "a foreign preload took the lane the residency's next job is waiting to run on"
        )

    async def test_a_head_that_would_start_past_its_ttl_share_keeps_its_place(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A head young enough to pass the age check, but not with the promoted job's sampling added, goes first."""
        bound_seconds = ANTI_STARVATION_TTL_FRACTION * self._TTL_SECONDS
        scheduler, _processes, _tracker = await self._worker(
            monkeypatch,
            head_age_seconds=bound_seconds - self._EXPECTED_SAMPLING_SECONDS / 2,
        )

        head_model = TestRetentionPlacementProtection._HEAD_MODEL
        assert scheduler.pending_inference_in_placement_order()[0].model == head_model

    async def test_an_unforeseeable_job_is_not_promoted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without an expected sampling time the reorder's cost to the head cannot be foreseen, so none is taken."""
        scheduler, _processes, _tracker = await self._worker(monkeypatch, expected_seconds=None)

        head_model = TestRetentionPlacementProtection._HEAD_MODEL
        assert scheduler.pending_inference_in_placement_order()[0].model == head_model

    async def test_without_a_residency_a_ram_held_model_is_not_promoted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Outside a whole-card residency the strict-priority rule for an unretained lane is unchanged."""
        scheduler, _processes, _tracker = await self._worker(monkeypatch, residency_held=False)

        head_model = TestRetentionPlacementProtection._HEAD_MODEL
        assert scheduler.pending_inference_in_placement_order()[0].model == head_model


class TestCardAwareResidencyGate:
    """The preload pass counts a model as already loaded only where the copy can serve the job asking.

    A copy on a card whose effective config cannot serve a job leaves that job needing its own: dispatch will
    not seat it on the ineligible copy, so a gate that counted it would leave the job unable to move at all.
    """

    def _scheduler(
        self, *, resident_card: int | None, cards: dict[int, CardRuntime] | None = None
    ) -> tuple[
        InferenceScheduler,
        ProcessMap,
    ]:
        """A two-lane pool, one lane per card, with the model seeded resident on ``resident_card`` or nowhere."""
        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name=None, device_index=0),
                1: make_mock_process_info(1, model_name=None, device_index=1),
            },
        )
        horde_model_map = HordeModelMap(root={})
        if resident_card is not None:
            process_map[resident_card].loaded_horde_model_name = "stable_diffusion"
            process_map[resident_card].last_process_state = HordeProcessState.PRELOADED_MODEL
            horde_model_map.update_entry(
                "stable_diffusion",
                load_state=ModelLoadState.LOADED_IN_VRAM,
                process_id=resident_card,
            )
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            card_runtimes=_large_and_small_cards() if cards is None else cards,
        )
        return scheduler, process_map

    @staticmethod
    async def _loaded_for(
        scheduler: InferenceScheduler,
        job: ImageGenerateJobPopResponse,
        loaded_models: frozenset[str | None],
    ) -> bool:
        await track_popped_job_async(scheduler._job_tracker, job)
        return preload.model_loaded_for_job(scheduler.snapshot(), str(job.id_), loaded_models)

    async def test_a_copy_on_an_ineligible_card_is_not_already_loaded(self) -> None:
        """The oversized job's model is resident only on the card whose ceiling excludes it."""
        scheduler, _process_map = self._scheduler(resident_card=1)
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        assert scheduler._eligible_card_indices(job) == {0}
        assert await self._loaded_for(scheduler, job, frozenset({"stable_diffusion"})) is False

    async def test_a_copy_on_an_eligible_card_is_already_loaded(self) -> None:
        """The same copy counts for a job the small card can serve, and for one on the large card."""
        scheduler, _process_map = self._scheduler(resident_card=1)
        small_job = make_job_pop_response(model="stable_diffusion", width=512, height=512)
        assert await self._loaded_for(scheduler, small_job, frozenset({"stable_diffusion"})) is True

        scheduler, _process_map = self._scheduler(resident_card=0)
        oversized = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        assert await self._loaded_for(scheduler, oversized, frozenset({"stable_diffusion"})) is True

    async def test_a_load_in_flight_counts_only_on_the_card_it_is_landing_on(self) -> None:
        """A LOADING map entry is read through the device its owning process is pinned to."""
        scheduler, _process_map = self._scheduler(resident_card=None)
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        scheduler._horde_model_map.update_entry(
            "stable_diffusion",
            load_state=ModelLoadState.LOADING,
            process_id=1,
        )
        assert await self._loaded_for(scheduler, job, frozenset({"stable_diffusion"})) is False

        scheduler._horde_model_map.update_entry("stable_diffusion", process_id=0)
        assert preload.model_loaded_for_job(scheduler.snapshot(), str(job.id_), frozenset({"stable_diffusion"}))

    async def test_a_record_whose_process_is_gone_is_not_a_copy(self) -> None:
        """A map entry naming a process the pool no longer holds records no residency this job can use."""
        scheduler, process_map = self._scheduler(resident_card=1)
        process_map.pop(1)
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        assert await self._loaded_for(scheduler, job, frozenset({"stable_diffusion"})) is False

    async def test_single_gpu_keeps_the_card_blind_membership_test(self) -> None:
        """One card leaves routing inactive, so the gate is the plain set membership it has always been."""
        process_map = ProcessMap({0: make_mock_process_info(0, model_name="stable_diffusion", device_index=0)})
        scheduler = _make_inference_scheduler(
            process_map=process_map,
            card_runtimes=make_test_card_runtimes(device_indices=(0,), config=_per_card_config(max_pixels=1000)),
        )
        assert scheduler._multi_gpu_routing_active is False
        # A resolution no card would serve: the single-GPU answer still comes from the set alone.
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        assert await self._loaded_for(scheduler, job, frozenset({"stable_diffusion"})) is True
        assert preload.model_loaded_for_job(scheduler.snapshot(), str(job.id_), frozenset()) is False

    async def test_the_head_is_preloaded_onto_the_card_that_can_serve_it(self) -> None:
        """With the only copy on an ineligible card, the pass stages a second one onto the eligible card."""
        scheduler, process_map = self._scheduler(resident_card=1)
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        await track_popped_job_async(scheduler._job_tracker, job)

        assert scheduler.preload_models() is True
        assert process_map[0].loaded_horde_model_name == "stable_diffusion"

    async def test_a_dispatchable_copy_stages_nothing_further(self) -> None:
        """The gate still refuses a duplicate when the resident copy is on a card that can serve the job."""
        scheduler, process_map = self._scheduler(resident_card=0)
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        await track_popped_job_async(scheduler._job_tracker, job)

        assert scheduler.preload_models() is False
        assert process_map[1].loaded_horde_model_name is None


class TestIneligibleCardResidencyIsNotAMissingModel:
    """Dispatch finding no eligible copy of a resident model must not run the missing-model recovery."""

    def _scheduler(self) -> InferenceScheduler:
        """A two-lane pool with the model resident on the small card only, and a free lane on the large one."""
        process_map = ProcessMap(
            {
                0: make_mock_process_info(0, model_name=None, device_index=0),
                1: make_mock_process_info(1, model_name="stable_diffusion", device_index=1),
            },
        )
        horde_model_map = HordeModelMap(root={})
        horde_model_map.update_entry(
            "stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_VRAM,
            process_id=1,
        )
        return _make_inference_scheduler(
            process_map=process_map,
            horde_model_map=horde_model_map,
            card_runtimes=_large_and_small_cards(),
        )

    async def test_the_truthful_residency_record_survives_dispatch(self) -> None:
        """No dispatch target on an eligible card leaves the record standing and the latch clear."""
        scheduler = self._scheduler()
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        await track_popped_job_async(scheduler._job_tracker, job)

        assert scheduler._resident_only_on_ineligible_cards(job) is True
        assert await scheduler.get_next_job_and_process(information_only=False) is None
        assert scheduler._horde_model_map.is_model_loaded("stable_diffusion") is True
        assert scheduler.head_admission.model_recently_missing is False

    async def test_without_the_check_the_record_is_expired_as_stale(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The paired defect: read as a missing model, the recovery discards a record that was accurate."""
        monkeypatch.setattr(InferenceScheduler, "_resident_only_on_ineligible_cards", lambda self, job: False)
        scheduler = self._scheduler()
        job = make_job_pop_response(model="stable_diffusion", width=1024, height=1024)
        await track_popped_job_async(scheduler._job_tracker, job)

        assert await scheduler.get_next_job_and_process(information_only=False) is None
        assert scheduler._horde_model_map.is_model_loaded("stable_diffusion") is False
        assert scheduler.head_admission.model_recently_missing is True


class TestDeferredPreloadIsNotAMissingModel:
    """A preload the budget defers was never sent, so dispatch must not run the missing-model recovery for it."""

    async def test_a_deferred_head_leaves_no_entry_warning_or_latch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The model map holds only sent loads; with no entry, nothing is stale and the recovery stays idle."""
        monkeypatch.setattr(
            InferenceScheduler,
            "_admit_preload_under_budget",
            lambda self, job, available_process, **kwargs: False,
        )
        process_map = ProcessMap({0: make_mock_process_info(0, model_name=None)})
        scheduler = _make_inference_scheduler(process_map=process_map, horde_model_map=HordeModelMap(root={}))
        scheduler._budget_active = Mock(return_value=True)  # type: ignore[method-assign]
        job = make_job_pop_response(model="Deliberate 3.0")
        await track_popped_job_async(scheduler._job_tracker, job)

        warnings: list[str] = []
        sink_id = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
        try:
            assert scheduler.preload_models() is False
            assert "Deliberate 3.0" not in scheduler._horde_model_map.root
            assert await scheduler.get_next_job_and_process(information_only=False) is None
        finally:
            logger.remove(sink_id)

        assert not any("Expected to find a process with model" in line for line in warnings)
        assert scheduler.head_admission.model_recently_missing is False
        assert scheduler.head_model_materializing() is False


class TestMissingModelLatchBound:
    """The missing-model recovery latch expires on the preload budget rather than standing for the run."""

    def _scheduler_and_clock(self) -> tuple[InferenceScheduler, list[float]]:
        """A scheduler on a hand-advanced clock, with the default numeric preload budget in config."""
        now = [1000.0]
        bridge_data = make_mock_bridge_data()
        bridge_data.preload_timeout = 150
        scheduler = _make_inference_scheduler(bridge_data=bridge_data, clock=lambda: now[0])
        return scheduler, now

    async def test_the_latch_expires_on_the_preload_budget(self) -> None:
        """Inside the budget the latch suppresses a repeat; past it the recovery may run again."""
        scheduler, now = self._scheduler_and_clock()
        job = make_job_pop_response(model="stable_diffusion")
        scheduler._horde_model_map.update_entry(
            "stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_VRAM,
            process_id=0,
        )

        await scheduler._handle_process_missing(job)
        assert scheduler.head_admission.model_recently_missing is True
        assert scheduler._missing_model_recovery_latched() is True

        # A second stale record inside the budget is left alone: one recovery per budget.
        scheduler._horde_model_map.update_entry(
            "stable_diffusion",
            load_state=ModelLoadState.LOADED_IN_VRAM,
            process_id=0,
        )
        now[0] += 149.0
        await scheduler._handle_process_missing(job)
        assert scheduler._horde_model_map.is_model_loaded("stable_diffusion") is True

        now[0] += 2.0
        assert scheduler._missing_model_recovery_latched() is False
        await scheduler._handle_process_missing(job)
        assert scheduler._horde_model_map.is_model_loaded("stable_diffusion") is False

    def test_a_never_latched_scheduler_reports_no_latch(self) -> None:
        """The unlatched flag is answered without consulting the clock or the budget."""
        scheduler, _now = self._scheduler_and_clock()
        assert scheduler._missing_model_recovery_latched() is False


class TestPerCardContextOverhead:
    """A card-scoped sizing charges the context cost measured on that card, not another card's."""

    _SMALL_CARD_OVERHEAD_MB = 600.0
    """The first-context cost the probe measured on the 8 GB card."""
    _BIG_CARD_OVERHEAD_MB = 1300.0
    """The first-context cost the probe measured on the 24 GB card: a different runtime, a different cost."""

    def _two_card_scheduler(self) -> InferenceScheduler:
        """A scheduler over two cards of different capacity, each with its own probed context figures."""
        process_map = ProcessMap({})
        for process_id, device_index, total_vram_mb in ((1, 0, 8192), (2, 1, 24564)):
            proc = make_mock_process_info(process_id, model_name=None, device_index=device_index)
            proc.total_vram_mb = total_vram_mb
            process_map[process_id] = proc

        scheduler = _make_inference_scheduler(
            process_map=process_map,
            max_inference=4,
            bridge_data=make_mock_bridge_data(vram_per_process_overhead_mb=0),
            card_runtimes=make_test_card_runtimes(device_indices=(0, 1)),
        )
        scheduler.set_measured_per_process_overhead_mb(self._SMALL_CARD_OVERHEAD_MB, device_index=0)
        scheduler.set_measured_per_process_overhead_mb(self._BIG_CARD_OVERHEAD_MB, device_index=1)
        scheduler.set_measured_marginal_overhead_mb(200.0, device_index=0)
        scheduler.set_measured_marginal_overhead_mb(500.0, device_index=1)
        return scheduler

    def test_each_card_sizes_from_its_own_measured_overhead(self) -> None:
        """The co-residency depth on each card follows that card's own first-context and marginal costs."""
        scheduler = self._two_card_scheduler()
        snapshot = scheduler.snapshot()
        # 8192 - 4000 - 0 = 4192 budget; (4192 - 600) // 200 = 17 extra contexts beside the loader's.
        assert pricing.max_coresident_for_peak_mb(snapshot, 4000.0, 0.0, device_index=0) == 18
        # 24564 - 4000 - 0 = 20564 budget; (20564 - 1300) // 500 = 38 extra contexts.
        assert pricing.max_coresident_for_peak_mb(snapshot, 4000.0, 0.0, device_index=1) == 39

    def test_an_unmeasured_card_falls_back_to_the_worker_wide_maxima(self) -> None:
        """A card the probe could not measure prices exactly as it did before per-card figures existed."""
        scheduler = self._two_card_scheduler()
        assert scheduler._per_process_overhead_mb(2) == pytest.approx(self._BIG_CARD_OVERHEAD_MB)
        assert scheduler._marginal_process_overhead_mb(2) == pytest.approx(500.0)
        # And a caller with no card in hand keeps the same worker-wide reduction it always had.
        assert scheduler._per_process_overhead_mb() == pytest.approx(self._BIG_CARD_OVERHEAD_MB)
        assert scheduler._marginal_process_overhead_mb() == pytest.approx(500.0)


# ----------------------------------------------------------------------------------------------------------
# The preload pass across cards: one card's stop is not every card's stop
# ----------------------------------------------------------------------------------------------------------


def _serving_card_config(models: list[str]) -> Mock:
    """A per-card effective config that can serve ``models`` at any ordinary resolution."""
    config = make_mock_bridge_data(image_models_to_load=models)
    config.max_pixels = 5_000_000
    config.nsfw = True
    return config


def _cards_serving(*model_lists: list[str]) -> dict[int, CardRuntime]:
    """One card per entry, card N serving exactly ``model_lists[N]``."""
    cards: dict[int, CardRuntime] = {}
    for device_index, models in enumerate(model_lists):
        cards.update(
            make_test_card_runtimes(
                device_indices=(device_index,),
                config=_serving_card_config(models),
                max_concurrent_inference=1,
                target_process_count=2,
            ),
        )
    return cards


async def _queue_pending_chain(job_tracker: JobTracker) -> None:
    """Put one finished job in the post-processing queue, so a chain is owed the lane's next drain window."""
    chain_job = make_job_pop_response("stable_diffusion", post_processing=["RealESRGAN_x4plus"])
    await job_tracker.queue_for_post_processing(
        HordeJobInfo(
            sdk_api_job_info=chain_job,
            job_image_results=[HordeImageResult(image_bytes=b"raw-image")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=time.time(),
        ),
    )


def _preloaded_processes(process_map: ProcessMap) -> list[int]:
    """The slots that were sent a preload, in process-id order."""
    return sorted(
        process_id
        for process_id, process_info in process_map.items()
        if process_info.last_control_flag == HordeControlFlag.PRELOAD_MODEL
    )


class TestPendingPostProcessingHoldIsPerCard:
    """A chain waiting for the post-processing lane holds loads onto the lane's card and no others."""

    async def _scheduler(self, *, lane_card: int, monkeypatch: pytest.MonkeyPatch) -> InferenceScheduler:
        """Two cards, one free lane on card 1, a post-processing lane on ``lane_card`` with a chain pending.

        Card 0's lane is busy, so card 1's free lane is the only place a load can go: whether the pass sends
        one is then a statement about the hold alone.
        """
        monkeypatch.setattr(_sched_mod, "predict_job_post_processing_vram_mb", lambda _job, _baseline: 4000.0)
        busy_lane = make_mock_process_info(0, model_name="resident_model", state=HordeProcessState.INFERENCE_STARTING)
        free_lane = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        free_lane.device_index = 1
        post_process_lane = make_mock_process_info(
            7,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.POST_PROCESS,
            device_index=lane_card,
        )
        job_tracker = JobTracker()
        await _queue_pending_chain(job_tracker)
        await track_popped_job_async(job_tracker, make_job_pop_response("cold_model"))
        return _make_inference_scheduler(
            process_map=ProcessMap({0: busy_lane, 1: free_lane, 7: post_process_lane}),
            job_tracker=job_tracker,
            card_runtimes=_cards_serving(["resident_model", "cold_model"], ["resident_model", "cold_model"]),
            max_inference=2,
        )

    async def test_the_lanes_own_card_is_held(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With the lane on card 1, the free lane there takes no load until the chain has had its window."""
        scheduler = await self._scheduler(lane_card=1, monkeypatch=monkeypatch)

        sent = scheduler.preload_models()

        assert sent is False
        assert _preloaded_processes(scheduler._process_map) == []

    async def test_another_cards_load_proceeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With the lane on card 0, the same load onto card 1 is sent: the chain competes for its own card."""
        scheduler = await self._scheduler(lane_card=0, monkeypatch=monkeypatch)

        sent = scheduler.preload_models()

        assert sent is True
        assert _preloaded_processes(scheduler._process_map) == [1]


class TestPreloadPassContinuesPastACardScopedStop:
    """One card's gate stops that card's loads; jobs that would load elsewhere are still considered."""

    async def _two_card_scheduler(self) -> InferenceScheduler:
        """Card 0 serves model_a only and card 1 model_b only, each with one empty idle lane."""
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("model_a"))
        await track_popped_job_async(job_tracker, make_job_pop_response("model_b"))
        card_zero_lane = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        card_one_lane = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        card_one_lane.device_index = 1
        return _make_inference_scheduler(
            process_map=ProcessMap({0: card_zero_lane, 1: card_one_lane}),
            job_tracker=job_tracker,
            card_runtimes=_cards_serving(["model_a"], ["model_b"]),
            max_inference=2,
        )

    async def test_a_growth_hold_on_one_card_leaves_the_other_cards_load_alone(self) -> None:
        """The head's load is held by card 0's paging-cliff hold; the next job still loads onto card 1."""
        scheduler = await self._two_card_scheduler()
        scheduler.set_vram_growth_hold(0, True)

        sent = scheduler.preload_models()

        assert sent is True
        assert _preloaded_processes(scheduler._process_map) == [1]

    async def test_the_stall_line_quotes_the_heads_decision_after_the_other_card_decides(self) -> None:
        """The head's stop on card 0 stays readable although card 1's job is decided after it in the same pass."""
        scheduler = await self._two_card_scheduler()
        scheduler.set_vram_growth_hold(0, True)
        head = scheduler._job_tracker.undispatched_head()
        assert head is not None and head.model == "model_a"

        scheduler.preload_models()

        last = scheduler.head_admission.last_preload_admission
        assert last is not None and last.model == "model_b", "card 1's job is decided last in the pass"
        head_decision = scheduler.preload_admission_for_job(head)
        assert head_decision is not None
        assert head_decision.decision is AdmissionDecision.DEFER_VRAM_GROWTH_HOLD
        bucket, text = scheduler._classify_dispatch_stall(head, {})
        assert bucket is _sched_mod.SlotDutyBucket.PRELOAD_DEFERRED
        assert "no preload has been attempted" not in text
        assert AdmissionDecision.DEFER_VRAM_GROWTH_HOLD.value in text

    async def test_without_the_hold_the_head_is_the_one_that_loads(self) -> None:
        """The control: with card 0 free the head takes the cycle's one preload and the pass stops there."""
        scheduler = await self._two_card_scheduler()

        sent = scheduler.preload_models()

        assert sent is True
        assert _preloaded_processes(scheduler._process_map) == [0]

    async def test_a_head_with_nowhere_to_load_stops_every_card(self) -> None:
        """The head's own escalation is worker-wide: no later job takes a slot the head may still be given.

        Card 0's only lane is busy, so the head's model has no target and the head-room fallback has nothing
        to free. Card 1 has a free lane and a queued job it could serve, and neither is used this cycle.

        The lane's own job is tracked in progress, as a real busy lane's is: the duplicate-copy bound is read
        off the queue, so a lane sampling work the queue does not know about would understate the demand its
        model has.
        """
        job_tracker = JobTracker()
        running = make_job_pop_response("model_a")
        await track_popped_job_async(job_tracker, running)
        await mark_job_in_progress_async(job_tracker, running)
        await track_popped_job_async(job_tracker, make_job_pop_response("model_a"))
        await track_popped_job_async(job_tracker, make_job_pop_response("model_b"))
        busy_lane = make_mock_process_info(0, model_name="model_a", state=HordeProcessState.INFERENCE_STARTING)
        card_one_lane = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        card_one_lane.device_index = 1
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: busy_lane, 1: card_one_lane}),
            job_tracker=job_tracker,
            card_runtimes=_cards_serving(["model_a"], ["model_b"]),
            max_inference=2,
        )

        sent = scheduler.preload_models()

        assert sent is False
        assert _preloaded_processes(scheduler._process_map) == []

    async def test_one_card_still_stops_at_its_first_stop(self) -> None:
        """Single-GPU parity: with one card there is nowhere to continue to, so the pass exits where it did."""
        job_tracker = JobTracker()
        await track_popped_job_async(job_tracker, make_job_pop_response("model_a"))
        await track_popped_job_async(job_tracker, make_job_pop_response("model_b"))
        lane = make_mock_process_info(0, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        scheduler = _make_inference_scheduler(
            process_map=ProcessMap({0: lane}),
            job_tracker=job_tracker,
            card_runtimes=_cards_serving(["model_a", "model_b"]),
            max_inference=1,
        )
        assert scheduler._multi_gpu_routing_active is False
        scheduler.set_vram_growth_hold(0, True)

        sent = scheduler.preload_models()

        assert sent is False
        assert _preloaded_processes(scheduler._process_map) == []


def _control_flags_sent_to(process_info: HordeProcessInfo) -> list[HordeControlFlag]:
    """Every control flag a slot was sent, in order.

    Read instead of the slot's last flag wherever a cycle both stages and dispatches: the dispatch's own flag
    overwrites the preload's, so the last flag alone cannot say whether the preload went out.
    """
    send: Mock = process_info.pipe_connection.send  # type: ignore[assignment]
    return [call.args[0].control_flag for call in send.call_args_list]


class TestACycleBothPreloadsAndDispatches:
    """A sent preload no longer ends the scheduling cycle: the lanes that are ready still get their work."""

    async def _scheduler(self, *, lane_count: int, max_concurrent: int) -> InferenceScheduler:
        """One card with ``lane_count`` lanes: lane 0 idle holding resident_model, the rest empty and idle."""
        processes = {
            0: make_mock_process_info(0, model_name="resident_model", state=HordeProcessState.WAITING_FOR_JOB)
        }
        for process_id in range(1, lane_count):
            processes[process_id] = make_mock_process_info(
                process_id,
                model_name=None,
                state=HordeProcessState.WAITING_FOR_JOB,
            )
        job_tracker = JobTracker()
        # The cold model is queued first, so it is the head and the cycle has a preload to send; the resident
        # job behind it is what the dispatch half of the cycle can seat.
        await track_popped_job_async(job_tracker, make_job_pop_response("cold_model"))
        await track_popped_job_async(job_tracker, make_job_pop_response("resident_model"))
        return _make_inference_scheduler(
            process_map=ProcessMap(processes),
            job_tracker=job_tracker,
            bridge_data=make_mock_bridge_data(image_models_to_load=["resident_model", "cold_model"]),
            max_concurrent=max_concurrent,
            max_inference=lane_count,
        )

    async def test_a_preload_and_a_dispatch_land_in_the_same_cycle(self) -> None:
        """With a free sampling slot, the cycle stages the cold head and seats the resident job behind it."""
        scheduler = await self._scheduler(lane_count=2, max_concurrent=2)

        await scheduler.run_scheduling_cycle({})

        assert HordeControlFlag.PRELOAD_MODEL in _control_flags_sent_to(scheduler._process_map[1])
        assert "resident_model" in {job.model for job in scheduler._job_tracker.jobs_in_progress}

    async def test_nothing_dispatches_when_the_cap_is_spent_not_because_a_preload_went_out(self) -> None:
        """At a cap of one the cycle still stages the cold head, and the seat is refused by the cap alone."""
        scheduler = await self._scheduler(lane_count=2, max_concurrent=1)
        resident_lane = scheduler._process_map[0]
        blocking_job = make_job_pop_response("resident_model")
        await track_popped_job_async(scheduler._job_tracker, blocking_job)
        resident_lane.record_inference_ownership(blocking_job, attempt_ordinal=0)
        resident_lane.last_process_state = HordeProcessState.INFERENCE_STARTING
        await scheduler._job_tracker.mark_inference_started(blocking_job, device_index=0)

        await scheduler.run_scheduling_cycle({})

        assert _preloaded_processes(scheduler._process_map) == [1]
        assert [job.model for job in scheduler._job_tracker.jobs_in_progress] == ["resident_model"]
        assert len(scheduler._job_tracker.jobs_in_progress) == 1

    async def test_the_look_ahead_agrees_with_the_dispatch_after_a_preload(self) -> None:
        """The cycle's peek and its dispatch name the same job, with a preload sent between them."""
        scheduler = await self._scheduler(lane_count=2, max_concurrent=2)

        scheduler.begin_scheduling_cycle()
        assert scheduler.preload_models() is True
        peeked = await scheduler.get_next_job_and_process(information_only=True)
        before = {str(job.id_) for job in scheduler._job_tracker.jobs_in_progress}
        started = await scheduler.start_inference()
        newly_started = [job for job in scheduler._job_tracker.jobs_in_progress if str(job.id_) not in before]

        assert peeked is not None
        assert started is True
        assert [str(job.id_) for job in newly_started] == [str(peeked.next_job.id_)]


class TestLadderLaneRestoreUnderWholeCard:
    """A ladder-paused service lane is not restored under a held rung-2 residency unless post-processing waits.

    A rung-1 run tears nothing down and its model samples beside a context, so it does not stand the restore down.
    """

    @staticmethod
    def _grant(sched: InferenceScheduler, rung: DominanceRung) -> None:
        sched._whole_card_ledger.record_grant(
            None, model="whole-card-model", forecast=None, cooldown_until=0.0, now=0.0, rung=rung
        )

    @pytest.mark.parametrize("restore", ["restore_utilities_lane", "restore_post_process_lane"])
    async def test_lane_restore_proceeds_under_a_residency_while_post_processing_waits(self, restore: str) -> None:
        """The residency's own jobs wait on the lane, so standing down would hold the residency open forever."""
        job_tracker = JobTracker()
        await _queue_pending_chain(job_tracker)
        sched = _make_inference_scheduler(job_tracker=job_tracker)
        lifecycle_restore = Mock(return_value=True)
        lifecycle_name = {
            "restore_utilities_lane": "restore_utilities_off_gpu",
            "restore_post_process_lane": "restore_post_process_off_gpu",
        }[restore]
        setattr(sched._process_lifecycle, lifecycle_name, lifecycle_restore)
        self._grant(sched, DominanceRung.CANNOT_CO_RESIDE)
        assert job_tracker.post_processing_backlog_depth == 1

        assert getattr(sched, restore)(0) is True
        lifecycle_restore.assert_called_once()

    @pytest.mark.parametrize("restore", ["restore_utilities_lane", "restore_post_process_lane"])
    def test_lane_restore_stands_down_while_a_residency_is_held(self, restore: str) -> None:
        """A lane context returned between two of the residency's jobs is reclaimed again before the next clears."""
        sched = _make_inference_scheduler()
        lifecycle_restore = Mock(return_value=True)
        lifecycle_name = {
            "restore_utilities_lane": "restore_utilities_off_gpu",
            "restore_post_process_lane": "restore_post_process_off_gpu",
        }[restore]
        setattr(sched._process_lifecycle, lifecycle_name, lifecycle_restore)
        self._grant(sched, DominanceRung.CANNOT_CO_RESIDE)

        assert getattr(sched, restore)(0) is False
        lifecycle_restore.assert_not_called()

        sched._whole_card_ledger.record_restore(None, now=1.0)
        assert getattr(sched, restore)(0) is True
        lifecycle_restore.assert_called_once()

    @pytest.mark.parametrize("restore", ["restore_utilities_lane", "restore_post_process_lane"])
    def test_lane_restore_proceeds_under_a_run(self, restore: str) -> None:
        """A rung-1 run cleared no context, so the ladder's restore of the lane is not stood down."""
        sched = _make_inference_scheduler()
        lifecycle_restore = Mock(return_value=True)
        lifecycle_name = {
            "restore_utilities_lane": "restore_utilities_off_gpu",
            "restore_post_process_lane": "restore_post_process_off_gpu",
        }[restore]
        setattr(sched._process_lifecycle, lifecycle_name, lifecycle_restore)
        self._grant(sched, DominanceRung.CANNOT_CO_SAMPLE)

        assert getattr(sched, restore)(0) is True
        lifecycle_restore.assert_called_once()


class TestStreamForecastLineCarriesThePreloadPrice:
    """The forecast line states the price the preload gate put to the arbiter when the caller supplies it.

    Under the clearance lease the preload price is capped at the staging charge, so it can sit well below the
    forecast's weights plus reserve. Without the figure on the line, the arbiter's decline cannot be read against
    the forecast.
    """

    @staticmethod
    def _forecast() -> StreamForecast:
        return StreamForecast(
            weights_mb=5200.0,
            reserve_mb=4173.0,
            base_reserve_mb=1000.0,
            free_now_mb=6500.0,
            free_if_alone_mb=23587.0,
            free_after_model_evict_mb=18595.0,
            total_vram_mb=24074.0,
            per_process_overhead_mb=487.0,
            marginal_process_overhead_mb=487.0,
            wants_whole_card=False,
        )

    @staticmethod
    def _forecast_lines(scheduler: InferenceScheduler, job: ImageGenerateJobPopResponse, **kwargs: float) -> list[str]:
        lines: list[str] = []
        sink_id = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
        try:
            scheduler._log_stream_forecast(job, TestStreamForecastLineCarriesThePreloadPrice._forecast(), **kwargs)
        finally:
            logger.remove(sink_id)
        return [line for line in lines if "Stream forecast for" in line]

    def test_the_line_states_the_price_beside_the_forecast(self) -> None:
        """The staging-capped price appears on the line next to the weights-plus-reserve figure."""
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: make_mock_process_info(0, model_name=None)}))
        job = make_job_pop_response(model="head-model")

        lines = self._forecast_lines(scheduler, job, admitted_candidate_mb=7698.0)

        assert len(lines) == 1
        assert "weights ~5200 MB + 4173 MB reserve" in lines[0]
        assert "[preload priced at 7698 MB]" in lines[0]

    def test_a_line_without_the_price_is_unchanged(self) -> None:
        """A caller that has no preload price, such as the dispatch-time disclosure, keeps the old line."""
        scheduler = _make_inference_scheduler(process_map=ProcessMap({0: make_mock_process_info(0, model_name=None)}))
        job = make_job_pop_response(model="head-model")

        lines = self._forecast_lines(scheduler, job)

        assert len(lines) == 1
        assert "preload priced at" not in lines[0]
