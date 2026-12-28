"""The clearance admit decision over the scheduling snapshot."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest
from horde_model_reference import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from loguru import logger

from horde_worker_regen.bridge_data.data_model import reGenBridgeData
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.ipc.messages import HordeControlFlag, HordeImageResult, HordeProcessState
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import ClearanceBoundaryReport, HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.resources.resource_budget import (
    predict_job_weight_mb,
    predict_model_weight_mb,
)
from horde_worker_regen.process_management.resources.vram_arbiter import (
    _FIRST_PARTY_TEARDOWN_GRACE_SECONDS,
    ActuatorCommandKind,
    LaneRungGrade,
    VramArbiter,
    VramRequest,
)
from horde_worker_regen.process_management.resources.vram_footprints import (
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    card_total_gb,
    job_class_key,
    plausible_sampling_peak_mb,
    sampling_footprint_key,
)
from horde_worker_regen.process_management.scheduling.admission import clearance as clearance_module
from horde_worker_regen.process_management.scheduling.admission import pricing
from horde_worker_regen.process_management.scheduling.admission.clearance import (
    ClearanceDecision,
    StagedWaiterClock,
    decide_clearance_admit,
    decide_clearance_stage_admit,
    stage_weights_delta_mb,
    staged_attempt_deadline_seconds,
    staged_held_mb,
    staged_materialization_delta_mb,
    staged_sampling_peak_mb,
)
from horde_worker_regen.process_management.scheduling.admission.materialization import head_starved_seconds
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
    ClearanceController,
    ClearanceLeaseProxy,
    GrantState,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import DominanceRung
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler
from horde_worker_regen.process_management.scheduling.workload_flow import DISPATCH_ADMISSION_FLOW
from tests.process_management.conftest import (
    device_wide_reading_provider,
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_model_reference_record,
    make_mock_process_info,
    make_test_card_runtimes,
    make_test_model_metadata,
    make_testable_process_manager,
    mark_job_in_progress_async,
    track_popped_job_async,
)
from tests.process_management.scheduling.test_inference_scheduling import _make_inference_scheduler

_JOB_MODEL = "stable_diffusion"
_JOB_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl
_OTHER_MODEL = "other_checkpoint"
_OTHER_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1


def _two_model_metadata() -> ModelMetadata:
    """Model metadata that knows the job's model and one other, so both have predicted weights."""
    return make_test_model_metadata(
        {
            _JOB_MODEL: make_mock_model_reference_record(_JOB_MODEL, baseline=_JOB_BASELINE),
            _OTHER_MODEL: make_mock_model_reference_record(_OTHER_MODEL, baseline=_OTHER_BASELINE),
        },
    )


async def _staged_waiter(
    *,
    device_free_mb: float,
    budget: bool = True,
    model_metadata: ModelMetadata | None = None,
    card_runtimes: dict[int, CardRuntime] | None = None,
) -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, HordeProcessInfo]:
    """One primed child holding a dispatched job and its encode-only staging reservation."""
    tracker = JobTracker()
    scheduler = _make_inference_scheduler(
        bridge_data=make_mock_bridge_data(
            gpu_sampling_lease_enabled=True,
            enable_vram_budget=budget,
            vram_reserve_mb=2048,
            ram_reserve_mb=4096,
        ),
        job_tracker=tracker,
        device_free_mb=device_free_mb,
        model_metadata=model_metadata,
        card_runtimes=card_runtimes,
    )
    waiter = make_mock_process_info(0, model_name=_JOB_MODEL, state=HordeProcessState.INFERENCE_PRIMED)
    waiter.total_vram_mb = 16000
    waiter.process_reserved_mb = 900
    scheduler._process_map = ProcessMap({0: waiter})
    job = make_job_pop_response(_JOB_MODEL)
    await track_popped_job_async(tracker, job)
    await mark_job_in_progress_async(tracker, job)
    waiter.last_job_referenced = job
    scheduler._record_dispatch_reservation(job, waiter, baseline=None, staging_only=True)  # type: ignore[attr-defined]
    return scheduler, job, waiter


def _report_encode_boundary(
    waiter: HordeProcessInfo,
    job: ImageGenerateJobPopResponse,
    *,
    job_id: str | None = None,
    launch_identifier: int | None = None,
    sampled_at: float | None = None,
) -> None:
    """Record the child's encode boundary report for ``job`` at the lane's current reservation, as the dispatcher does.

    The overrides build a stale report: another job's, another launch's, or one sampled before the ownership.
    """
    waiter.note_clearance_boundary(
        ClearanceBoundaryReport(
            job_id=job_id if job_id is not None else str(job.id_),
            process_launch_identifier=(
                launch_identifier if launch_identifier is not None else waiter.process_launch_identifier
            ),
            reserved_mb=float(waiter.process_reserved_mb) if waiter.process_reserved_mb is not None else None,
            sampled_at=sampled_at if sampled_at is not None else time.time(),
        ),
    )


def _decide(scheduler: InferenceScheduler, process_id: int, *, deferred: bool = False):  # noqa: ANN202
    arbiter = scheduler._ensure_preload_arbiter()  # type: ignore[attr-defined]
    return decide_clearance_admit(scheduler.snapshot(), process_id, arbiter=arbiter, post_processing_deferred=deferred)


async def test_an_unknown_process_is_withheld() -> None:
    """A process id naming no slot is withheld: there is nothing to clear."""
    scheduler, _job, _waiter = await _staged_waiter(device_free_mb=24000.0)
    plan = _decide(scheduler, 7)
    assert plan.decision is ClearanceDecision.NO_PROCESS
    assert plan.grants is False
    assert plan.actuations == ()


async def test_a_child_with_nothing_priceable_is_granted() -> None:
    """A primed child referencing no job is granted rather than wedged on nothing priceable."""
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=24000.0)
    waiter.last_job_referenced = None
    plan = _decide(scheduler, 0)
    assert plan.decision is ClearanceDecision.UNPRICED
    assert plan.grants is True
    assert plan.priced is None


async def test_the_post_processing_mutex_holds_before_pricing() -> None:
    """The co-residency mutex holds the child without pricing, keyed on its job."""
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=24000.0)
    plan = _decide(scheduler, 0, deferred=True)
    assert plan.decision is ClearanceDecision.HOLD_POST_PROCESSING
    assert plan.grants is False
    assert plan.reason == "post_processing_coresidency"
    assert plan.job_id == str(job.id_)
    assert plan.priced is None


async def test_an_inactive_budget_grants_without_pricing() -> None:
    """With the VRAM budget off the child is granted, no verdict taken."""
    scheduler, _job, _waiter = await _staged_waiter(device_free_mb=100.0, budget=False)
    plan = _decide(scheduler, 0)
    assert plan.decision is ClearanceDecision.BUDGET_INACTIVE
    assert plan.grants is True
    assert plan.verdict is None


async def test_an_ample_card_admits_the_staged_peak_net_of_its_own_reservation() -> None:
    """A fitting card admits: the head's request at the staged delta, netting the job's own staging charge."""
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=24000.0)
    plan = _decide(scheduler, 0)
    assert plan.decision is ClearanceDecision.ADMIT
    assert plan.grants is True
    assert plan.priced is not None and plan.verdict is not None
    assert plan.verdict.admits
    assert plan.reason == plan.verdict.disposition.value
    snapshot = scheduler.snapshot()
    job_id = str(job.id_)
    assert plan.candidate_delta_mb == staged_materialization_delta_mb(snapshot, job_id, 0)
    request = plan.priced.request
    assert request.is_head_of_queue is True
    assert request.head_outstanding_mb is None
    own_staging_mb = snapshot.services.reserve_ledger.planned_charge_for_unit(
        DISPATCH_ADMISSION_FLOW, job_id, dict(snapshot.card(None).reserved_by_pid)
    )
    assert own_staging_mb > 0.0
    assert request.own_dispatch_unmaterialized_mb == own_staging_mb


async def test_a_short_card_holds_and_carries_the_verdict_evictions() -> None:
    """A card short of the peak holds, naming the disposition and the evictions the verdict describes."""
    scheduler, _job, _waiter = await _staged_waiter(device_free_mb=100.0)
    plan = _decide(scheduler, 0)
    assert plan.decision is ClearanceDecision.HOLD
    assert plan.grants is False
    assert plan.verdict is not None and not plan.verdict.admits
    assert plan.reason == plan.verdict.disposition.value
    assert plan.actuations == plan.verdict.required_actuations


async def test_the_staged_delta_nets_what_the_child_already_holds() -> None:
    """The staged delta is the gross peak net of the child reservation; an unreported slot is charged gross."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    snapshot = scheduler.snapshot()
    gross = staged_sampling_peak_mb(snapshot, job_id, 0)
    assert gross is not None
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == max(0.0, gross - 900.0)

    waiter.process_reserved_mb = None
    assert staged_materialization_delta_mb(scheduler.snapshot(), job_id, 0) == gross


async def test_own_weights_on_the_slot_are_netted_whole_or_partial() -> None:
    """Weights of the job's own model the slot reports are netted from the uncredited peak, whole or partial.

    Credited whole instead, a partial copy prices as fully loaded, and a whole copy leaves the staged encode set
    charged on top of the activation.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    # A primed lane's job model is resident only under a retention grant (the weights are otherwise in RAM).
    waiter.retained_resident_model = _JOB_MODEL
    snapshot = scheduler.snapshot()
    assert pricing.candidate_weights_resident(snapshot, _JOB_MODEL, 0)
    baseline = snapshot.queue.jobs[job_id].baseline
    weights_mb = predict_job_weight_mb(job, baseline)
    peak_mb = staged_sampling_peak_mb(snapshot, job_id, 0)
    assert weights_mb is not None and weights_mb > 0.0 and peak_mb is not None
    credited_mb = peak_mb - weights_mb

    waiter.process_reserved_mb = int(weights_mb) + 900
    whole = staged_materialization_delta_mb(scheduler.snapshot(), job_id, 0)
    assert whole == max(0.0, peak_mb - (int(weights_mb) + 900))
    assert whole is not None and whole < credited_mb

    partial_copy_mb = int(weights_mb) // 4
    waiter.process_reserved_mb = partial_copy_mb + 900
    partial = staged_materialization_delta_mb(scheduler.snapshot(), job_id, 0)
    assert partial == max(0.0, peak_mb - (partial_copy_mb + 900))
    assert partial is not None and partial > credited_mb


async def test_another_models_weights_on_the_slot_are_not_netted() -> None:
    """Weights another model keeps on the slot stay beside the job, so only the rest of the report is netted."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    waiter.retained_resident_model = _OTHER_MODEL
    other_weights_mb = predict_model_weight_mb(_OTHER_MODEL, str(_OTHER_BASELINE))
    assert other_weights_mb is not None and other_weights_mb > 0.0
    waiter.process_reserved_mb = int(other_weights_mb) + 900
    snapshot = scheduler.snapshot()
    assert _OTHER_MODEL in snapshot.slots[0].resident_weight_models
    assert not pricing.candidate_weights_resident(snapshot, _JOB_MODEL, 0)
    gross = staged_sampling_peak_mb(snapshot, job_id, 0)
    assert gross is not None

    own_holdings_mb = waiter.process_reserved_mb - other_weights_mb
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == max(0.0, gross - own_holdings_mb)


async def test_a_cleared_job_books_what_clearance_priced_and_spends_it_at_its_peak() -> None:
    """The cleared job's reservation is the staged delta against the same report, so it is spent at the peak.

    Booked at the gross peak against a baseline that already holds the staged set, that set stays outstanding
    through the whole sample and is charged against the next waiter.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    snapshot = scheduler.snapshot()
    gross = staged_sampling_peak_mb(snapshot, job_id, 0)
    remaining = staged_materialization_delta_mb(snapshot, job_id, 0)
    assert gross is not None and remaining is not None and remaining == gross - 900.0
    _report_encode_boundary(waiter, job)

    assert scheduler.clearance_admit_process(0) is True

    ledger = scheduler._reserve_ledger  # type: ignore[attr-defined]
    assert ledger.planned_charge_for_unit(DISPATCH_ADMISSION_FLOW, job_id, {0: 900.0}) == remaining
    assert ledger.planned_charge_for_unit(DISPATCH_ADMISSION_FLOW, job_id, {0: gross}) == 0.0


async def test_clearance_presents_what_the_staged_job_already_holds() -> None:
    """The request includes the netted holdings, so the outstanding charge plus them is the job's whole peak.

    Without it the ceiling test reads the netted charge alone, and a job whose whole need exceeds the emptied
    card reads as possible on it.
    """
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=100.0)
    job_id = str(job.id_)
    snapshot = scheduler.snapshot()
    gross = staged_sampling_peak_mb(snapshot, job_id, 0)
    plan = _decide(scheduler, 0)
    assert plan.priced is not None and gross is not None
    request = plan.priced.request
    assert request.candidate_held_mb == staged_held_mb(snapshot, job_id, 0) == 900.0
    assert request.candidate_delta_mb is not None
    assert request.candidate_delta_mb + request.candidate_held_mb == gross


async def test_a_staged_head_is_priced_at_its_weights_and_sampling_reserve_without_its_encoder() -> None:
    """A staged monolithic head's need is its diffusion weights and sampling reserve, below the whole-job price.

    Its child releases the text encoder before the clearance wait and loads the VAE with the decode, so neither is
    on the card through the load and sample the grant opens. The learned whole-job price charges both.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    waiter.process_reserved_mb = None
    job_id = str(job.id_)
    snapshot = scheduler.snapshot()
    baseline = snapshot.queue.jobs[job_id].baseline
    weights_mb = predict_job_weight_mb(job, baseline)
    device_index = snapshot.routing_device_index(snapshot.slots[0])
    reserve_mb = pricing.sampling_reserve_mb(snapshot, job, baseline, device_index=device_index)
    whole_job_mb = pricing.candidate_delta_mb(snapshot, job, baseline, process_id=0, disaggregated=False)
    assert weights_mb is not None and reserve_mb is not None and whole_job_mb is not None

    assert staged_sampling_peak_mb(snapshot, job_id, 0) == weights_mb + reserve_mb
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == weights_mb + reserve_mb
    assert weights_mb + reserve_mb < whole_job_mb


async def test_an_encoder_the_child_still_holds_nets_out_only_up_to_the_held_set_peak() -> None:
    """What a staged child reports holding is netted from its need and never past it.

    A child that kept its encoder reports more than its diffusion weights and reserve, and that memory is already
    outside the measured free reading, so the outstanding charge reaches zero and the presented holdings equal the
    whole need.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    snapshot = scheduler.snapshot()
    peak_mb = staged_sampling_peak_mb(snapshot, job_id, 0)
    weights_mb = predict_job_weight_mb(job, snapshot.queue.jobs[job_id].baseline)
    assert peak_mb is not None and weights_mb is not None and peak_mb > weights_mb
    encoder_mb = 1700

    waiter.process_reserved_mb = encoder_mb
    snapshot = scheduler.snapshot()
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == peak_mb - encoder_mb
    assert staged_held_mb(snapshot, job_id, 0) == encoder_mb

    waiter.process_reserved_mb = int(peak_mb) + encoder_mb
    snapshot = scheduler.snapshot()
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == 0.0
    assert staged_held_mb(snapshot, job_id, 0) == peak_mb


async def test_the_waiter_clock_times_the_probe_and_its_deadline_precedes_the_lease_timeout() -> None:
    """Clearance prices a staged waiter on its own clock, with a probe deadline inside the acquire timeout.

    The deadline is the timeout less the longer of the card's probe delay and its measured load seconds.
    """
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=100.0)
    probe_seconds = float(scheduler.snapshot().config_for(None).measured_load_probe_seconds)
    arbiter = scheduler._ensure_preload_arbiter()  # type: ignore[attr-defined]

    def priced_with(clock: StagedWaiterClock):  # noqa: ANN202
        plan = decide_clearance_admit(
            scheduler.snapshot(), 0, arbiter=arbiter, post_processing_deferred=False, waiter_clock=clock
        )
        assert plan.priced is not None
        return plan.priced.request

    quick_load = priced_with(StagedWaiterClock(starved_seconds=12.0, load_seconds=probe_seconds / 2))
    assert quick_load.starved_seconds == 12.0
    assert quick_load.attempt_deadline_seconds == CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS - probe_seconds
    slow_load = priced_with(StagedWaiterClock(starved_seconds=12.0, load_seconds=probe_seconds + 5.0))
    assert slow_load.attempt_deadline_seconds == CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS - probe_seconds - 5.0
    assert staged_attempt_deadline_seconds(probe_after_seconds=0.0, load_seconds=None) == (
        CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS
    )
    assert _decide(scheduler, 0).priced.request.starved_seconds == 0.0  # type: ignore[union-attr]


def _hold_residency(
    scheduler: InferenceScheduler,
    *,
    model: str = _JOB_MODEL,
    device_index: int | None = None,
    rung: DominanceRung = DominanceRung.CANNOT_CO_RESIDE,
) -> None:
    """Record a held residency for ``model`` on the card, on the rung given."""
    now = scheduler._clock()  # type: ignore[attr-defined]
    scheduler._whole_card_ledger.record_grant(  # type: ignore[attr-defined]
        device_index, model=model, forecast=None, cooldown_until=now + 600.0, now=now, rung=rung
    )


def _staged_request(scheduler: InferenceScheduler, waiter: HordeProcessInfo) -> VramRequest:
    """The request used by clearance to price the waiter's job, timed by the scheduler's clock for it."""
    plan = decide_clearance_admit(
        scheduler.snapshot(),
        waiter.process_id,
        arbiter=scheduler._ensure_preload_arbiter(),  # type: ignore[attr-defined]
        post_processing_deferred=False,
        waiter_clock=scheduler._staged_waiter_clock(waiter, waiter.current_inference_job()),  # type: ignore[attr-defined]
    )
    assert plan.priced is not None
    return plan.priced.request


async def test_a_teardown_residencys_only_process_is_its_sole_holder() -> None:
    """The fact is set for a waiter of the residency's model on its card's only inference process.

    Idle service lanes do not change it, since they do not take inference work.
    """
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=100.0)
    assert _staged_request(scheduler, waiter).sole_residency_holder is False, "no residency is held"
    _hold_residency(scheduler)
    assert _staged_request(scheduler, waiter).sole_residency_holder is True

    safety = make_mock_process_info(
        1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB, process_type=HordeProcessType.SAFETY
    )
    scheduler._process_map = ProcessMap({0: waiter, 1: safety})
    assert _staged_request(scheduler, waiter).sole_residency_holder is True


@pytest.mark.parametrize(
    ("model", "rung"),
    [
        (_OTHER_MODEL, DominanceRung.CANNOT_CO_RESIDE),
        (_JOB_MODEL, DominanceRung.CANNOT_CO_SAMPLE),
    ],
    ids=["another_models_residency", "rung_one_run"],
)
async def test_a_grant_that_is_not_the_waiters_own_teardown_keeps_the_delay(model: str, rung: DominanceRung) -> None:
    """Another model's residency and a rung-1 run (which does not tear down) do not make the waiter a sole holder."""
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=100.0)
    _hold_residency(scheduler, model=model, rung=rung)
    assert _staged_request(scheduler, waiter).sole_residency_holder is False


@pytest.mark.parametrize("sibling_state", [HordeProcessState.WAITING_FOR_JOB, HordeProcessState.PROCESS_ENDING])
async def test_a_sibling_lane_on_the_card_keeps_the_delay(sibling_state: HordeProcessState) -> None:
    """An idle sibling can take work, and an ending one is still returning its memory."""
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=100.0)
    _hold_residency(scheduler)
    sibling = make_mock_process_info(1, model_name=None, state=sibling_state)
    scheduler._process_map = ProcessMap({0: waiter, 1: sibling})
    assert _staged_request(scheduler, waiter).sole_residency_holder is False


async def test_only_the_waiters_own_card_makes_it_the_sole_holder() -> None:
    """On a multi-card worker the residency and the process count are both read on the waiter's card."""
    scheduler, _job, waiter = await _staged_waiter(
        device_free_mb=100.0, card_runtimes=make_test_card_runtimes(device_indices=(0, 1))
    )
    other_card_lane = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
    other_card_lane.device_index = 1
    scheduler._process_map = ProcessMap({0: waiter, 1: other_card_lane})
    _hold_residency(scheduler, device_index=1)
    assert _staged_request(scheduler, waiter).sole_residency_holder is False
    _hold_residency(scheduler, device_index=0)
    assert _staged_request(scheduler, waiter).sole_residency_holder is True


async def test_work_on_the_card_that_can_free_room_keeps_the_delay() -> None:
    """A post-processing chain running beside the sole holder returns its room when it ends, so the probe waits."""
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=100.0)
    _hold_residency(scheduler)
    chain_lane = make_mock_process_info(
        1, model_name=None, state=HordeProcessState.POST_PROCESSING, process_type=HordeProcessType.POST_PROCESS
    )
    scheduler._process_map = ProcessMap({0: waiter, 1: chain_lane})
    assert _staged_request(scheduler, waiter).sole_residency_holder is False


async def test_a_paging_card_keeps_the_delay() -> None:
    """While the driver pages the worker's allocations the sole holder waits the delay, since the paging may end."""
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=100.0)
    _hold_residency(scheduler)
    assert _staged_request(scheduler, waiter).sole_residency_holder is True

    scheduler.note_wddm_paging({waiter.process_id: 512.0}, active=True)
    assert _staged_request(scheduler, waiter).sole_residency_holder is False

    scheduler.note_wddm_paging({}, active=False)
    assert _staged_request(scheduler, waiter).sole_residency_holder is True


async def test_a_rung_applied_for_the_waiter_keeps_the_delay() -> None:
    """A rung whose room has not arrived may still close the shortfall, and a lane rung holds for its episode."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=100.0)
    _hold_residency(scheduler)
    scheduler._note_clearance_rung_applied(job, waiter)  # type: ignore[attr-defined]
    assert _staged_request(scheduler, waiter).sole_residency_holder is False

    scheduler._stop_staged_waiter_clock(job)  # type: ignore[attr-defined]
    assert _staged_request(scheduler, waiter).sole_residency_holder is True
    clock = scheduler._staged_waiter_clock(waiter, job, lane_rung_grade=LaneRungGrade.GRADED)  # type: ignore[attr-defined]
    assert clock.sole_residency_holder is False


async def test_a_safety_process_returning_to_the_card_holds_the_sole_holders_probe() -> None:
    """The probe waits for a safety process starting on the card, whose booked context is still outstanding."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    ample = _decide(scheduler, 0)
    assert ample.candidate_delta_mb is not None and ample.verdict is not None
    short_free_mb = ample.candidate_delta_mb + ample.verdict.measured.noise_buffer_mb - 300.0
    scheduler.set_device_reading_provider(device_wide_reading_provider(lambda _device_index: short_free_mb))
    _hold_residency(scheduler)
    safety = make_mock_process_info(
        1, model_name=None, state=HordeProcessState.PROCESS_STARTING, process_type=HordeProcessType.SAFETY
    )
    scheduler._process_map = ProcessMap({0: waiter, 1: safety})
    scheduler.book_gpu_start(1, 487.0)
    assert _staged_request(scheduler, waiter).sole_residency_holder is True

    assert scheduler.clearance_admit_process(0) is False
    safety.last_process_state = HordeProcessState.WAITING_FOR_JOB
    assert scheduler.clearance_admit_process(0) is True
    assert scheduler._job_tracker.is_measured_attempt_on_device(job, None)  # type: ignore[attr-defined]


async def test_the_sole_holder_is_granted_its_measured_load_on_the_first_pass() -> None:
    """The first clearance pass grants the sole holder and does not write a hold, and a sibling restores the wait."""

    async def first_pass(*, sibling: bool) -> tuple[bool, list[str]]:
        scheduler, _job, waiter = await _staged_waiter(device_free_mb=24000.0)
        ample = _decide(scheduler, 0)
        assert ample.candidate_delta_mb is not None and ample.verdict is not None
        short_free_mb = ample.candidate_delta_mb + ample.verdict.measured.noise_buffer_mb - 300.0
        scheduler.set_device_reading_provider(device_wide_reading_provider(lambda _device_index: short_free_mb))
        _hold_residency(scheduler)
        if sibling:
            idle = make_mock_process_info(1, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
            scheduler._process_map = ProcessMap({0: waiter, 1: idle})
        lines: list[str] = []
        sink_id = logger.add(lambda message: lines.append(str(message)), level="INFO", format="{message}")
        try:
            granted = scheduler.clearance_admit_process(0)
        finally:
            logger.remove(sink_id)
        return granted, [line for line in lines if line.startswith("Clearance held for process")]

    granted, holds = await first_pass(sibling=False)
    assert granted is True
    assert holds == []
    granted, holds = await first_pass(sibling=True)
    assert granted is False
    assert len(holds) == 1


async def test_a_held_lone_waiter_is_timed_until_another_lanes_work_can_help() -> None:
    """Clearance times a lone held waiter and stops the clock while another lane on the card is sampling.

    The stop happens every tick the inputs are built, since a waiter behind another grant is not offered to
    the admission at all.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=100.0)
    now = [1000.0]
    scheduler._clock = lambda: now[0]  # type: ignore[method-assign]

    assert scheduler.clearance_admit_process(0) is False
    now[0] += 7.0
    assert scheduler._staged_waiter_clock(waiter, job).starved_seconds == 7.0  # type: ignore[attr-defined]

    sibling = make_mock_process_info(1, model_name=_OTHER_MODEL, state=HordeProcessState.INFERENCE_STARTING)
    sibling.last_job_referenced = make_job_pop_response(_OTHER_MODEL)
    scheduler._process_map = ProcessMap({0: waiter, 1: sibling})
    scheduler.build_clearance_inputs(device_index=0)
    assert scheduler._staged_waiter_clock(waiter, job).starved_seconds == 0.0  # type: ignore[attr-defined]

    assert scheduler.clearance_admit_process(0) is False
    now[0] += 7.0
    assert scheduler._staged_waiter_clock(waiter, job).starved_seconds == 0.0  # type: ignore[attr-defined]


async def test_a_starved_waiter_beside_a_fresh_preload_is_offered_the_post_processing_lane() -> None:
    """A sibling still busy on a fresh preload is no eviction rung, so a starved waiter reaches the lane rung.

    The eviction actuator skips a busy slot until its preload is parked past the retention horizon. Counted as
    reclaimable regardless, the slot kept the ladder non-empty with a rung that never acted, and the lane rung
    behind it was unreachable for that whole horizon.
    """
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    now = [1000.0]
    scheduler._clock = lambda: now[0]  # type: ignore[method-assign]
    preloading_sibling = make_mock_process_info(1, model_name=_OTHER_MODEL, state=HordeProcessState.PRELOADED_MODEL)
    preloading_sibling.total_vram_mb = 16000
    preloading_sibling.process_reserved_mb = 3200
    preloading_sibling.process_allocated_mb = 3200
    post_process_lane = make_mock_process_info(
        2, model_name=None, state=HordeProcessState.WAITING_FOR_JOB, process_type=HordeProcessType.POST_PROCESS
    )
    post_process_lane.process_reserved_mb = 1500
    post_process_lane.process_allocated_mb = 1500
    # Its models were already unloaded, so the lane's context is all it still holds.
    post_process_lane.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
    scheduler._process_map = ProcessMap({0: waiter, 1: preloading_sibling, 2: post_process_lane})
    scheduler._process_lifecycle.is_post_process_gpu_paused = False  # type: ignore[attr-defined]
    preloading_sibling.last_process_state_started_at = now[0]
    snapshot = scheduler.snapshot()
    assert snapshot.slots[1].is_busy and not snapshot.slots[1].parked_preload

    arbiter = scheduler._ensure_preload_arbiter()  # type: ignore[attr-defined]
    starved = StagedWaiterClock(starved_seconds=_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 1.0, load_seconds=None)
    ample = decide_clearance_admit(snapshot, 0, arbiter=arbiter, post_processing_deferred=False, waiter_clock=starved)
    assert ample.priced is not None and ample.verdict is not None
    candidate_mb = ample.priced.request.candidate_delta_mb
    noise_mb = ample.verdict.measured.noise_buffer_mb
    reservations_mb = ample.verdict.measured.outstanding_reservations_mb
    assert candidate_mb is not None
    # Short by less than the post-processing lane's reservation alone, so pausing it closes the deficit.
    scheduler.set_device_reading_provider(
        device_wide_reading_provider(lambda _device_index: candidate_mb + noise_mb + reservations_mb - 500.0)
    )

    arbiter = scheduler._ensure_preload_arbiter()  # type: ignore[attr-defined]
    plan = decide_clearance_admit(
        scheduler.snapshot(), 0, arbiter=arbiter, post_processing_deferred=False, waiter_clock=starved
    )

    assert plan.decision is ClearanceDecision.HOLD
    assert [command.kind for command in plan.actuations] == [ActuatorCommandKind.PAUSE_POST_PROCESS_LANE]


async def test_a_dispatched_job_is_never_timed_by_the_head_clock() -> None:
    """The head-starvation clock answers nothing for a job in progress, and is released once it is dispatched.

    The preload pass that retimes the head returns early once every pending model is accounted for, so a job
    whose model needed no preload kept the clock it started at pop through dispatch and staging.
    """
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=100.0)
    job_id = str(job.id_)
    head_admission = scheduler.head_admission
    head_admission.track_head_starvation(job_id, work_in_progress=False)
    snapshot = scheduler.snapshot()
    later = replace(snapshot, now=head_admission.starvation_since + 30.0)
    assert head_starved_seconds(later, job_id) == 0.0
    still_pending = replace(
        later,
        queue=replace(later.queue, jobs={job_id: replace(later.queue.jobs[job_id], in_progress=False)}),
    )
    assert head_starved_seconds(still_pending, job_id) == 30.0

    scheduler.reconcile_head_starvation()
    assert head_admission.starvation_job_id is None


async def test_a_request_for_a_card_running_a_job_reads_no_starvation_on_a_multi_card_worker() -> None:
    """The head's clock reads 0.0 for a card that runs a job, and its full age for an idle card.

    On a multi-card worker the clock runs while any card the head may use is idle. The lane rungs and the
    live-context reduction act on the reading, so a request for the busy card must not take the idle card's age.
    """
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=100.0)
    job_id = str(job.id_)
    head_admission = scheduler.head_admission
    head_admission.track_head_starvation(job_id, work_in_progress=False)
    snapshot = scheduler.snapshot()
    pending = replace(
        snapshot,
        now=head_admission.starvation_since + 30.0,
        queue=replace(snapshot.queue, jobs={job_id: replace(snapshot.queue.jobs[job_id], in_progress=False)}),
    )
    busy_slot = next(iter(pending.slots.values()))
    running_job_id = "job-running-on-card-0"
    multi_card = replace(
        pending,
        multi_gpu_routing_active=True,
        slots={
            **pending.slots,
            busy_slot.process_id: replace(busy_slot, device_index=0, current_job_id=running_job_id),
        },
        queue=replace(pending.queue, in_progress=(running_job_id,)),
    )

    assert head_starved_seconds(multi_card, job_id, device_index=0) == 0.0
    assert head_starved_seconds(multi_card, job_id, device_index=1) == 30.0
    assert head_starved_seconds(pending, job_id, device_index=0) == 30.0, (
        "a single-card worker reads the head's age whatever card the request names"
    )


async def test_a_job_awaits_admission_until_its_sample_finishes() -> None:
    """A lane pause's beneficiary reads as waiting until its inference result lands, sampling included.

    The restore evidence must not read the card: the context the pause freed is what makes the card healthy.
    The sample keeps growing after its first step, so a lane restored at that step lands on the same card.
    A warm slot still reports the previous job's ``INFERENCE_COMPLETE`` when the head is dispatched to it.
    """
    job_tracker = JobTracker()
    job = make_job_pop_response("stable_diffusion")
    await track_popped_job_async(job_tracker, job)
    lane = make_mock_process_info(0, model_name="stable_diffusion", state=HordeProcessState.INFERENCE_COMPLETE)
    scheduler = _make_inference_scheduler(process_map=ProcessMap({0: lane}), job_tracker=job_tracker)
    job_id = str(job.id_)

    assert scheduler.job_awaits_admission(job_id) is True

    await mark_job_in_progress_async(job_tracker, job)
    lane.record_inference_ownership(job, attempt_ordinal=1)
    for slot_state in (
        HordeProcessState.INFERENCE_COMPLETE,
        HordeProcessState.PRELOADED_MODEL,
        HordeProcessState.INFERENCE_PRIMED,
        HordeProcessState.INFERENCE_STARTING,
    ):
        lane.last_process_state = slot_state
        assert scheduler.job_awaits_admission(job_id) is True, slot_state

    lane.last_process_state = HordeProcessState.INFERENCE_COMPLETE
    await job_tracker.queue_for_safety(
        HordeJobInfo(
            sdk_api_job_info=job,
            job_image_results=[HordeImageResult(image_bytes=b"raw")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=0.0,
        ),
    )
    assert scheduler.job_awaits_admission(job_id) is False
    assert scheduler.job_awaits_admission("no-such-job") is False


@pytest.mark.parametrize("primed_tick_observed", [True, False], ids=["primed_tick", "first_step_before_tick"])
async def test_a_grant_survives_the_staged_childs_preload_reports(primed_tick_observed: bool) -> None:
    """A cleared child keeps its grant through the preload states it reports and samples priced.

    The parent marks a slot primed at dispatch and the controller clears it there. A child sent its job with a
    preload then reports the preload's states before it primes, and the first step can flip the slot to
    sampling between two controller ticks. A grant retired on those reports leaves the onset reading as an
    unpriced window although the child samples on the permit it was granted.
    """
    scheduler, _job, waiter = await _staged_waiter(device_free_mb=24000.0)
    controller = ClearanceController(device_index=0, slot_cap=1, tail_overlap=False)
    clearance = threading.BoundedSemaphore(1)
    clearance.acquire()
    controller.register(0, ClearanceLeaseProxy(clearance=clearance, done=threading.Semaphore(0)))

    def tick() -> None:
        controller.step(scheduler.build_clearance_inputs(device_index=0), admit_fn=scheduler.clearance_admit_process)

    tick()
    assert controller.grant_state(0) is GrantState.CLEARED

    staged_reports = [
        HordeProcessState.UNLOADED_MODEL_FROM_RAM,
        HordeProcessState.PRELOADING_MODEL,
        HordeProcessState.PRELOADED_MODEL,
    ]
    if primed_tick_observed:
        staged_reports.append(HordeProcessState.INFERENCE_PRIMED)
    for reported_state in staged_reports:
        waiter.last_process_state = reported_state
        waiter.last_process_state_started_at = time.time()
        tick()
        assert controller.grant_state(0) is GrantState.CLEARED, reported_state

    waiter.last_process_state = HordeProcessState.INFERENCE_STARTING
    waiter.last_process_state_started_at = time.time()
    waiter.current_first_step_at = time.time()
    waiter.last_current_step = 3
    waiter.last_total_steps = 20
    tick()

    assert controller.grant_state(0) is GrantState.SAMPLING
    assert controller.unpriced_sampling_windows == 0
    assert controller.grants_issued == 1

    # The completion report clears the first-step stamp while the slot still owns the job until its result
    # lands; the finished sample retires its grant and is never cleared again.
    waiter.last_process_state = HordeProcessState.INFERENCE_COMPLETE
    waiter.last_process_state_started_at = time.time()
    waiter.current_first_step_at = None
    tick()

    assert controller.grant_state(0) is GrantState.IDLE
    assert controller.grants_issued == 1


async def test_a_pinned_disaggregated_sampler_waits_on_clearance_only_from_its_sample_prime() -> None:
    """A sampler pinned to a disaggregated job is not a clearance waiter during the encode, only once it primes.

    The pin binds the sampler at admission, before the encode runs on another lane, so the slot owns the job
    while it sits idle. A grant issued then would hold a clearance slot through the whole encode.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    waiter.record_inference_ownership(job, attempt_ordinal=1, disaggregated=True)
    ownership = waiter.inference_ownership
    assert ownership is not None

    def staged_waiter_ids() -> list[int]:
        return [staged.process_id for staged in scheduler.build_clearance_inputs(device_index=0).staged_waiters]

    waiter.last_process_state = HordeProcessState.WAITING_FOR_JOB
    waiter.last_process_state_started_at = ownership.recorded_at + 1.0
    assert waiter.is_staged_short_of_sampling() is False
    assert staged_waiter_ids() == [], "a pinned sampler is not a waiter while its encode runs elsewhere"

    waiter.last_process_state = HordeProcessState.INFERENCE_PRIMED
    waiter.last_process_state_started_at = ownership.recorded_at + 2.0
    assert waiter.is_staged_short_of_sampling() is True
    assert staged_waiter_ids() == [0], "the sample stage's prime makes the pinned sampler a waiter"


async def test_a_sampler_rebound_inside_its_result_tick_is_cleared_for_its_next_job() -> None:
    """A pinned sampler re-bound while still reporting its previous job's denoise loop is granted its next job.

    The staged-ahead handoff binds the next job to the sampler in the tick that releases the previous job's
    pin, before the child's idle report lands. The slot still reports ``INFERENCE_STARTING`` with the previous
    job's step progress. Read as the new job sampling, the controller flags an unpriced window and records a
    sampling grant for the new job, so the child's real clearance wait (its prime, moments later) is never
    cleared and it samples only after its acquire timeout. The slot is in neither population until a report
    postdates the new ownership; its prime then makes it a waiter that is cleared.
    """
    scheduler, _previous_job, waiter = await _staged_waiter(device_free_mb=24000.0)
    controller = ClearanceController(device_index=0, slot_cap=1, tail_overlap=False)
    clearance = threading.BoundedSemaphore(1)
    clearance.acquire()
    controller.register(0, ClearanceLeaseProxy(clearance=clearance, done=threading.Semaphore(0)))

    def tick() -> None:
        controller.step(scheduler.build_clearance_inputs(device_index=0), admit_fn=scheduler.clearance_admit_process)

    # The previous job was cleared, took its permit, and sampled to its last step.
    tick()
    assert controller.grant_state(0) is GrantState.CLEARED
    assert clearance.acquire(blocking=False)
    waiter.last_process_state = HordeProcessState.INFERENCE_STARTING
    previous_sampling_reported_at = time.time()
    waiter.last_process_state_started_at = previous_sampling_reported_at
    waiter.current_first_step_at = previous_sampling_reported_at
    waiter.last_current_step = 20
    waiter.last_total_steps = 20
    tick()
    assert controller.grant_state(0) is GrantState.SAMPLING

    # Its pin is released and the next job is bound to the slot in the same tick, ahead of any child report.
    next_job = make_job_pop_response(_JOB_MODEL)
    await track_popped_job_async(scheduler._job_tracker, next_job)  # type: ignore[attr-defined]
    await mark_job_in_progress_async(scheduler._job_tracker, next_job)  # type: ignore[attr-defined]
    waiter.last_job_referenced = next_job
    waiter.record_inference_ownership(next_job, attempt_ordinal=1, disaggregated=True)
    assert waiter.inference_ownership is not None
    # The rebind follows the previous job's last report by a tick; the clock may not separate them here.
    waiter.inference_ownership = replace(waiter.inference_ownership, recorded_at=previous_sampling_reported_at + 1.0)
    ownership = waiter.inference_ownership
    assert waiter.is_sampling_owned_job() is False
    assert waiter.is_staged_short_of_sampling() is False

    inputs = scheduler.build_clearance_inputs(device_index=0)
    assert inputs.staged_waiters == ()
    assert inputs.active_grants == ()
    tick()
    assert controller.unpriced_sampling_windows == 0
    assert controller.grant_state(0) is GrantState.IDLE, "the previous job's grant retires with its pin"

    # The child's trailing reports land: idle for the previous job, then primed for the next.
    waiter.last_process_state = HordeProcessState.WAITING_FOR_JOB
    waiter.last_process_state_started_at = ownership.recorded_at + 0.1
    tick()
    assert controller.grant_state(0) is GrantState.IDLE
    waiter.last_process_state = HordeProcessState.INFERENCE_PRIMED
    waiter.last_process_state_started_at = ownership.recorded_at + 0.2
    tick()
    assert controller.grant_state(0) is GrantState.CLEARED, "the prime is a real wait and is cleared"
    assert controller.unpriced_sampling_windows == 0
    assert controller.grants_issued == 2

    waiter.last_process_state = HordeProcessState.INFERENCE_STARTING
    waiter.last_process_state_started_at = ownership.recorded_at + 0.3
    waiter.current_first_step_at = time.time()
    waiter.last_current_step = 1
    tick()
    assert waiter.is_sampling_owned_job() is True
    assert controller.grant_state(0) is GrantState.SAMPLING
    assert controller.unpriced_sampling_windows == 0


async def _refused_past_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    wddm_paging_active: bool,
    model_crashed_a_child_natively: bool,
) -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, HordeProcessInfo, Mock]:
    """A staged waiter the arbiter still DENYs past its attempt deadline, with nothing to reclaim or wait for.

    Returns the scheduler, the staged job, the waiter, and the stand-in for the lane replacement.
    """
    from horde_worker_regen.process_management.resources.vram_arbiter import VramDisposition
    from horde_worker_regen.process_management.scheduling import inference_scheduler as scheduler_module

    scheduler, job, waiter = await _staged_waiter(device_free_mb=100.0)
    real_plan = _decide(scheduler, 0)
    assert real_plan.verdict is not None and real_plan.priced is not None
    # Refused, and waiting past the deadline the one real load was bounded by.
    starved_request = replace(
        real_plan.priced.request,
        starved_seconds=50.0,
        lease_wait_seconds=50.0,
        attempt_deadline_seconds=40.0,
        wddm_paging_active=wddm_paging_active,
    )
    denied = replace(
        real_plan,
        verdict=replace(real_plan.verdict, disposition=VramDisposition.DENY),
        priced=replace(real_plan.priced, request=starved_request),
    )
    monkeypatch.setattr(scheduler_module, "decide_clearance_admit", lambda *args, **kwargs: denied)
    scheduler._actuate_materialization_verdict = Mock(return_value=())  # type: ignore[method-assign]
    scheduler._waiting_can_help_staged_waiter = Mock(return_value=False)  # type: ignore[method-assign]
    scheduler._process_lifecycle.model_has_crashed_a_child_natively = Mock(  # type: ignore[method-assign]
        return_value=model_crashed_a_child_natively,
    )
    replaced = Mock()
    scheduler._process_lifecycle._replace_inference_process = replaced  # type: ignore[method-assign]
    return scheduler, job, waiter, replaced


async def test_a_terminal_refusal_faults_the_staged_job_and_replaces_the_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    """A DENY past the deadline on a paging card ends the wait, not the lease timeout.

    While the driver pages the worker's allocations, the child's unpriced sample at its lease-acquire timeout
    fails natively instead of degrading. The job is faulted for reissue and the lane replaced deliberately.
    """
    scheduler, _job, waiter, replaced = await _refused_past_its_deadline(
        monkeypatch,
        wddm_paging_active=True,
        model_crashed_a_child_natively=False,
    )

    assert scheduler.clearance_admit_process(0) is False

    replaced.assert_called_once()
    assert replaced.call_args.args[0] is waiter
    assert replaced.call_args.kwargs["intentional_reason"]
    assert replaced.call_args.kwargs["resource_fault_reason"]


async def test_a_refusal_past_the_deadline_without_crash_evidence_keeps_the_waiter_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without paging or a prior native crash of the model, a refusal past the deadline stays a hold.

    Clearance prices the whole weights, and ComfyUI can serve a checkpoint it loads partially, so the child's
    sample at its lease-acquire timeout is the job's remaining path to success.
    """
    scheduler, job, _waiter, replaced = await _refused_past_its_deadline(
        monkeypatch,
        wddm_paging_active=False,
        model_crashed_a_child_natively=False,
    )

    assert scheduler.clearance_admit_process(0) is False

    replaced.assert_not_called()
    assert str(job.id_) in scheduler._clearance_starved_since, "the waiter is held, its starvation recorded"


async def test_a_prior_native_crash_of_the_jobs_model_makes_the_refusal_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that has crashed an inference child natively this session makes a refusal past the deadline final.

    Its unpriced sample is known to end in a native crash, which is never classified as a resource failure.
    """
    scheduler, job, waiter, replaced = await _refused_past_its_deadline(
        monkeypatch,
        wddm_paging_active=False,
        model_crashed_a_child_natively=True,
    )

    assert scheduler.clearance_admit_process(0) is False

    scheduler._process_lifecycle.model_has_crashed_a_child_natively.assert_called_with(job.model)
    replaced.assert_called_once()
    assert replaced.call_args.args[0] is waiter
    assert replaced.call_args.kwargs["resource_fault_reason"]


_SIBLING_HOLDS_MB = 554
"""What a light staged sibling holds on the card once its encode is done: far below the staging charge."""

_UNKNOWN_FAMILY_STAGING_MB = pricing.staging_charge_mb(None)
"""The staging charge of a sibling whose model the default metadata has no record for: the floor figure."""

_FLUX_SIBLING_MODEL = "flux_sibling_checkpoint"
_FLUX_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.flux_1


async def _head_beside_staged_sibling(
    *, device_free_mb: float, sibling_model: str = _JOB_MODEL, model_metadata: ModelMetadata | None = None
) -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, ImageGenerateJobPopResponse, HordeProcessInfo]:
    """The clearance head on process 0 and, behind it in slot order, a primed sibling on process 1.

    The sibling's staging charge is booked against the reading it already shows, so the whole charge stands
    outstanding whatever its encode turns out to hold.
    """
    scheduler, job, _head = await _staged_waiter(device_free_mb=device_free_mb, model_metadata=model_metadata)
    sibling = make_mock_process_info(1, model_name=sibling_model, state=HordeProcessState.INFERENCE_PRIMED)
    sibling.total_vram_mb = 16000
    sibling.process_reserved_mb = _SIBLING_HOLDS_MB
    scheduler._process_map[1] = sibling
    sibling_job = make_job_pop_response(sibling_model)
    await track_popped_job_async(scheduler._job_tracker, sibling_job)  # type: ignore[attr-defined]
    await mark_job_in_progress_async(scheduler._job_tracker, sibling_job)  # type: ignore[attr-defined]
    sibling.last_job_referenced = sibling_job
    sibling_baseline = scheduler._model_metadata.get_baseline(sibling_model)  # type: ignore[attr-defined]
    scheduler._record_dispatch_reservation(sibling_job, sibling, baseline=sibling_baseline, staging_only=True)  # type: ignore[attr-defined]
    return scheduler, job, sibling_job, sibling


async def _free_that_fits_the_head_only_without_the_sibling_charge() -> float:
    """A device-free reading the head fits within by less than the staging charge.

    Read off the head priced alone, so the figure follows the head's own price and the card's noise buffer.
    """
    scheduler, _job, _waiter = await _staged_waiter(device_free_mb=24000.0)
    plan = _decide(scheduler, 0)
    assert plan.verdict is not None and plan.candidate_delta_mb is not None
    noise_mb = plan.verdict.measured.noise_buffer_mb
    assert noise_mb is not None
    margin_mb = _UNKNOWN_FAMILY_STAGING_MB / 2
    return plan.candidate_delta_mb + noise_mb + margin_mb


async def test_a_head_beside_a_sibling_waiting_on_clearance_is_not_charged_its_staging() -> None:
    """A sibling that has entered its clearance wait is charged nothing beyond what the card already shows.

    Its encode is done, so everything it holds is inside the device-free reading. Charged the staging charge
    as well, the head reads short by room the card already has and waits on lane reclaim that cannot help.
    """
    device_free_mb = await _free_that_fits_the_head_only_without_the_sibling_charge()
    scheduler, _job, sibling_job, sibling = await _head_beside_staged_sibling(device_free_mb=device_free_mb)
    sibling.note_clearance_wait_entered(time.time())
    snapshot = scheduler.snapshot()
    outstanding_mb = snapshot.services.reserve_ledger.planned_charge_for_unit(
        DISPATCH_ADMISSION_FLOW, str(sibling_job.id_), dict(snapshot.card(None).reserved_by_pid)
    )
    assert outstanding_mb == _UNKNOWN_FAMILY_STAGING_MB

    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.sibling_staging_relief_mb == outstanding_mb
    assert plan.verdict.measured.outstanding_reservations_mb == 0.0
    assert plan.decision is ClearanceDecision.ADMIT


async def test_a_head_beside_a_sibling_still_encoding_keeps_the_staging_charge_less_its_holding() -> None:
    """A sibling whose encode is not done stays charged the staging charge less what it already holds."""
    device_free_mb = await _free_that_fits_the_head_only_without_the_sibling_charge()
    scheduler, _job, _sibling_job, _sibling = await _head_beside_staged_sibling(device_free_mb=device_free_mb)

    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.sibling_staging_relief_mb == _SIBLING_HOLDS_MB
    assert plan.verdict.measured.outstanding_reservations_mb == _UNKNOWN_FAMILY_STAGING_MB - _SIBLING_HOLDS_MB
    assert plan.decision is ClearanceDecision.HOLD


async def test_a_staged_flux_sibling_still_encoding_is_charged_its_familys_staging_less_its_holding() -> None:
    """A staged Flux sibling still to allocate is charged the Flux staging figure, not the SDXL floor.

    Its encode holds the Flux text encoder, so what it can still allocate is the Flux figure less what it holds.
    Charged the SDXL figure, the head would be granted room the sibling's encode then fills.
    """
    flux_staging_mb = pricing.staging_charge_mb(_FLUX_BASELINE)
    assert flux_staging_mb > pricing.staging_charge_mb(_JOB_BASELINE)
    metadata = make_test_model_metadata(
        {
            _JOB_MODEL: make_mock_model_reference_record(_JOB_MODEL, baseline=_JOB_BASELINE),
            _FLUX_SIBLING_MODEL: make_mock_model_reference_record(_FLUX_SIBLING_MODEL, baseline=_FLUX_BASELINE),
        },
    )
    scheduler, _job, _sibling_job, _sibling = await _head_beside_staged_sibling(
        device_free_mb=24000.0,
        sibling_model=_FLUX_SIBLING_MODEL,
        model_metadata=metadata,
    )

    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.sibling_staging_relief_mb == _SIBLING_HOLDS_MB
    assert plan.verdict.measured.outstanding_reservations_mb == flux_staging_mb - _SIBLING_HOLDS_MB


async def test_a_wait_entry_older_than_the_siblings_dispatch_is_no_evidence_its_encode_is_done() -> None:
    """A wait entry stamped before the sibling took its job belongs to an earlier job and earns no relief."""
    device_free_mb = await _free_that_fits_the_head_only_without_the_sibling_charge()
    scheduler, _job, _sibling_job, sibling = await _head_beside_staged_sibling(device_free_mb=device_free_mb)
    ownership = sibling.inference_ownership
    assert ownership is not None
    sibling.note_clearance_wait_entered(ownership.recorded_at - 1.0)

    plan = _decide(scheduler, 0)

    assert plan.priced is not None
    assert plan.priced.request.sibling_staging_relief_mb == _SIBLING_HOLDS_MB
    assert plan.decision is ClearanceDecision.HOLD


async def test_a_cleared_sibling_keeps_its_whole_charge() -> None:
    """A sibling already granted clearance is about to load its weights, so nothing it is charged is waived."""
    device_free_mb = await _free_that_fits_the_head_only_without_the_sibling_charge()
    scheduler, _job, sibling_job, sibling = await _head_beside_staged_sibling(device_free_mb=device_free_mb)
    sibling.note_clearance_wait_entered(time.time())
    scheduler._dispatch_holds.note_clearance_granted(str(sibling_job.id_))  # type: ignore[attr-defined]

    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.sibling_staging_relief_mb == 0.0
    assert plan.verdict.measured.outstanding_reservations_mb == _UNKNOWN_FAMILY_STAGING_MB
    assert plan.decision is ClearanceDecision.HOLD


async def test_a_sampling_sibling_keeps_its_whole_charge() -> None:
    """A sibling past its staging (sampling, here unpriced after its acquire timed out) is not a staged waiter."""
    device_free_mb = await _free_that_fits_the_head_only_without_the_sibling_charge()
    scheduler, _job, _sibling_job, sibling = await _head_beside_staged_sibling(device_free_mb=device_free_mb)
    sibling.note_clearance_wait_entered(time.time())
    sibling.last_process_state = HordeProcessState.INFERENCE_STARTING
    sibling.last_process_state_started_at = time.time()

    plan = _decide(scheduler, 0)

    assert plan.priced is not None
    assert plan.priced.request.sibling_staging_relief_mb == 0.0
    assert plan.decision is ClearanceDecision.HOLD


async def test_a_grant_is_recorded_for_the_cleared_job() -> None:
    """The scheduler records each job it grants clearance, which is what keeps a cleared sibling charged."""
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=24000.0)

    assert scheduler.clearance_admit_process(0) is True

    assert str(job.id_) in scheduler.snapshot().ledgers.dispatch_holds.clearance_granted_ids


_KREA2_MODEL = "Krea2-Turbo_fp8"
_KREA2_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.krea2_turbo
_KREA2_SHAPE = (768, 1344)
_SIXTEEN_GB_MB = 16384
_KREA2_DEVICE_FREE_MB = 13000.0
"""What a converged 16 GB card reads free with the staged child's context and encode set on it."""


async def _krea2_staged_waiter(
    *, with_lora: bool = False, paging: bool = False
) -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, HordeProcessInfo]:
    """One primed child on a 16 GB card holding a staged Krea2 job whose one real load on the card is spent.

    The job's whole sampling peak sits above the card's achievable ceiling, and a spent attempt leaves the
    ceiling trigger nothing to offer, so the full price alone refuses it.
    """
    from horde_sdk.ai_horde_api.apimodels import LorasPayloadEntry

    tracker = JobTracker()
    scheduler = _make_inference_scheduler(
        bridge_data=make_mock_bridge_data(
            gpu_sampling_lease_enabled=True,
            enable_vram_budget=True,
            vram_reserve_mb=2048,
            ram_reserve_mb=4096,
        ),
        job_tracker=tracker,
        device_free_mb=_KREA2_DEVICE_FREE_MB,
        model_metadata=make_test_model_metadata(
            {_KREA2_MODEL: make_mock_model_reference_record(_KREA2_MODEL, baseline=_KREA2_BASELINE)},
        ),
    )
    waiter = make_mock_process_info(0, model_name=_KREA2_MODEL, state=HordeProcessState.INFERENCE_PRIMED)
    waiter.total_vram_mb = _SIXTEEN_GB_MB
    waiter.process_reserved_mb = 900
    scheduler._process_map = ProcessMap({0: waiter})
    width, height = _KREA2_SHAPE
    loras = [LorasPayloadEntry(name="some_lora", model=1.0, clip=1.0)] if with_lora else None
    job = make_job_pop_response(_KREA2_MODEL, width=width, height=height, loras=loras)
    await track_popped_job_async(tracker, job)
    await mark_job_in_progress_async(tracker, job)
    assert job.id_ is not None
    tracked = tracker.get_tracked_job(job.id_)
    assert tracked is not None
    # A single-card worker scopes the card as None. The retry's earlier attempt ran there.
    tracked.measured_attempted_device_indices.add(None)
    waiter.last_job_referenced = job
    scheduler._record_dispatch_reservation(job, waiter, baseline=None, staging_only=True)  # type: ignore[attr-defined]
    if paging:
        scheduler.note_wddm_paging({100001: 512.0}, active=True)
    return scheduler, job, waiter


def _expected_seat_mb(
    scheduler: InferenceScheduler, job: ImageGenerateJobPopResponse, weight_fraction: float
) -> float:
    """The seat the pricing owners describe: a share of the weights plus the larger non-weight charge."""
    from horde_worker_regen.process_management.resources.resource_budget import effective_inference_reserve_mb

    snapshot = scheduler.snapshot()
    weights_mb = predict_job_weight_mb(job, str(_KREA2_BASELINE))
    activation_mb = pricing.partial_seat_activation_mb(snapshot, job, str(_KREA2_BASELINE), device_index=None)
    assert weights_mb is not None and activation_mb is not None
    return weight_fraction * weights_mb + max(activation_mb, effective_inference_reserve_mb(_SIXTEEN_GB_MB, 0.0))


async def test_an_extra_large_job_over_the_ceiling_is_admitted_at_its_partial_load_seat() -> None:
    """A Krea2 job without LoRAs on a converged 16 GB card is granted at its seat, which the full price refuses.

    The full sampling peak exceeds what the emptied card offers, and with its one real load spent the job has
    no other priced way onto the card. ComfyUI serves it by loading the weights partially, so clearance
    prices that seat: half the weights without a measured upload rate, plus the larger of the activation and
    ComfyUI's inference reserve.
    """
    scheduler, job, _waiter = await _krea2_staged_waiter()
    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    request = plan.priced.request
    assert request.partial_seat_mb == pytest.approx(
        _expected_seat_mb(scheduler, job, pricing.PARTIAL_SEAT_FALLBACK_WEIGHT_FRACTION),
    )
    assert plan.decision is ClearanceDecision.ADMIT
    assert plan.verdict.partial_seat is True
    assert plan.verdict.measured_attempt is False


def _add_idle_siblings_holding_host_ram_checkpoints(scheduler: InferenceScheduler) -> None:
    """Two idle lanes that last unloaded their SDXL checkpoints from VRAM and keep them only in host RAM."""
    from horde_worker_regen.process_management.ipc.messages import HeldComponentSnapshot

    for process_id in (1, 2):
        sibling = make_mock_process_info(process_id, model_name=f"sdxl-{process_id}")
        sibling.total_vram_mb = _SIXTEEN_GB_MB
        sibling.process_reserved_mb = 60
        sibling.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        sibling.held_components = [
            HeldComponentSnapshot(kind="checkpoint", identity=f"sdxl-{process_id}", approx_ram_mb=6800.0),
        ]
        scheduler._process_map[process_id] = sibling


async def test_idle_siblings_holding_host_ram_checkpoints_do_not_hold_off_the_seat() -> None:
    """Checkpoints parked in host RAM return no VRAM, so the card still reads converged-empty for the seat.

    This row encodes the failure in which every idle lane holding a component cache entry counted as card tenancy
    the head could still reclaim, so the seat was refused on a card whose idle lanes held nothing on the device, and
    the child waited out its lease-acquire timeout to make the same partial load unpriced.
    """
    scheduler, _job, _waiter = await _krea2_staged_waiter()
    _add_idle_siblings_holding_host_ram_checkpoints(scheduler)

    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.has_reclaimable_idle_tenancy is False
    assert plan.decision is ClearanceDecision.ADMIT
    assert plan.verdict.partial_seat is True


async def test_counting_host_ram_checkpoints_as_tenancy_refuses_the_seat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defect reinjection: with host-RAM components counted as card tenancy, the same waiter is held."""

    def ram_counting_tenancy(snapshot, head_model, target_process_id, *, device_index):  # noqa: ANN001, ANN202
        for slot in pricing.card_slots(snapshot, device_index):
            if slot.process_type is not HordeProcessType.INFERENCE or slot.process_id == target_process_id:
                continue
            if head_model is not None and slot.model == head_model:
                continue
            if slot.held_component_count > 0 or slot.parked_preload:
                return True
        return False

    monkeypatch.setattr(pricing, "has_reclaimable_idle_tenancy", ram_counting_tenancy)
    scheduler, _job, _waiter = await _krea2_staged_waiter()
    _add_idle_siblings_holding_host_ram_checkpoints(scheduler)

    plan = _decide(scheduler, 0)

    assert plan.verdict is not None
    assert plan.decision is ClearanceDecision.HOLD
    assert plan.verdict.partial_seat is False


async def test_a_seat_admit_books_no_more_than_the_room_the_child_was_granted() -> None:
    """The cleared job is booked the room it may load into, which decays to nothing once it reaches its peak.

    Booked at the full outstanding charge, the part above the granted room would stay outstanding through the
    whole sample, because the child only grows into what it was given.
    """
    scheduler, job, waiter = await _krea2_staged_waiter()
    plan = _decide(scheduler, 0)
    assert plan.verdict is not None and plan.verdict.partial_seat is True
    available_mb = plan.verdict.measured.available_mb
    assert available_mb is not None and plan.candidate_delta_mb is not None
    assert available_mb < plan.candidate_delta_mb
    assert plan.booking_mb == pytest.approx(available_mb)
    assert plan.booking is not None
    assert plan.booking.booking_mb_at(waiter.process_reserved_mb) == pytest.approx(available_mb)
    _report_encode_boundary(waiter, job)

    assert scheduler.clearance_admit_process(0) is True

    ledger = scheduler._reserve_ledger  # type: ignore[attr-defined]
    assert ledger.planned_charge_for_unit(DISPATCH_ADMISSION_FLOW, str(job.id_), {0: 900.0}) == pytest.approx(
        available_mb,
    )


async def test_a_lora_job_keeps_the_full_price() -> None:
    """A LoRA job is never seated partially, since its patch temporaries crash a child natively in that regime."""
    scheduler, _job, _waiter = await _krea2_staged_waiter(with_lora=True)
    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.partial_seat_mb is None
    assert plan.decision is ClearanceDecision.HOLD
    assert plan.verdict.partial_seat is False


async def test_a_paging_card_keeps_the_full_price() -> None:
    """A card whose driver is paging the worker's allocations never seats a job partially."""
    scheduler, _job, _waiter = await _krea2_staged_waiter(paging=True)
    plan = _decide(scheduler, 0)

    assert plan.priced is not None and plan.verdict is not None
    assert plan.priced.request.partial_seat_mb is None
    assert plan.decision is ClearanceDecision.HOLD
    assert plan.verdict.partial_seat is False


def _expected_sampling_reserve_mb(scheduler: InferenceScheduler, job: ImageGenerateJobPopResponse) -> float:
    """The seat's non-weight term, the larger of the job's activation and ComfyUI's inference reserve."""
    from horde_worker_regen.process_management.resources.resource_budget import effective_inference_reserve_mb

    activation_mb = pricing.partial_seat_activation_mb(
        scheduler.snapshot(), job, str(_KREA2_BASELINE), device_index=None
    )
    assert activation_mb is not None
    return max(activation_mb, effective_inference_reserve_mb(_SIXTEEN_GB_MB, 0.0))


async def test_the_sampling_reserve_is_the_seats_non_weight_term() -> None:
    """The figure a grant carries is the term the seat adds to its share of the weights, priced once."""
    scheduler, job, waiter = await _krea2_staged_waiter()
    snapshot = scheduler.snapshot()
    baseline = str(_KREA2_BASELINE)
    weights_mb = predict_job_weight_mb(job, baseline)
    assert weights_mb is not None

    reserve_mb = pricing.sampling_reserve_mb(snapshot, job, baseline, device_index=waiter.device_index)
    seat_mb = pricing.partial_seat_mb(snapshot, job, baseline, device_index=waiter.device_index, weight_fraction=0.5)

    assert reserve_mb == pytest.approx(_expected_sampling_reserve_mb(scheduler, job))
    assert seat_mb == pytest.approx(0.5 * weights_mb + reserve_mb)


async def test_a_job_without_a_seat_still_carries_its_sampling_reserve() -> None:
    """A LoRA job has no partial-load seat, yet its window is priced with the same non-weight term."""
    scheduler, job, waiter = await _krea2_staged_waiter(with_lora=True)
    snapshot = scheduler.snapshot()
    baseline = str(_KREA2_BASELINE)

    assert (
        pricing.partial_seat_mb(snapshot, job, baseline, device_index=waiter.device_index, weight_fraction=0.5) is None
    )
    assert pricing.sampling_reserve_mb(snapshot, job, baseline, device_index=waiter.device_index) == pytest.approx(
        _expected_sampling_reserve_mb(scheduler, job),
    )


async def test_the_clearance_waiter_carries_its_jobs_sampling_reserve() -> None:
    """The staged child's waiter row includes the reserve its grants will write."""
    scheduler, job, waiter = await _krea2_staged_waiter()
    waiter.record_inference_ownership(job, attempt_ordinal=1)

    inputs = scheduler.build_clearance_inputs(device_index=waiter.device_index)

    assert [row.process_id for row in inputs.staged_waiters] == [0]
    assert inputs.staged_waiters[0].sampling_reserve_mb == pytest.approx(_expected_sampling_reserve_mb(scheduler, job))


_CARD_SIZED_ACTIVATION_MB = 16000.0
"""An activation reading that once raised the key's watermark to nearly the whole card."""


def _seed_activation_window(
    scheduler: InferenceScheduler, job: ImageGenerateJobPopResponse, readings_mb: list[float]
) -> tuple[LearnedFootprintStore, FootprintKey, FootprintKey]:
    """Give the scheduler a store whose activation keys for ``job`` have seen ``readings_mb``, oldest first."""
    store = LearnedFootprintStore()
    key = sampling_footprint_key(
        job,
        str(_KREA2_BASELINE),
        stage=FootprintStage.SAMPLE_ACTIVATION,
        card_total_gb=card_total_gb(_SIXTEEN_GB_MB),
    )
    assert key is not None
    class_key = job_class_key(key, job)
    for reading_mb in readings_mb:
        store.observe_job_peak(key, class_key, reading_mb)
    scheduler.set_footprint_store(store)
    return store, key, class_key


async def test_the_activation_prices_from_the_measured_window_not_the_watermark() -> None:
    """A card-sized reading keeps the watermark near the whole card, yet the window of 1 to 3 GB jobs sets the reserve.

    The grant includes the reserve as room the child's load leaves free, so pricing it at the watermark would
    force every later load of the key to be partial. The store clamps the reading to its key's card on attach.
    """
    scheduler, job, waiter = await _krea2_staged_waiter()
    window_mb = [1000.0 + 100.0 * index for index in range(20)]
    store, key, class_key = _seed_activation_window(scheduler, job, [_CARD_SIZED_ACTIVATION_MB, *window_mb])
    snapshot = scheduler.snapshot()
    baseline = str(_KREA2_BASELINE)
    observation = store.get_observation(class_key)
    card_bound_mb = plausible_sampling_peak_mb(class_key, class_key.card_total_gb * 1024.0)
    assert card_bound_mb is not None
    assert observation is not None
    assert observation.watermark_mb == pytest.approx(min(_CARD_SIZED_ACTIVATION_MB, card_bound_mb))
    measured_mb = store.measured_job_estimate_net_of_context_mb(key, class_key)
    assert measured_mb is not None

    activation_mb = pricing.partial_seat_activation_mb(snapshot, job, baseline, device_index=None)
    reserve_mb = pricing.sampling_reserve_mb(snapshot, job, baseline, device_index=waiter.device_index)

    assert measured_mb < observation.watermark_mb / 2
    assert activation_mb == pytest.approx(measured_mb)
    assert reserve_mb == pytest.approx(measured_mb)


async def test_an_under_observed_activation_prices_at_the_static_seed() -> None:
    """Too few jobs for a measured figure leave the seed in force, however high the watermark already reads."""
    from horde_worker_regen.process_management.resources.resource_budget import predict_job_sampler_only_vram_mb

    scheduler, job, _waiter = await _krea2_staged_waiter()
    _seed_activation_window(scheduler, job, [_CARD_SIZED_ACTIVATION_MB, 2000.0, 2500.0])
    baseline = str(_KREA2_BASELINE)
    weights_mb = predict_job_weight_mb(job, baseline)
    sampler_only_mb = predict_job_sampler_only_vram_mb(job, baseline)
    assert weights_mb is not None and sampler_only_mb is not None

    activation_mb = pricing.partial_seat_activation_mb(scheduler.snapshot(), job, baseline, device_index=None)

    assert activation_mb == pytest.approx(max(0.0, sampler_only_mb - weights_mb))


async def test_a_measured_activation_below_comfys_inference_reserve_is_raised_to_it() -> None:
    """ComfyUI keeps its inference reserve free whatever the job measured, so the reserve stays the floor."""
    from horde_worker_regen.process_management.resources.resource_budget import effective_inference_reserve_mb

    scheduler, job, waiter = await _krea2_staged_waiter()
    _seed_activation_window(scheduler, job, [200.0] * 10)
    snapshot = scheduler.snapshot()
    baseline = str(_KREA2_BASELINE)
    comfy_reserve_mb = effective_inference_reserve_mb(_SIXTEEN_GB_MB, 0.0)
    activation_mb = pricing.partial_seat_activation_mb(snapshot, job, baseline, device_index=None)
    assert activation_mb is not None and activation_mb < comfy_reserve_mb

    reserve_mb = pricing.sampling_reserve_mb(snapshot, job, baseline, device_index=waiter.device_index)

    assert reserve_mb == pytest.approx(comfy_reserve_mb)


async def test_the_seat_weight_share_follows_the_waiter_clocks_upload_rate_and_step_time() -> None:
    """With an upload rate and a step time on the clock, the seat's weight share is derived from them."""
    scheduler, job, _waiter = await _krea2_staged_waiter()
    weights_mb = predict_job_weight_mb(job, str(_KREA2_BASELINE))
    assert weights_mb is not None
    upload_mb_per_second = 0.6 * weights_mb
    clock = StagedWaiterClock(
        starved_seconds=0.0,
        load_seconds=None,
        seconds_per_step=1.0,
        upload_mb_per_second=upload_mb_per_second,
    )
    arbiter = scheduler._ensure_preload_arbiter()  # type: ignore[attr-defined]
    plan = decide_clearance_admit(
        scheduler.snapshot(), 0, arbiter=arbiter, post_processing_deferred=False, waiter_clock=clock
    )

    assert plan.priced is not None
    assert plan.priced.request.partial_seat_mb == pytest.approx(_expected_seat_mb(scheduler, job, 0.4))


async def test_the_waiter_clock_carries_the_cards_measured_upload_rate() -> None:
    """The clock reads the card's upload rate from the last job its inference lanes reported."""
    from hordelib.metrics import JobPhaseMetrics, JobVramFootprint, ModelLoadEvent

    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    assert scheduler._staged_waiter_clock(waiter, job).upload_mb_per_second is None  # type: ignore[attr-defined]

    waiter.last_job_metrics = JobPhaseMetrics(
        model_loads=[ModelLoadEvent(model_name="m", phase="ram_to_vram", duration_seconds=4.0, timestamp=0.0)],
        vram_footprint=JobVramFootprint(peak_resident_weights_mb=8000.0),
    )
    clock = scheduler._staged_waiter_clock(waiter, job)  # type: ignore[attr-defined]
    assert clock.upload_mb_per_second == pytest.approx(2000.0)


def _clearance_records(sink: Mock) -> list[dict[str, object]]:
    """The keyword arguments of every clearance record the sink received, in order."""
    from horde_worker_regen.process_management.resources.run_metrics import DecisionKind

    return [call.kwargs for call in sink.call_args_list if call.kwargs.get("decision_kind") is DecisionKind.CLEARANCE]


async def test_a_clearance_hold_records_the_figures_and_clocks_it_was_held_on() -> None:
    """A held waiter's record includes its price, the reading, both clocks and their limits.

    This row encodes the failure in which a large model was held at clearance for its whole lease-acquire timeout with
    nothing sampling, and the stats stream carried no record of the hold, so a bundle could not say which of the
    price, the starved clock, the deadline or the card's convergence had held it.
    """
    from horde_worker_regen.process_management.resources.run_metrics import DecisionVerdict

    scheduler, job, _waiter = await _staged_waiter(device_free_mb=100.0)
    sink = Mock()
    scheduler._decision_sink = sink  # type: ignore[attr-defined]

    assert scheduler.clearance_admit_process(0) is False
    assert scheduler.clearance_admit_process(0) is False

    records = _clearance_records(sink)
    assert len(records) == 2
    first, second = records
    assert first["subject"] == str(job.id_)
    assert first["verdict"] in (DecisionVerdict.DEFER, DecisionVerdict.DENY)
    inputs = first["inputs"]
    assert isinstance(inputs, dict)
    for key in (
        "candidate_delta_mb",
        "available_mb",
        "device_free_mb",
        "starved_seconds",
        "lease_wait_seconds",
        "attempt_deadline_seconds",
        "probe_after_seconds",
        "waiting_can_help",
        "idle_contexts_teardownable",
    ):
        assert key in inputs, key
    second_inputs = second["inputs"]
    assert isinstance(second_inputs, dict)
    assert second_inputs["lease_wait_seconds"] is not None
    assert second_inputs["lease_wait_seconds"] >= inputs["lease_wait_seconds"]  # type: ignore[operator]


async def test_a_clearance_grant_records_how_the_job_was_granted() -> None:
    """A grant closes the waiter's record with the way it was admitted."""
    from horde_worker_regen.process_management.resources.run_metrics import DecisionVerdict

    scheduler, job, _waiter = await _staged_waiter(device_free_mb=24000.0)
    sink = Mock()
    scheduler._decision_sink = sink  # type: ignore[attr-defined]

    assert scheduler.clearance_admit_process(0) is True

    records = _clearance_records(sink)
    assert [(record["subject"], record["verdict"], record["reason"]) for record in records] == [
        (str(job.id_), DecisionVerdict.ADMIT, "granted by price"),
    ]


def _decide_stage(scheduler: InferenceScheduler, process_id: int):  # noqa: ANN202
    arbiter = scheduler._ensure_preload_arbiter()  # type: ignore[attr-defined]
    return decide_clearance_stage_admit(scheduler.snapshot(), process_id, arbiter=arbiter)


def _dispatch_charge_mb(scheduler: InferenceScheduler, job_id: str, reserved_by_pid: dict[int, float]) -> float:
    """The job's outstanding dispatch reservation against the given per-process reports."""
    ledger = scheduler._reserve_ledger  # type: ignore[attr-defined]
    return ledger.planned_charge_for_unit(DISPATCH_ADMISSION_FLOW, job_id, reserved_by_pid)


def _capture_log_messages() -> tuple[list[str], int]:
    messages: list[str] = []
    handler_id = logger.add(lambda message: messages.append(message.record["message"]), level="DEBUG")
    return messages, handler_id


async def _waiter_beside_a_sampler() -> tuple[InferenceScheduler, ImageGenerateJobPopResponse, HordeProcessInfo]:
    """The staged waiter on process 0 beside process 1 sampling a job whose peak has not yet materialised."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    sampler = make_mock_process_info(1, model_name=_JOB_MODEL, state=HordeProcessState.INFERENCE_STARTING)
    sampler.total_vram_mb = 16000
    sampler.process_reserved_mb = 900
    sampler.last_process_state_started_at = time.time()
    scheduler._process_map[1] = sampler
    sampler_job = make_job_pop_response(_JOB_MODEL)
    await track_popped_job_async(scheduler._job_tracker, sampler_job)  # type: ignore[attr-defined]
    await mark_job_in_progress_async(scheduler._job_tracker, sampler_job)  # type: ignore[attr-defined]
    sampler.last_job_referenced = sampler_job
    baseline = scheduler._model_metadata.get_baseline(_JOB_MODEL)  # type: ignore[attr-defined]
    scheduler._record_dispatch_reservation(sampler_job, sampler, baseline=baseline)  # type: ignore[attr-defined]
    return scheduler, job, waiter


async def test_a_stage_that_fits_is_granted_and_books_the_weights() -> None:
    """A staged waiter whose weights fit is staged, and its encode booking is re-booked at the weights.

    The booking decays against the lane's report, so it is spent once the weights land.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    weights_mb = stage_weights_delta_mb(scheduler.snapshot(), job_id, 0)
    assert weights_mb is not None and weights_mb > 0.0
    assert weights_mb == predict_job_weight_mb(job, scheduler.snapshot().queue.jobs[job_id].baseline)

    plan = _decide_stage(scheduler, 0)
    assert plan.decision is ClearanceDecision.ADMIT
    assert plan.candidate_delta_mb == weights_mb
    assert plan.priced is not None and plan.priced.request.own_dispatch_unmaterialized_mb > 0.0
    _report_encode_boundary(waiter, job)

    assert scheduler.clearance_stage_admit_process(0) is True

    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == weights_mb
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0 + weights_mb}) == 0.0
    assert job_id in scheduler.snapshot().ledgers.dispatch_holds.clearance_granted_ids


async def test_a_stage_short_of_an_in_flight_reservation_is_refused_without_eviction() -> None:
    """Weights that fit the device free but not beside the running job's outstanding reservation wait.

    The stage runs no eviction and logs its hold as a stage hold, so the single clear decides as before.
    """
    scheduler, job, _waiter = await _waiter_beside_a_sampler()
    job_id = str(job.id_)
    ample = _decide_stage(scheduler, 0)
    assert ample.decision is ClearanceDecision.ADMIT and ample.verdict is not None
    weights_mb = ample.candidate_delta_mb
    in_flight_mb = ample.verdict.measured.outstanding_reservations_mb
    noise_mb = ample.verdict.measured.noise_buffer_mb
    assert weights_mb is not None and in_flight_mb > 500.0
    scheduler.set_device_reading_provider(
        device_wide_reading_provider(lambda _device_index: weights_mb + noise_mb + in_flight_mb - 500.0)
    )
    scheduler._actuate_materialization_verdict = Mock(return_value=())  # type: ignore[method-assign]
    staging_charge_mb = _dispatch_charge_mb(scheduler, job_id, {0: 900.0})

    plan = _decide_stage(scheduler, 0)
    assert plan.decision is ClearanceDecision.HOLD
    assert plan.verdict is not None and plan.verdict.measured.available_mb is not None
    assert plan.verdict.measured.available_mb + in_flight_mb >= weights_mb, "fits without the in-flight charge"

    messages, handler_id = _capture_log_messages()
    try:
        assert scheduler.clearance_stage_admit_process(0) is False
    finally:
        logger.remove(handler_id)

    scheduler._actuate_materialization_verdict.assert_not_called()  # type: ignore[attr-defined]
    holds = [message for message in messages if message.startswith("Clearance held for process 0")]
    assert len(holds) == 1 and ": stage " in holds[0]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == staging_charge_mb
    assert job_id not in scheduler.snapshot().ledgers.dispatch_holds.clearance_granted_ids


async def test_unpriceable_weights_grant_no_stage_and_log_no_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job whose weights cannot be estimated is left to the single clear, with no hold logged or recorded."""
    scheduler, job, _waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    monkeypatch.setattr(clearance_module, "predict_job_weight_mb", lambda *_args: None)
    sink = Mock()
    scheduler._decision_sink = sink  # type: ignore[attr-defined]
    staging_charge_mb = _dispatch_charge_mb(scheduler, str(job.id_), {0: 900.0})

    plan = _decide_stage(scheduler, 0)
    assert plan.decision is ClearanceDecision.UNPRICED and plan.verdict is None

    messages, handler_id = _capture_log_messages()
    try:
        assert scheduler.clearance_stage_admit_process(0) is False
    finally:
        logger.remove(handler_id)

    assert not [message for message in messages if message.startswith("Clearance held")]
    assert _clearance_records(sink) == []
    assert _dispatch_charge_mb(scheduler, str(job.id_), {0: 900.0}) == staging_charge_mb


async def test_a_retention_resident_model_stages_at_no_charge() -> None:
    """Weights already resident on the slot upload nothing, so the stage is priced at zero and admits."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=100.0, model_metadata=_two_model_metadata())
    waiter.retained_resident_model = _JOB_MODEL
    job_id = str(job.id_)
    assert pricing.candidate_weights_resident(scheduler.snapshot(), _JOB_MODEL, 0)
    assert stage_weights_delta_mb(scheduler.snapshot(), job_id, 0) == 0.0

    plan = _decide_stage(scheduler, 0)
    assert plan.decision is ClearanceDecision.ADMIT
    assert plan.candidate_delta_mb == 0.0
    _report_encode_boundary(waiter, job)

    assert scheduler.clearance_stage_admit_process(0) is True
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == 0.0


async def test_the_sample_clearance_after_a_stage_prices_the_activation_alone() -> None:
    """Once the lane reports its staged weights, the sample clearance charges the peak net of them.

    The slot's model is not marked resident: the report alone records the weights, as the lane reports them.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    snapshot = scheduler.snapshot()
    baseline = snapshot.queue.jobs[job_id].baseline
    gross_mb = staged_sampling_peak_mb(snapshot, job_id, 0)
    weights_mb = predict_job_weight_mb(job, baseline)
    assert gross_mb is not None and weights_mb is not None
    _report_encode_boundary(waiter, job)
    assert scheduler.clearance_stage_admit_process(0) is True

    landed_mb = 900 + int(weights_mb)
    waiter.process_reserved_mb = landed_mb
    snapshot = scheduler.snapshot()
    assert not pricing.candidate_weights_resident(snapshot, _JOB_MODEL, 0)
    activation_mb = gross_mb - landed_mb
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == activation_mb
    assert activation_mb == pytest.approx(gross_mb - weights_mb - 900.0, abs=1.0)

    plan = _decide(scheduler, 0)
    assert plan.decision is ClearanceDecision.ADMIT
    assert plan.candidate_delta_mb == activation_mb
    assert scheduler.clearance_admit_process(0) is True
    assert _dispatch_charge_mb(scheduler, job_id, {0: float(landed_mb)}) == activation_mb


_ENCODED_SO_FAR_MB = 1000.0
"""How far the child's encode has grown the lane when an early grant reaches it, below the encode charge."""


def _observe(scheduler: InferenceScheduler, reserved_mb: float) -> None:
    """Run the per-cycle ledger observation at one lane report, as every admission pass does."""
    scheduler._reserve_ledger.effective_planned_vram_mb({0: reserved_mb})  # type: ignore[attr-defined]


async def test_an_early_sample_grant_holds_the_sampling_charge_until_the_encode_boundary() -> None:
    """A grant that reaches a child mid-encode keeps the sampling charge whole until the boundary report arrives.

    Netted against a report that includes encoder bytes, the charge would be short by those bytes and then consumed
    by the rest of the encoder's growth, so a competing admission would see room the sample is about to take. The
    encode charge still outstanding stays on top and decays with growth. At the boundary the booking is the
    peak net of the boundary report, it decays as the weights and activation land, and the job's end releases it.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    staging_mb = pricing.staging_charge_mb(None)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    sampling_mb = peak_mb - 900.0
    encoding_mb = 900.0 + _ENCODED_SO_FAR_MB
    waiter.process_reserved_mb = int(encoding_mb)
    _observe(scheduler, encoding_mb)
    assert _dispatch_charge_mb(scheduler, job_id, {0: encoding_mb}) == staging_mb - _ENCODED_SO_FAR_MB

    assert scheduler.clearance_admit_process(0) is True

    held_mb = staging_mb - _ENCODED_SO_FAR_MB + sampling_mb
    assert _dispatch_charge_mb(scheduler, job_id, {0: encoding_mb}) == pytest.approx(held_mb)
    netted_at_the_grant_mb = peak_mb - encoding_mb
    assert held_mb - netted_at_the_grant_mb == pytest.approx(staging_mb), "the encoder is not netted from the peak"

    overrun_mb = encoding_mb + staging_mb + 500.0
    _observe(scheduler, overrun_mb)
    assert _dispatch_charge_mb(scheduler, job_id, {0: overrun_mb}) == pytest.approx(sampling_mb)
    waiter.process_reserved_mb = 900
    _observe(scheduler, 900.0)
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(sampling_mb)

    scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(sampling_mb), "no report yet"

    _report_encode_boundary(waiter, job)
    scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]

    assert scheduler._pending_boundary_bookings == {}  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(sampling_mb)
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0 + sampling_mb / 2}) == pytest.approx(sampling_mb / 2)
    assert _dispatch_charge_mb(scheduler, job_id, {0: peak_mb}) == 0.0
    scheduler.release_dispatch_reservation(job)
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == 0.0


async def test_an_early_sample_grant_refuses_a_competing_admission_the_netted_booking_would_admit() -> None:
    """A sibling priced beside an early grant is charged the grant's whole sampling demand.

    The free reading fits the sibling only if the granted job is charged the peak net of the encoder-inflated
    report, which is the room a booking netted against that report leaves to a competitor.
    """
    scheduler, job, _sibling_job, _sibling = await _head_beside_staged_sibling(device_free_mb=24000.0)
    head = scheduler._process_map[0]  # type: ignore[attr-defined]
    job_id = str(job.id_)
    encoding_mb = 900.0 + _ENCODED_SO_FAR_MB
    head.process_reserved_mb = int(encoding_mb)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    assert scheduler.clearance_admit_process(0) is True
    held_mb = _dispatch_charge_mb(scheduler, job_id, {0: encoding_mb})
    netted_mb = peak_mb - encoding_mb
    assert held_mb > netted_mb

    ample = _decide(scheduler, 1)
    assert ample.verdict is not None and ample.candidate_delta_mb is not None
    in_flight_mb = ample.verdict.measured.outstanding_reservations_mb
    noise_mb = ample.verdict.measured.noise_buffer_mb
    assert in_flight_mb >= held_mb
    shortfall_mb = (held_mb - netted_mb) / 2
    scheduler.set_device_reading_provider(
        device_wide_reading_provider(
            lambda _device_index: ample.candidate_delta_mb + noise_mb + in_flight_mb - shortfall_mb,  # type: ignore[operator]
        ),
    )

    plan = _decide(scheduler, 1)

    assert plan.decision is ClearanceDecision.HOLD
    assert plan.verdict is not None and plan.verdict.measured.available_mb is not None
    available_with_netted_booking_mb = plan.verdict.measured.available_mb + (held_mb - netted_mb)
    assert available_with_netted_booking_mb >= ample.candidate_delta_mb, "the netted booking admits the sibling"


async def test_an_early_stage_grant_holds_the_weights_until_the_encode_boundary() -> None:
    """A stage grant mid-encode keeps the weights booked whole, and the boundary books them against the report.

    The sample grant after the upload then books the activation alone against the same boundary report.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    staging_mb = pricing.staging_charge_mb(None)
    snapshot = scheduler.snapshot()
    weights_mb = stage_weights_delta_mb(snapshot, job_id, 0)
    peak_mb = staged_sampling_peak_mb(snapshot, job_id, 0)
    assert weights_mb is not None and weights_mb > 0.0 and peak_mb is not None
    encoding_mb = 900.0 + _ENCODED_SO_FAR_MB
    waiter.process_reserved_mb = int(encoding_mb)
    _observe(scheduler, encoding_mb)

    assert scheduler.clearance_stage_admit_process(0) is True

    held_mb = staging_mb - _ENCODED_SO_FAR_MB + weights_mb
    assert _dispatch_charge_mb(scheduler, job_id, {0: encoding_mb}) == pytest.approx(held_mb)
    _observe(scheduler, encoding_mb + staging_mb + 500.0)
    _observe(scheduler, 900.0)
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(weights_mb)

    waiter.process_reserved_mb = 900
    _report_encode_boundary(waiter, job)
    scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(weights_mb)
    landed_mb = 900.0 + weights_mb
    assert _dispatch_charge_mb(scheduler, job_id, {0: landed_mb}) == 0.0

    waiter.process_reserved_mb = int(landed_mb)
    assert scheduler.clearance_admit_process(0) is True
    assert _dispatch_charge_mb(scheduler, job_id, {0: float(int(landed_mb))}) == pytest.approx(
        peak_mb - int(landed_mb),
    )


async def test_a_boundary_report_before_the_grant_books_at_the_grant_from_the_stored_report() -> None:
    """A boundary report that arrived before the grant prices the grant's booking, and no entry is left pending."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    _report_encode_boundary(waiter, job)
    waiter.process_reserved_mb = 1400

    assert scheduler.clearance_admit_process(0) is True

    assert scheduler._pending_boundary_bookings == {}  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(peak_mb - 900.0)
    assert _dispatch_charge_mb(scheduler, job_id, {0: 1400.0}) == pytest.approx(peak_mb - 1400.0)
    assert _dispatch_charge_mb(scheduler, job_id, {0: peak_mb}) == 0.0


@pytest.mark.parametrize("staleness", ["another_job", "another_launch", "before_the_ownership"])
async def test_a_stale_boundary_report_does_not_move_the_booking(staleness: str) -> None:
    """A boundary report from another job, a replaced launch or an earlier attempt neither books nor releases.

    The grant holds the job's charge as a mid-encode grant does, and the boundary pass leaves it pending.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    ownership = waiter.inference_ownership
    assert ownership is not None
    if staleness == "another_job":
        _report_encode_boundary(waiter, job, job_id="previous-job")
    elif staleness == "another_launch":
        _report_encode_boundary(waiter, job, launch_identifier=waiter.process_launch_identifier + 1)
    else:
        _report_encode_boundary(waiter, job, sampled_at=ownership.recorded_at - 1.0)
    assert waiter.clearance_boundary_for(job_id) is None

    assert scheduler.clearance_admit_process(0) is True
    scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]

    assert job_id in scheduler._pending_boundary_bookings  # type: ignore[attr-defined]
    staging_mb = pricing.staging_charge_mb(None)
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(staging_mb + peak_mb - 900.0)


async def test_a_grant_on_retained_weights_nets_them_before_the_encode_boundary() -> None:
    """A Krea-shaped lane keeps the job's weights between jobs, and an early grant does not charge them twice.

    The pre-encode report holds the retained weights, so the held sampling charge is the peak net of them, and the
    boundary report, which holds them too, books the same figure.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    waiter.retained_resident_model = _JOB_MODEL
    weights_mb = predict_job_weight_mb(job, scheduler.snapshot().queue.jobs[job_id].baseline)
    assert weights_mb is not None
    retained_mb = 900.0 + int(weights_mb)
    waiter.process_reserved_mb = int(retained_mb)
    scheduler._record_dispatch_reservation(job, waiter, baseline=None, staging_only=True)  # type: ignore[attr-defined]
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    staging_mb = pricing.staging_charge_mb(None)
    encoding_mb = retained_mb + _ENCODED_SO_FAR_MB
    waiter.process_reserved_mb = int(encoding_mb)
    _observe(scheduler, encoding_mb)

    assert scheduler.clearance_admit_process(0) is True

    sampling_mb = peak_mb - retained_mb
    assert sampling_mb < peak_mb - 900.0
    assert _dispatch_charge_mb(scheduler, job_id, {0: encoding_mb}) == pytest.approx(
        staging_mb - _ENCODED_SO_FAR_MB + sampling_mb,
    )
    waiter.process_reserved_mb = int(retained_mb)
    _observe(scheduler, retained_mb)
    _report_encode_boundary(waiter, job)
    scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: retained_mb}) == pytest.approx(sampling_mb)


async def test_a_refused_clearance_leaves_the_encode_covered_only_by_its_staging_charge() -> None:
    """A Flux-shaped job refused at clearance encodes with only the dispatch staging charge booked.

    The encode runs before either acquire, so the refusal does not protect it. The staging charge decays with the
    encoder's growth, and growth past it is not booked at all. This is the separate before-clearance sizing problem,
    which the boundary booking does not change.
    """
    tracker = JobTracker()
    flux_model = "flux_checkpoint"
    scheduler = _make_inference_scheduler(
        bridge_data=make_mock_bridge_data(
            gpu_sampling_lease_enabled=True,
            enable_vram_budget=True,
            vram_reserve_mb=2048,
            ram_reserve_mb=4096,
        ),
        job_tracker=tracker,
        device_free_mb=100.0,
        model_metadata=make_test_model_metadata(
            {flux_model: make_mock_model_reference_record(flux_model, baseline=_FLUX_BASELINE)},
        ),
    )
    waiter = make_mock_process_info(0, model_name=flux_model, state=HordeProcessState.INFERENCE_PRIMED)
    waiter.total_vram_mb = 16000
    waiter.process_reserved_mb = 900
    scheduler._process_map = ProcessMap({0: waiter})  # type: ignore[attr-defined]
    job = make_job_pop_response(flux_model)
    await track_popped_job_async(tracker, job)
    await mark_job_in_progress_async(tracker, job)
    waiter.last_job_referenced = job
    scheduler._record_dispatch_reservation(job, waiter, baseline=_FLUX_BASELINE, staging_only=True)  # type: ignore[attr-defined]
    job_id = str(job.id_)
    flux_staging_mb = pricing.staging_charge_mb(_FLUX_BASELINE)
    scheduler._actuate_materialization_verdict = Mock(return_value=())  # type: ignore[method-assign]

    assert scheduler.clearance_admit_process(0) is False

    assert scheduler._pending_boundary_bookings == {}  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == flux_staging_mb
    encoder_overrun_mb = 900.0 + flux_staging_mb + 700.0
    _observe(scheduler, encoder_overrun_mb)
    assert _dispatch_charge_mb(scheduler, job_id, {0: encoder_overrun_mb}) == 0.0
    _report_encode_boundary(waiter, job)
    scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: encoder_overrun_mb}) == 0.0


async def test_a_disaggregated_sampler_books_at_its_grant_without_a_boundary() -> None:
    """A pinned sampler's encode ran on another lane, so the grant books against the lane's report at once."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    waiter.record_inference_ownership(job, attempt_ordinal=1, disaggregated=True)
    snapshot = scheduler.snapshot()
    plan = _decide(scheduler, 0)
    assert plan.decision is ClearanceDecision.ADMIT and plan.booking_mb is not None
    assert snapshot.slots[0].reserved_mb == 900

    assert scheduler.clearance_admit_process(0) is True

    assert scheduler._pending_boundary_bookings == {}  # type: ignore[attr-defined]
    assert _dispatch_charge_mb(scheduler, job_id, {0: 900.0}) == pytest.approx(plan.booking_mb)


async def test_a_grant_records_the_booking_change_and_whether_the_boundary_had_arrived() -> None:
    """The clearance decision record includes the booking before and after the grant and the boundary's arrival."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    job_id = str(job.id_)
    sink = Mock()
    scheduler._decision_sink = sink  # type: ignore[attr-defined]
    staging_mb = pricing.staging_charge_mb(None)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None

    messages, handler_id = _capture_log_messages()
    try:
        assert scheduler.clearance_admit_process(0) is True
        _report_encode_boundary(waiter, job)
        scheduler._rebook_granted_jobs_at_encode_boundary(0)  # type: ignore[attr-defined]
    finally:
        logger.remove(handler_id)

    (record,) = _clearance_records(sink)
    inputs = record["inputs"]
    assert isinstance(inputs, dict)
    assert inputs["booking_before_mb"] == round(staging_mb, 1)
    assert inputs["booking_after_mb"] == round(staging_mb + peak_mb - 900.0, 1)
    assert inputs["encode_boundary_arrived"] is False
    bookings = [message for message in messages if message.startswith("Clearance booking for job")]
    assert len(bookings) == 2
    assert "at the sample grant" in bookings[0] and "has not arrived" in bookings[0]
    assert "at the encode boundary" in bookings[1]
    assert f"to {peak_mb - 900.0:.0f} MB" in bookings[1]


@pytest.mark.parametrize("two_phase", [True, False])
def test_the_manager_passes_the_stage_admission_only_under_two_phase(two_phase: bool) -> None:
    """The controller is stepped with the scheduler's stage admission when two-phase is on, and None when off.

    None is what keeps the tail-overlap handoff running for a worker that turned two-phase off.
    """
    assert reGenBridgeData.model_fields["gpu_sampling_lease_two_phase"].default is True
    manager = make_testable_process_manager(gpu_sampling_lease_two_phase=two_phase)
    controller = Mock()
    manager._clearance_controllers = {0: controller}
    manager._inference_scheduler.build_clearance_inputs = Mock()  # type: ignore[method-assign]

    manager._advance_clearance()

    stage_admit_fn = controller.step.call_args.kwargs["stage_admit_fn"]
    if two_phase:
        assert stage_admit_fn == manager._inference_scheduler.clearance_stage_admit_process
    else:
        assert stage_admit_fn is None


async def test_unload_send_revokes_resident_credit_before_ack() -> None:
    """The scheduler does not credit a staged job for the slot's reported reservation during a pending unload.

    The last report includes another model's reservation. The eviction before dispatch frees that memory, so
    crediting it would reduce the charge for a full upload to nearly zero. The reservation still counts toward
    occupancy. The scheduler resumes crediting the slot when the child acknowledges the unload after sending
    the updated report.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    waiter.retained_resident_model = _OTHER_MODEL
    waiter.process_reserved_mb = int(peak_mb)

    assert scheduler.evict_retained_resident_for_model_change(waiter, _JOB_MODEL)

    snapshot = scheduler.snapshot()
    assert staged_held_mb(snapshot, job_id, 0) == 0.0
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == peak_mb
    assert snapshot.slots[0].reserved_mb == int(peak_mb), "the departing memory is still occupancy"
    assert _staged_request(scheduler, waiter).candidate_held_mb == 0.0

    waiter.process_reserved_mb = 900
    waiter.note_vram_unload_served()
    assert staged_held_mb(scheduler.snapshot(), job_id, 0) == 900.0


async def test_unload_send_revokes_the_resident_bypass_before_ack() -> None:
    """A pending unload prevents resident admission even while the map still lists the model in VRAM.

    The map updates only when the child reports. Until then, crediting the weights would let the arbiter admit
    the dispatch without charging for an upload.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    waiter.retained_resident_model = _JOB_MODEL
    assert pricing.candidate_weights_resident(scheduler.snapshot(), _JOB_MODEL, 0)
    credited_mb = scheduler._measured_admission_candidate_delta_mb(  # type: ignore[attr-defined]
        job, _JOB_BASELINE, process_id=0, disaggregated=False
    )

    waiter.note_vram_unload_sent()

    snapshot = scheduler.snapshot()
    assert _JOB_MODEL in snapshot.slots[0].resident_weight_models, "occupancy readers still count the copy"
    assert not pricing.candidate_weights_resident(snapshot, _JOB_MODEL, 0)
    uncredited_mb = scheduler._measured_admission_candidate_delta_mb(  # type: ignore[attr-defined]
        job, _JOB_BASELINE, process_id=0, disaggregated=False
    )
    assert credited_mb is not None and uncredited_mb is not None and uncredited_mb > credited_mb
    assert _staged_request(scheduler, waiter).candidate_already_resident is False

    waiter.note_vram_unload_served()
    assert pricing.candidate_weights_resident(scheduler.snapshot(), _JOB_MODEL, 0)


async def test_a_failed_unload_send_leaves_the_credit_standing() -> None:
    """If the command does not reach the pipe, the unload cannot free memory and the slot keeps the credit."""
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    waiter.retained_resident_model = _OTHER_MODEL
    waiter.process_reserved_mb = 20000
    waiter.pipe_connection.send.side_effect = Exception("mock send failure")

    assert not scheduler.evict_retained_resident_for_model_change(waiter, _JOB_MODEL)

    assert waiter.device_copy_departing is False
    assert staged_held_mb(scheduler.snapshot(), str(job.id_), 0) > 0.0


async def test_each_unload_sent_needs_its_served_report() -> None:
    """Two unloads queued on one pipe keep the credit revoked until the child has served both."""
    _scheduler, _job, waiter = await _staged_waiter(device_free_mb=24000.0)
    waiter.note_vram_unload_sent()
    waiter.note_vram_unload_sent()

    waiter.note_vram_unload_served()
    assert waiter.device_copy_departing is True
    waiter.note_vram_unload_served()
    assert waiter.device_copy_departing is False
    waiter.note_vram_unload_served()
    assert waiter.vram_unloads_outstanding == 0


async def test_an_early_grant_books_the_whole_need_while_an_unload_is_unserved() -> None:
    """A grant before the encode boundary reserves the full amount while an unload is pending.

    The lowest reservation reported since dispatch belongs to the previous model. Subtracting it would reduce
    the sampling charge to zero and make the same memory available to another job.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    staging_mb = pricing.staging_charge_mb(_JOB_BASELINE)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    retained_mb = int(peak_mb) + 5000
    waiter.retained_resident_model = _OTHER_MODEL
    waiter.process_reserved_mb = retained_mb
    assert scheduler.evict_retained_resident_for_model_change(waiter, _JOB_MODEL)
    scheduler._record_dispatch_reservation(job, waiter, baseline=None, staging_only=True)  # type: ignore[attr-defined]
    _observe(scheduler, float(retained_mb))
    encode_charge_mb = _dispatch_charge_mb(scheduler, job_id, {0: float(retained_mb)})

    assert scheduler.clearance_admit_process(0) is True

    assert _dispatch_charge_mb(scheduler, job_id, {0: float(retained_mb)}) == pytest.approx(
        encode_charge_mb + peak_mb
    ), f"the sampling charge must be held whole beside the {staging_mb:.0f} MB encode charge"


async def test_a_ram_unload_send_revokes_the_holdings_credit_before_ack() -> None:
    """A RAM unload also removes the device copy, so the scheduler does not credit the earlier reservation.

    If the lane receives a job for another model before the child reports, the old reservation still appears
    on the lane. Subtracting it would reduce the upload charge for the new job to zero.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0, model_metadata=_two_model_metadata())
    job_id = str(job.id_)
    peak_mb = staged_sampling_peak_mb(scheduler.snapshot(), job_id, 0)
    assert peak_mb is not None
    waiter.process_reserved_mb = int(peak_mb) + 4000
    assert staged_held_mb(scheduler.snapshot(), job_id, 0) == peak_mb

    scheduler.unload_from_ram(0)

    assert waiter.device_copy_departing is True
    snapshot = scheduler.snapshot()
    assert staged_held_mb(snapshot, job_id, 0) == 0.0
    assert staged_materialization_delta_mb(snapshot, job_id, 0) == peak_mb

    waiter.process_reserved_mb = 900
    waiter.note_vram_unload_served()
    assert staged_held_mb(scheduler.snapshot(), job_id, 0) == 900.0


async def test_a_grant_after_the_cycle_freeze_is_in_the_refreshed_reservations() -> None:
    """A sample grant booked after the arbiter's cycle was frozen is priced in the same cycle once refreshed.

    The frozen cycle has the job's encode-only staging charge. The grant replaces that charge with the job's
    outstanding sampling peak, and a dispatch priced later in the same control-loop iteration has to read the
    larger figure.
    """
    scheduler, job, waiter = await _staged_waiter(device_free_mb=24000.0)
    arbiter = VramArbiter()
    scheduler.set_vram_arbiter(arbiter)
    frozen = scheduler.build_vram_arbiter_snapshot()
    arbiter.begin_cycle(frozen)
    frozen_state = frozen.device(None)
    assert frozen_state is not None
    staged_mb = frozen_state.planned_unmaterialized_mb
    assert staged_mb > 0.0
    _report_encode_boundary(waiter, job)

    assert scheduler.clearance_admit_process(0) is True

    stale_state = arbiter._cycle.device(None)  # type: ignore[union-attr]
    assert stale_state is not None and stale_state.planned_unmaterialized_mb == staged_mb

    scheduler.refresh_vram_arbiter_reservations()

    refreshed_state = arbiter._cycle.device(None)  # type: ignore[union-attr]
    assert refreshed_state is not None
    assert refreshed_state.planned_unmaterialized_mb == scheduler._outstanding_planned_vram_mb(None)  # type: ignore[attr-defined]
    assert refreshed_state.planned_unmaterialized_mb > staged_mb
    assert refreshed_state.device_free_mb == frozen_state.device_free_mb
    assert refreshed_state.committed_vram_mb == frozen_state.committed_vram_mb


async def test_reading_one_card_keeps_the_dispatch_bookings_of_the_other_card() -> None:
    """On a two-card host each card's outstanding reservations survive a reading of the other card.

    The reconcile prunes the whole dispatch flow, so the live units have to be the jobs of every card. The
    refresh after the clearance step reads every card a second time in one control-loop iteration.
    """
    job_tracker = JobTracker()
    lanes = {
        0: make_mock_process_info(0, state=HordeProcessState.INFERENCE_STARTING, device_index=0),
        1: make_mock_process_info(1, state=HordeProcessState.INFERENCE_STARTING, device_index=1),
    }
    scheduler = _make_inference_scheduler(
        process_map=ProcessMap(lanes),
        job_tracker=job_tracker,
        card_runtimes=make_test_card_runtimes(device_indices=(0, 1)),
    )
    ledger = scheduler._reserve_ledger  # type: ignore[attr-defined]
    for process_id, lane in lanes.items():
        job = make_job_pop_response("stable_diffusion")
        await track_popped_job_async(job_tracker, job)
        await mark_job_in_progress_async(job_tracker, job)
        lane.record_inference_ownership(job, attempt_ordinal=1)
        ledger.set_planned(
            DISPATCH_ADMISSION_FLOW,
            str(job.id_),
            vram_mb=2000.0,
            target_process_id=process_id,
            reserved_at_admit_mb=0.0,
        )

    for _reading in range(2):
        assert scheduler._outstanding_planned_vram_mb(0) == 2000.0  # type: ignore[attr-defined]
        assert scheduler._outstanding_planned_vram_mb(1) == 2000.0  # type: ignore[attr-defined]

    arbiter = VramArbiter()
    scheduler.set_vram_arbiter(arbiter)
    arbiter.begin_cycle(scheduler.build_vram_arbiter_snapshot())
    scheduler.refresh_vram_arbiter_reservations()
    for card in (0, 1):
        state = arbiter._cycle.device(card)  # type: ignore[union-attr]
        assert state is not None and state.planned_unmaterialized_mb == 2000.0
