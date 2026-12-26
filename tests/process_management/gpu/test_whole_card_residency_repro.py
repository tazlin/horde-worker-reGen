"""Reproduction of the Flux weight-streaming storm and its whole-card-residency fix.

The failure mode (on a 16GB device): a heavy Flux job loaded while two SD/SDXL models stayed resident
across sibling inference processes. Device-free VRAM collapsed to near zero, ComfyUI streamed Flux's
weights from host RAM, sampling slowed by several times, and the slow job was killed as a suspected hang
(a recovery) with the job faulted. The constants below are representative of that 16GB-device scenario (a
~11.3GB resident Flux fp8 checkpoint that leaves only tens of MB free alongside the other models).

Two layers are exercised: the pure streaming forecast (does it classify avoidable vs unavoidable
streaming correctly?) and the scheduler (does it reserve the whole card for such a model before it loads,
rather than letting it stream and get hang-graded?).
"""

from __future__ import annotations

import time
from unittest.mock import Mock

import pytest
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse, LorasPayloadEntry

from horde_worker_regen.process_management.ipc.messages import (
    HordeControlFlag,
    HordeControlModelMessage,
    HordeProcessState,
)
from horde_worker_regen.process_management.jobs.job_models import NextJobAndProcess
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.models.model_sizing import ModelSizeTier, model_size_tier
from horde_worker_regen.process_management.resources import resource_budget
from horde_worker_regen.process_management.resources.resource_budget import (
    StreamForecast,
    effective_inference_reserve_mb,
    forecast_weight_streaming,
    predict_job_weight_mb,
)
from horde_worker_regen.process_management.scheduling.admission import pricing
from horde_worker_regen.process_management.scheduling.governance.preload_admission import AdmissionDecision
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    _ESTABLISH_WINDOW_LIMIT,
    _POP_CLAIM_EMPTY_POP_RUN,
    _POP_CLAIM_EMPTY_POP_WINDOW_SECONDS,
    HEAVY_HEAD_LOAD_GRACE_SECONDS,
    POP_CLAIM_RELEASE_VISIBLE_SECONDS,
    WHOLE_CARD_ESTABLISH_GRACE_SECONDS,
    WHOLE_CARD_RESTORE_GRACE_SECONDS,
    DominanceRung,
    WholeCardPopClaimRelease,
    WholeCardResidency,
)
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler
from horde_worker_regen.process_management.scheduling.ledgers.safety_placement import SAFETY_GPU_LOAD_CHARGE_MB
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_model_reference_record,
    make_mock_process_info,
    make_test_card_runtimes,
    make_test_model_metadata,
    make_testable_process_manager,
    mark_job_aux_prepared,
    track_popped_job_async,
)
from tests.process_management.scheduling.test_inference_scheduling import _make_inference_scheduler

# Representative of a 16GB-device scenario.
_DEVICE_TOTAL_VRAM_MB = 16375
_FLUX_WEIGHTS_MB = 11500.0  # the registry seed for flux baselines (~fp8 resident footprint)
_FLUX_FP16_WEIGHTS_MB = 22700.0  # fp16 Flux: streams even with the whole card to itself
_FREE_WITH_SIBLINGS_MB = 57.0  # device-free left once Flux loads alongside the resident SD/SDXL models
_PER_PROCESS_OVERHEAD_MB = 1288  # measured idle torch/CUDA-context VRAM per inference process on the live box
_VRAM_RESERVE_MB = 2048
_RAM_RESERVE_MB = 4096

_FLUX_MODEL = "Flux.1-Schnell fp8 (Compact)"
_RESIDENT_SD15 = "Deliberate"
_RESIDENT_SDXL = "CyberRealistic Pony"
_FLUX_REFERENCE_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.flux_1


def _flux_model_metadata() -> ModelMetadata:
    """Return model metadata that gives Flux its reference baseline, so the dominance verdict prices its seed."""
    return make_test_model_metadata(
        {_FLUX_MODEL: make_mock_model_reference_record(_FLUX_MODEL, baseline=_FLUX_REFERENCE_BASELINE)},
    )


def _card16_flux_dominance() -> pricing.ModelDominance:
    """Return Flux's dominance verdict on the 16 GB card with two process contexts, priced at its static seed."""
    inputs = pricing.DominanceInputs(
        offered_models=frozenset({_FLUX_MODEL}),
        whole_card_pins=frozenset(),
        total_vram_mb=float(_DEVICE_TOTAL_VRAM_MB),
        first_context_mb=float(_PER_PROCESS_OVERHEAD_MB),
        marginal_context_mb=float(_PER_PROCESS_OVERHEAD_MB),
        admission_noise_mb=0.0,
        foreign_floor_bucket=None,
        sample_observation_counts=(),
    )
    peaks = [pricing.model_sampling_peak(None, _FLUX_MODEL, _FLUX_REFERENCE_BASELINE, card_total_gb=None)]
    return pricing.decide_card_dominance(inputs, foreign_floor_mb=0.0, peaks=peaks).verdicts[_FLUX_MODEL]


def _assert_flux_on_rung_two(scheduler: InferenceScheduler) -> None:
    """Assert the scheduler's dominance verdict holds Flux on rung 2, the rung a whole-card residency serves.

    Where Flux is outside the offered set it is judged against the offer at its static seed.
    """
    verdict = pricing.model_dominance(scheduler.card_dominance(None), None, _FLUX_MODEL, _FLUX_REFERENCE_BASELINE)
    assert verdict is not None
    assert verdict.rung is DominanceRung.CANNOT_CO_RESIDE


class TestStreamForecastClassification:
    """The pure forecast must tell avoidable streaming (curable by exclusive residency) from unavoidable."""

    def test_effective_reserve_honors_comfy_floor_and_config(self) -> None:
        """The reserve is at least ComfyUI's inference floor, with the configured value as an extra floor."""
        from hordelib.vram_planning import compute_inference_reserve_mb

        # ComfyUI's minimum_inference_memory is platform-dependent (the Windows reserve is higher and a
        # 16GB card adds a bonus), so derive the floor for the running platform rather than hardcoding one
        # value: a constant tuned on Windows (~1519MB) fails on the Linux CI runner (~1219MB).
        comfy_floor = float(compute_inference_reserve_mb(_DEVICE_TOTAL_VRAM_MB))
        # A config floor above the ComfyUI floor wins.
        assert effective_inference_reserve_mb(_DEVICE_TOTAL_VRAM_MB, 2048.0) == 2048.0
        # A small config floor is raised to the ComfyUI floor so the forecast matches the real split point.
        assert comfy_floor > 256.0
        assert effective_inference_reserve_mb(_DEVICE_TOTAL_VRAM_MB, 256.0) == comfy_floor
        # No total VRAM (cold start) falls back to the configured floor.
        assert effective_inference_reserve_mb(None, 2048.0) == 2048.0

    def test_flux_fp8_streams_coresident_evicting_models_suffices(self) -> None:
        """Flux fp8 at ~57MB free streams co-resident; evicting the two sibling *models* leaves room.

        The sole residency comes from the dominance verdict: Flux's seed beside two contexts overflows the card.
        """
        verdict = _card16_flux_dominance()
        assert verdict.rung is DominanceRung.CANNOT_CO_RESIDE
        forecast = StreamForecast(
            weights_mb=_FLUX_WEIGHTS_MB,
            reserve_mb=_VRAM_RESERVE_MB,
            free_now_mb=_FREE_WITH_SIBLINGS_MB,
            free_if_alone_mb=_DEVICE_TOTAL_VRAM_MB - _PER_PROCESS_OVERHEAD_MB,  # 15087
            free_after_model_evict_mb=_DEVICE_TOTAL_VRAM_MB - 2 * _PER_PROCESS_OVERHEAD_MB,  # 13799: 2 contexts fit
            wants_whole_card=verdict.cannot_co_reside,
        )
        assert forecast.fits_coresident is False
        assert forecast.fits_after_model_evict is True
        assert forecast.fits_alone is True
        assert forecast.needs_exclusive_residency is True
        assert forecast.needs_process_count_reduction is False  # dropping sibling models is enough
        assert forecast.streams_unavoidably is False

    def test_flux_fp8_needs_sole_residency_when_contexts_overcommit(self) -> None:
        """The blind spot: high instantaneous free yet contexts structurally over-commit the card.

        At admit the idle siblings' contexts have not allocated, so ``free_now`` reads ~15GB, but four
        process contexts mean the model needs sibling *processes* stopped, not just their models evicted.
        The structural floor must catch this even though ``free_now`` looks ample. The sole residency itself
        comes from the dominance verdict.
        """
        verdict = _card16_flux_dominance()
        assert verdict.rung is DominanceRung.CANNOT_CO_RESIDE
        forecast = StreamForecast(
            weights_mb=_FLUX_WEIGHTS_MB,
            reserve_mb=_VRAM_RESERVE_MB,
            free_now_mb=15000.0,  # deceptively high: the idle siblings' contexts have not allocated yet
            free_if_alone_mb=_DEVICE_TOTAL_VRAM_MB - _PER_PROCESS_OVERHEAD_MB,  # 15087
            free_after_model_evict_mb=_DEVICE_TOTAL_VRAM_MB
            - 4 * _PER_PROCESS_OVERHEAD_MB,  # 11223: contexts over-commit
            wants_whole_card=verdict.cannot_co_reside,
        )
        assert forecast.fits_coresident is False  # structural floor overrides the high instantaneous reading
        assert forecast.fits_after_model_evict is False  # evicting models does not free the contexts
        assert forecast.fits_alone is True
        assert forecast.needs_exclusive_residency is True
        # Sole residency is the remedy here, so the partial process-count reduction is not also demanded.
        assert forecast.needs_process_count_reduction is False
        assert forecast.streams_unavoidably is False

    def test_flux_fp16_streams_even_alone(self) -> None:
        """fp16 Flux is too big for a 16GB card even alone: unavoidable streaming, not exclusive residency."""
        forecast = StreamForecast(
            weights_mb=_FLUX_FP16_WEIGHTS_MB,
            reserve_mb=_VRAM_RESERVE_MB,
            free_now_mb=_FREE_WITH_SIBLINGS_MB,
            free_if_alone_mb=_DEVICE_TOTAL_VRAM_MB - _PER_PROCESS_OVERHEAD_MB,
            free_after_model_evict_mb=_DEVICE_TOTAL_VRAM_MB - 4 * _PER_PROCESS_OVERHEAD_MB,
        )
        assert forecast.needs_exclusive_residency is False
        assert forecast.needs_process_count_reduction is False
        assert forecast.streams_unavoidably is True

    def test_unknown_or_cold_start_never_blocks(self) -> None:
        """An unknown weight estimate or absent telemetry forecasts co-resident, so it never blocks a load."""
        unknown_weights = StreamForecast(
            weights_mb=None,
            reserve_mb=2048,
            free_now_mb=57,
            free_if_alone_mb=15000,
            free_after_model_evict_mb=11223,
        )
        assert unknown_weights.fits_coresident is True
        assert unknown_weights.needs_exclusive_residency is False
        assert unknown_weights.needs_process_count_reduction is False
        cold = StreamForecast(
            weights_mb=11500,
            reserve_mb=2048,
            free_now_mb=None,
            free_if_alone_mb=15000,
            free_after_model_evict_mb=11223,
        )
        assert cold.fits_coresident is True

    def test_predict_job_weight_uses_baseline_seed(self) -> None:
        """The weight estimate comes from the baseline's resident-weight seed, None for an unknown baseline."""
        job = make_job_pop_response(_FLUX_MODEL)
        assert predict_job_weight_mb(job, "flux_1") == _FLUX_WEIGHTS_MB
        assert predict_job_weight_mb(job, "definitely-not-a-baseline") is None
        assert predict_job_weight_mb(job, None) is None

    def test_forecast_end_to_end_requires_teardown_then_converges(self) -> None:
        """End to end: four processes' contexts force a teardown; after it, the reduced count fits (converges).

        This is the property that stops the teardown looping forever: keying the structural floor off the
        *live* process count means once siblings are stopped the same model re-forecasts as co-resident.
        """
        job = make_job_pop_response(_FLUX_MODEL)
        # Unmeasured-marginal (WDDM) host: each context charged the full first-context overhead, which is what
        # forces the four-context teardown here. An unmeasured marginal now seeds a small constant, so it is
        # pinned to the per-process overhead to reproduce the over-count under test.
        before = forecast_weight_streaming(
            job,
            "flux_1",
            free_now_mb=15000.0,
            total_vram_mb=_DEVICE_TOTAL_VRAM_MB,
            per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
            num_inference_processes=4,
            configured_reserve_floor_mb=float(_VRAM_RESERVE_MB),
            marginal_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
        )
        assert before.needs_process_count_reduction is True
        # The reserve is the activation working set (peak ~14000 - weights 11500 = 2500 MB), not the flat
        # 2048 floor, so Flux needs sole residency: (16375 - 11500 - 2500) // 1288 == 1, down to one process.
        assert before.max_resident_processes() == 1

        after = forecast_weight_streaming(
            job,
            "flux_1",
            free_now_mb=float(_DEVICE_TOTAL_VRAM_MB - _PER_PROCESS_OVERHEAD_MB),
            total_vram_mb=_DEVICE_TOTAL_VRAM_MB,
            per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
            num_inference_processes=1,
            configured_reserve_floor_mb=float(_VRAM_RESERVE_MB),
            marginal_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
        )
        assert after.needs_process_count_reduction is False
        assert after.fits_coresident is True

    def test_reserve_covers_activation_working_set_not_flat_floor(self) -> None:
        """The forecast reserve is the model's activation working set, not the flat configured floor.

        Flux's per-step activations grow with resolution and pass the ~2 GB reserve floor well before the
        card's own limit. A weights-plus-flat-reserve forecast judges Flux co-resident, and the sampling step
        then drives free VRAM to zero and spills activations to host RAM. The reserve must reflect the
        activation-inclusive peak, so a job whose working set clears the floor raises it and one below it
        does not.
        """
        heavy = make_job_pop_response(_FLUX_MODEL, width=1024, height=1024)
        forecast = forecast_weight_streaming(
            heavy,
            "flux_1",
            free_now_mb=15000.0,
            total_vram_mb=_DEVICE_TOTAL_VRAM_MB,
            per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
            num_inference_processes=1,
            configured_reserve_floor_mb=float(_VRAM_RESERVE_MB),
        )
        assert forecast.reserve_mb > float(_VRAM_RESERVE_MB)

        # The floor is a floor, not a ceiling: the smaller job's working set is genuinely under it, and the
        # reserve settles at the operator's figure rather than being talked up by a per-baseline constant.
        light = make_job_pop_response(_FLUX_MODEL, width=512, height=512)
        light_forecast = forecast_weight_streaming(
            light,
            "flux_1",
            free_now_mb=15000.0,
            total_vram_mb=_DEVICE_TOTAL_VRAM_MB,
            per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
            num_inference_processes=1,
            configured_reserve_floor_mb=float(_VRAM_RESERVE_MB),
        )
        assert light_forecast.reserve_mb == float(_VRAM_RESERVE_MB)
        assert light_forecast.reserve_mb < forecast.reserve_mb

    def test_safety_on_gpu_charge_lowers_current_achievable_free(self) -> None:
        """A safety-on-GPU process is charged against the *current* achievable free (free_after_model_evict).

        Stopping idle inference siblings cannot reclaim it, so it must lower that figure. It does NOT lower
        free_if_alone (the ceiling), since claiming the whole card for a heavy model moves safety off-GPU too.
        Safety is priced by its own whole-process charge (weights plus context), not by a bare context
        marginal, so the figure the forecast subtracts is the one the arbiter and the placement policy
        charge for the same process.
        """
        job = make_job_pop_response(_FLUX_MODEL)
        kwargs = {
            "free_now_mb": 15000.0,
            "total_vram_mb": _DEVICE_TOTAL_VRAM_MB,
            "per_process_overhead_mb": _PER_PROCESS_OVERHEAD_MB,
            "num_inference_processes": 2,
            "configured_reserve_floor_mb": float(_VRAM_RESERVE_MB),
            "marginal_process_overhead_mb": _PER_PROCESS_OVERHEAD_MB,
        }
        without_safety = forecast_weight_streaming(job, "flux_1", safety_context_charge_mb=0.0, **kwargs)
        with_safety = forecast_weight_streaming(
            job,
            "flux_1",
            safety_context_charge_mb=SAFETY_GPU_LOAD_CHARGE_MB,
            **kwargs,
        )
        # The ceiling (sole residency, safety off) is unchanged...
        assert with_safety.free_if_alone_mb == without_safety.free_if_alone_mb
        # ...but the current floor drops by safety's whole-process charge.
        assert with_safety.free_after_model_evict_mb is not None
        assert without_safety.free_after_model_evict_mb is not None
        assert (
            with_safety.free_after_model_evict_mb
            == without_safety.free_after_model_evict_mb - SAFETY_GPU_LOAD_CHARGE_MB
        )


def _storm_bridge_data() -> Mock:
    """Bridge data for the budget-on, whole-card-residency-on, multi-model, 16GB configuration."""
    return make_mock_bridge_data(
        enable_vram_budget=True,
        whole_card_exclusive_residency=True,
        vram_reserve_mb=_VRAM_RESERVE_MB,
        ram_reserve_mb=_RAM_RESERVE_MB,
        vram_per_process_overhead_mb=0,
        overbudget_exclusive_mode=True,
        safety_on_gpu=True,
        image_models_to_load=[_RESIDENT_SD15, _RESIDENT_SDXL, _FLUX_MODEL],
        max_threads=1,
    )


def _build_storm_scheduler() -> tuple[InferenceScheduler, ProcessMap, JobTracker, object, object]:
    """Two idle sibling processes resident with SD/SDXL, device-free at the ~57MB a Flux load leaves.

    Each process context is charged the overhead measured on the live box. The dominance verdict prices Flux's
    seed beside that context, which leaves no room on the card, so Flux is on rung 2.
    """
    proc_sd15 = make_mock_process_info(1, model_name=_RESIDENT_SD15, state=HordeProcessState.WAITING_FOR_JOB)
    proc_sdxl = make_mock_process_info(2, model_name=_RESIDENT_SDXL, state=HordeProcessState.WAITING_FOR_JOB)
    for proc in (proc_sd15, proc_sdxl):
        proc.total_vram_mb = _DEVICE_TOTAL_VRAM_MB
        proc.vram_usage_mb = _DEVICE_TOTAL_VRAM_MB - _FREE_WITH_SIBLINGS_MB
    process_map = ProcessMap({1: proc_sd15, 2: proc_sdxl})

    bridge_data = _storm_bridge_data()
    bridge_data.vram_per_process_overhead_mb = _PER_PROCESS_OVERHEAD_MB
    job_tracker = JobTracker()
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        bridge_data=bridge_data,
        max_concurrent=1,
        max_inference=2,
        model_metadata=_flux_model_metadata(),
    )
    return scheduler, process_map, job_tracker, proc_sd15, proc_sdxl


class TestWholeCardExclusiveResidency:
    """A Flux head whose weights would stream co-resident must get sole residency before it loads."""

    async def test_flux_head_reserves_whole_card_instead_of_streaming(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A forecast-streaming head is marked exclusive and evicts siblings, not admitted co-resident.

        Admitting Flux alongside the resident SD/SDXL models (device-free ~57MB) would let ComfyUI stream
        its weights, and the slow sampling would trip the hang-grader. Instead the scheduler forecasts the
        streaming, marks the job exclusive (suppressing sibling staging), evicts the idle resident siblings,
        and defers the preload until the device clears.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, _process_map, job_tracker, proc_sd15, proc_sdxl = _build_storm_scheduler()
        _assert_flux_on_rung_two(scheduler)
        head_job = make_job_pop_response(_FLUX_MODEL)
        await track_popped_job_async(job_tracker, head_job)

        # The preload is deferred this cycle: the device is not yet clear for a full-resident Flux load.
        admitted = scheduler.preload_models()

        assert admitted is False, "Flux must not be admitted co-resident at ~57MB free (it would stream)"
        assert job_tracker.is_admitted_exclusive(head_job) is True, "the head must be reserved exclusive early"
        assert HordeControlFlag.UNLOAD_MODELS_FROM_VRAM in {
            proc_sd15.last_control_flag,
            proc_sdxl.last_control_flag,
        }, "the resident siblings must be evicted to clear the card"
        # The siblings were NOT given a competing preload while the whole-card job is reserved.
        assert HordeControlFlag.PRELOAD_MODEL not in {
            proc_sd15.last_control_flag,
            proc_sdxl.last_control_flag,
        }


def _build_context_overcommit_scheduler(
    num_processes: int = 4,
    *,
    max_inference: int | None = None,
) -> tuple[InferenceScheduler, ProcessMap, JobTracker]:
    """Idle, model-free inference processes whose *contexts* over-commit the card (free still reads high).

    This is the blind spot: at admit time the siblings are idle (no model) and free VRAM reads ample
    because their CUDA contexts have not yet allocated, but loading a heavy model would collapse free once
    those contexts materialise. The budget must read the structural floor, not the deceptively-high instant.
    """
    procs: dict[int, object] = {}
    for pid in range(1, num_processes + 1):
        proc = make_mock_process_info(pid, model_name=None, state=HordeProcessState.WAITING_FOR_JOB)
        proc.total_vram_mb = _DEVICE_TOTAL_VRAM_MB
        proc.vram_usage_mb = _PER_PROCESS_OVERHEAD_MB  # device reads ~15GB free: one context's worth used
        procs[pid] = proc
    # The real worker with safety_on_gpu=True always has a safety process; its CUDA context is charged
    # against free_after_model_evict (stopping idle inference siblings cannot reclaim it), so the forecast's
    # structural floor reflects the genuine device commitment rather than reading deceptively high.
    procs[0] = make_mock_process_info(
        0,
        model_name=None,
        state=HordeProcessState.WAITING_FOR_JOB,
        process_type=HordeProcessType.SAFETY,
    )
    procs[0].total_vram_mb = _DEVICE_TOTAL_VRAM_MB
    procs[0].vram_usage_mb = _PER_PROCESS_OVERHEAD_MB
    process_map = ProcessMap(procs)

    job_tracker = JobTracker()
    bridge_data = make_mock_bridge_data(
        enable_vram_budget=True,
        whole_card_exclusive_residency=True,
        vram_reserve_mb=_VRAM_RESERVE_MB,
        ram_reserve_mb=_RAM_RESERVE_MB,
        vram_per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,  # config override so the test is deterministic
        overbudget_exclusive_mode=True,
        safety_on_gpu=True,
        image_models_to_load=[_FLUX_MODEL],
        max_threads=1,
    )
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        bridge_data=bridge_data,
        max_concurrent=1,
        max_inference=max_inference if max_inference is not None else num_processes,
    )
    return scheduler, process_map, job_tracker


_DRAINED_COOLDOWN_SECONDS = 180
"""The residency cooldown of the drained-residency tests, longer than the minimum hold."""
_INSIDE_THE_MINIMUM_HOLD_SECONDS = 30.0
"""An age at which a rung-2 grant is still inside its minimum hold window."""
_PAST_THE_MINIMUM_HOLD_SECONDS = 100.0
"""An age at which a rung-2 grant is past its minimum hold window and inside the tests' cooldown."""
_SECOND_WHOLE_CARD_MODEL = "a second model that needs the whole card"
_OTHER_CARD_MODEL = "a model that only the other card serves"


def _grant_drained_teardown(
    scheduler: InferenceScheduler,
    *,
    granted_seconds_ago: float,
    jobs_dispatched: int,
    device_index: int | None = None,
) -> WholeCardResidency:
    """Record a rung-2 grant for the Flux model with its cooldown running, as after the model's jobs have drained.

    ``jobs_dispatched`` jobs of the model are recorded as dispatched under the grant, as the dispatch commit
    records them.
    """
    scheduler._runtime_config.bridge_data.whole_card_residency_cooldown_seconds = _DRAINED_COOLDOWN_SECONDS
    now = time.time()
    ledger = scheduler._whole_card_ledger
    ledger.record_grant(
        device_index,
        model=_FLUX_MODEL,
        forecast=None,
        cooldown_until=now + _DRAINED_COOLDOWN_SECONDS,
        now=now - granted_seconds_ago,
        rung=DominanceRung.CANNOT_CO_RESIDE,
    )
    for _ in range(jobs_dispatched):
        ledger.note_job_dispatched(device_index, model=_FLUX_MODEL)
    return ledger.state_for(device_index)


def _retain_a_released_teardown_copy(
    scheduler: InferenceScheduler,
    lane: HordeProcessInfo,
    *,
    device_index: int | None = None,
) -> HordeProcessInfo:
    """Leave the Flux model on ``lane`` as the retained copy of a rung-2 residency that has been released."""
    lane.loaded_horde_model_name = _FLUX_MODEL
    lane.retained_resident_model = _FLUX_MODEL
    _grant_drained_teardown(
        scheduler,
        granted_seconds_ago=_PAST_THE_MINIMUM_HOLD_SECONDS,
        jobs_dispatched=1,
        device_index=device_index,
    )
    scheduler._whole_card_ledger.record_restore(device_index, now=time.time())
    return lane


def _vram_unloads_sent_to(lane: HordeProcessInfo) -> list[HordeControlModelMessage]:
    """Return the VRAM unload commands sent down ``lane``'s pipe, in order."""
    return [
        call.args[0]
        for call in lane.pipe_connection.send.call_args_list
        if isinstance(call.args[0], HordeControlModelMessage)
        and call.args[0].control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
    ]


def _fail_unless_the_growth_hold_declined(scheduler: InferenceScheduler, head: ImageGenerateJobPopResponse) -> None:
    """Fail the test's precondition unless the latest preload pass declined ``head`` for the growth hold."""
    admission = scheduler.preload_admission_for_job(head)
    if admission is None or admission.decision is not AdmissionDecision.DEFER_VRAM_GROWTH_HOLD:
        pytest.fail(f"precondition: the growth hold declined the head's preload, not {admission}")


def _card_serving(models: list[str]) -> Mock:
    """Return a card config that serves ``models`` and does not exclude a job on any other axis."""
    config = make_mock_bridge_data(max_threads=1)
    config.image_models_to_load = models
    config.max_pixels = 5_000_000
    config.nsfw = True
    return config


def _build_two_card_scheduler(
    *,
    second_card_models: list[str],
    first_card_sibling_model: str | None = None,
) -> tuple[InferenceScheduler, ProcessMap, JobTracker]:
    """Build a two-card scheduler whose card 0 serves Flux and the SDXL model, with one idle lane on each card.

    Card 0's lane holds the Flux model. Card 1 serves ``second_card_models``, and its lane does not hold a model. With
    ``first_card_sibling_model``, card 0 has a second idle lane that holds that model.
    """
    card_runtimes = {
        0: make_test_card_runtimes(
            device_indices=(0,),
            config=_card_serving([_FLUX_MODEL, _RESIDENT_SDXL]),
            total_vram_mb=float(_DEVICE_TOTAL_VRAM_MB),
        )[0],
        1: make_test_card_runtimes(
            device_indices=(1,),
            config=_card_serving(second_card_models),
            total_vram_mb=float(_DEVICE_TOTAL_VRAM_MB),
        )[1],
    }
    process_map = ProcessMap(
        {
            1: make_mock_process_info(1, model_name=_FLUX_MODEL, device_index=0),
            2: make_mock_process_info(2, model_name=None, device_index=1),
        },
    )
    if first_card_sibling_model is not None:
        process_map[3] = make_mock_process_info(3, model_name=first_card_sibling_model, device_index=0)
    job_tracker = JobTracker()
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        bridge_data=make_mock_bridge_data(
            enable_vram_budget=True,
            whole_card_exclusive_residency=True,
            image_models_to_load=[_FLUX_MODEL, _RESIDENT_SDXL, *second_card_models],
            max_threads=1,
        ),
        max_concurrent=2,
        max_inference=4,
        card_runtimes=card_runtimes,
    )
    scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
    return scheduler, process_map, job_tracker


class TestWholeCardSiblingTeardown:
    """When sibling process *contexts* (not their models) over-commit the card, stop idle siblings."""

    async def test_flux_head_stops_idle_siblings_to_reclaim_contexts(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The new fix: a whole-card model whose siblings' contexts over-commit triggers a process teardown.

        Evicting sibling models cannot free a ~1GB-per-process CUDA context (only the process exiting can),
        so the scheduler reduces the live inference-process count to the largest that still fits the model's
        weights plus reserve, and marks the job exclusive. ``free_now`` reads ~15GB here (idle contexts not yet
        allocated), so a forecast keyed only on the instant would wrongly admit it co-resident.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)
        # Activation-inclusive peak == weights + 2500 MB working set, so the reserve is 2500 (above the floor)
        # and Flux needs sole residency: (16375 - 11500 - 2500) // 1288 == 1.
        monkeypatch.setattr(
            resource_budget,
            "predict_job_sampling_vram_mb",
            lambda job, baseline: _FLUX_WEIGHTS_MB + 2500,
        )

        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=4)
        # Unmeasured-marginal (WDDM) host: the sibling contexts each cost the full first-context overhead,
        # which is what over-commits the card here. Pin the marginal to it since an unmeasured marginal now
        # seeds a smaller constant that would not force the teardown.
        scheduler.set_measured_marginal_overhead_mb(_PER_PROCESS_OVERHEAD_MB)
        # Stub the lifecycle scaler so the test asserts the call and returns an int the scheduler can log.
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=1)

        head_job = make_job_pop_response(_FLUX_MODEL)
        await track_popped_job_async(job_tracker, head_job)

        admitted = scheduler.preload_models()

        assert admitted is False, "the whole-card head must defer until the device is cleared"
        assert job_tracker.is_admitted_exclusive(head_job) is True
        # Flux needs the whole card: teardown all the way down to one inference process. The shrink is tagged
        # with the whole-card model so it spares that head's holder (and stops queued-model siblings), and with
        # the slot this preload will load into, which carries no model yet and so the tag cannot reach.
        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(
            1, device_index=None, protected_model=_FLUX_MODEL, spared_process_id=1
        )
        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL

    async def test_siblings_restored_after_whole_card_job_drains(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Once the torn-down model is neither pending nor in progress, the process count is grown back."""
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        # Torn-down state: only two processes live but the configured ceiling is four.
        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=4)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=4)
        # Simulate the state left after a teardown whose exclusive job has since completed and drained.
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(4, device_index=None)
        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_restore_held_while_torn_down_model_still_queued(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Back-to-back whole-card jobs must not thrash: hold the restore while the model is still queued."""
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=4)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=4)
        head_job = make_job_pop_response(_FLUX_MODEL)
        await track_popped_job_async(job_tracker, head_job)
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL

    async def test_restore_releases_a_residency_that_can_no_longer_converge(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A residency whose model has no holder and no route to one is released, not retained.

        Retention is justified by the residency's own queued work being about to run on it. That justification
        fails when the model is staged and resident nowhere, nothing is loading it, and the undispatched head
        is a different model: the preload pass serves the head, the head is barred from loading by this very
        residency, and the queue can neither converge the residency nor drain it.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=4)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=4)
        head_job = make_job_pop_response("CyberRealistic Pony")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).established_at = time.time() - 600.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(4, device_index=None)
        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_restore_releases_an_unconvergeable_residency_despite_a_pending_exclusive_admit(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A pending exclusive admit for the residency's model does not keep a residency that has no holder.

        The pending exclusive job is exactly the work with no route to a holder, and its standing claim on the
        card is what bars every other head, so counting it as "still serving" would hold the card for nothing.
        Only a job actually sampling keeps the residency.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=4)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=4)
        head_job = make_job_pop_response("CyberRealistic Pony")
        await track_popped_job_async(job_tracker, head_job)
        flux_job = make_job_pop_response(_FLUX_MODEL)
        await track_popped_job_async(job_tracker, flux_job)
        job_tracker.mark_admitted_exclusive(flux_job)
        assert job_tracker.has_exclusive_job_in_progress(None)
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).established_at = time.time() - 600.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(4, device_index=None)
        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_restore_retains_a_residency_whose_model_still_has_a_holder(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Control: with the model resident on a live slot the residency can still run, so it is retained."""
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=4)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=4)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        head_job = make_job_pop_response("CyberRealistic Pony")
        await track_popped_job_async(job_tracker, head_job)
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).established_at = time.time() - 600.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL

    async def test_restore_held_through_cooldown_then_restores(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """After the heavy job drains, the residency is held for the configured cooldown, then restored.

        The cooldown batches churn: a burst of whole-card jobs reuses one residency instead of each
        triggering a teardown/restore + safety cycle.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=4)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=4)
        scheduler._runtime_config.bridge_data.whole_card_residency_cooldown_seconds = 300
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL

        # Drained (no job queued/in progress) but still inside the cooldown -> hold the residency.
        scheduler._whole_card_ledger.state_for(None).cooldown_until = time.time() + 300
        scheduler._restore_siblings_after_whole_card()
        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL

        # Cooldown elapsed -> restore concurrency.
        scheduler._whole_card_ledger.state_for(None).cooldown_until = time.time() - 1
        scheduler._restore_siblings_after_whole_card()
        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(4, device_index=None)
        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_a_drained_residency_yields_to_a_waiting_head_whose_model_is_not_loaded(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A drained residency past its minimum hold is released for a queued head whose model is not loaded.

        The head's model cannot load while the residency stands, so the head never becomes resident by waiting.
        Holding the card through the cooldown for it idles the card with an accepted job in the queue.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        scheduler._runtime_config.bridge_data.whole_card_residency_cooldown_seconds = 180
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        await track_popped_job_async(job_tracker, make_job_pop_response("CyberRealistic Pony"))
        now = time.time()
        state = scheduler._whole_card_ledger.state_for(None)
        state.model = _FLUX_MODEL
        state.established_at = now - 120.0
        state.min_hold_until = now - 30.0
        state.cooldown_until = now + 180.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(2, device_index=None)
        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_a_drained_residency_inside_its_minimum_hold_keeps_a_waiting_head_out(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Control: inside the minimum hold a waiting head of another model does not end the residency."""
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        scheduler._runtime_config.bridge_data.whole_card_residency_cooldown_seconds = 180
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        await track_popped_job_async(job_tracker, make_job_pop_response("CyberRealistic Pony"))
        now = time.time()
        state = scheduler._whole_card_ledger.state_for(None)
        state.model = _FLUX_MODEL
        state.established_at = now - 30.0
        state.min_hold_until = now + 60.0
        state.cooldown_until = now + 180.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL

    async def test_a_drained_residency_without_a_waiting_head_keeps_its_cooldown(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Control: when the queue is empty a drained residency past its minimum hold is held through the cooldown."""
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)

        scheduler, process_map, _job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        scheduler._runtime_config.bridge_data.whole_card_residency_cooldown_seconds = 180
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        now = time.time()
        state = scheduler._whole_card_ledger.state_for(None)
        state.model = _FLUX_MODEL
        state.established_at = now - 120.0
        state.min_hold_until = now - 30.0
        state.cooldown_until = now + 180.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL

    async def test_a_drained_residency_that_ran_a_job_yields_inside_the_minimum_hold_window(self) -> None:
        """A residency that ran a job and drained is released for a queued head whose model is not loaded.

        The grant is still inside the minimum hold window. The window protects a teardown that has not served
        a job, and this one has run a job, so the head does not wait for the window or the cooldown.
        """
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        _grant_drained_teardown(scheduler, granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS, jobs_dispatched=1)

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(2, device_index=None)
        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_a_drained_residency_that_ran_a_job_yields_to_a_head_loaded_on_the_sibling_lane(self) -> None:
        """A residency that ran a job and drained is released for a head whose model the sibling lane holds.

        The grant is inside the minimum hold window. The residency has run a job, so the head does not wait for the
        rest of the window.
        """
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        process_map[2].loaded_horde_model_name = _RESIDENT_SDXL
        await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        _grant_drained_teardown(scheduler, granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS, jobs_dispatched=1)

        scheduler._restore_siblings_after_whole_card()

        assert scheduler._whole_card_ledger.state_for(None).model is None

    async def test_a_drained_residency_that_ran_no_job_is_held_for_its_minimum_hold_then_released(self) -> None:
        """A residency that has not run a job keeps a queued head out for the minimum hold, and no longer.

        The hold is disclosed once while it is what keeps the head out.
        """
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=0,
        )

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert state.model == _FLUX_MODEL
        assert scheduler._min_hold_disclosed == {None: _FLUX_MODEL}

        state.min_hold_until = time.time() - 1.0
        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(2, device_index=None)
        assert state.model is None
        assert scheduler._min_hold_disclosed == {}

    async def test_a_drained_residency_that_ran_a_job_keeps_its_cooldown_with_nothing_queued(self) -> None:
        """Control: without a queued head a residency that ran a job is held through its cooldown.

        The minimum hold is not disclosed, since the hold does not keep a head out.
        """
        scheduler, process_map, _job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=1,
        )

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert state.model == _FLUX_MODEL
        assert scheduler._min_hold_disclosed == {}

    async def test_a_residency_still_serving_keeps_a_head_of_another_model_out(self) -> None:
        """Control: a residency with a job of its model still queued is kept, and its cooldown is refreshed."""
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=1,
        )
        state.cooldown_until = time.time() + 1.0

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert state.model == _FLUX_MODEL
        assert state.cooldown_until >= time.time() + _DRAINED_COOLDOWN_SECONDS - 5.0

    async def test_a_head_waiting_for_its_auxiliary_files_does_not_release_a_drained_residency(self) -> None:
        """A queued head that still waits for a LoRA is passed over, and releases the residency once it is ready.

        Such a job cannot take a lane when the card is released, so the release would only idle the card. The
        residency's own model can still be popped and served while the files download.
        """
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        scheduler._process_lifecycle.scale_inference_processes = Mock(return_value=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        head = make_job_pop_response(_RESIDENT_SDXL, loras=[LorasPayloadEntry(name="a LoRA still downloading")])
        await track_popped_job_async(job_tracker, head)
        if not job_tracker.job_requires_aux_preparation(head):
            pytest.fail("precondition: the head waits for its auxiliary files")
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=1,
        )

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert state.model == _FLUX_MODEL

        mark_job_aux_prepared(job_tracker, head)
        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_called_once_with(2, device_index=None)
        assert state.model is None

    async def test_on_two_cards_a_head_whose_model_is_not_loaded_does_not_release_a_drained_residency(self) -> None:
        """On two cards a drained residency is held through its cooldown for a head whose model is not loaded.

        The re-entry cooldown does not pace the released model's return on such a host, so a release for a head
        that still has to load could be followed at once by a job that tears the card down again. The residency
        has run a job and is past its minimum hold, and neither ends the cooldown there.
        """
        scheduler, _process_map, job_tracker = _build_two_card_scheduler(second_card_models=[_OTHER_CARD_MODEL])
        await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_PAST_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=1,
            device_index=0,
        )

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert state.model == _FLUX_MODEL

    async def test_on_two_cards_a_head_loaded_on_the_cards_lane_releases_only_after_the_minimum_hold(self) -> None:
        """On two cards a head loaded on a free lane of the residency's card releases it after the minimum hold.

        Inside the hold the residency is kept although it has run a job, and the hold is disclosed. A job
        dispatched under the grant ends the hold only where the released model's return is paced.
        """
        scheduler, _process_map, job_tracker = _build_two_card_scheduler(
            second_card_models=[_OTHER_CARD_MODEL],
            first_card_sibling_model=_RESIDENT_SDXL,
        )
        await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=1,
            device_index=0,
        )

        scheduler._restore_siblings_after_whole_card()

        assert state.model == _FLUX_MODEL
        assert scheduler._min_hold_disclosed == {0: _FLUX_MODEL}

        state.min_hold_until = time.time() - 1.0
        scheduler._restore_siblings_after_whole_card()

        assert state.model is None
        assert scheduler._min_hold_disclosed == {}

    async def test_on_two_cards_a_head_loaded_on_another_card_does_not_release_this_cards_residency(self) -> None:
        """On two cards a head that only the other card serves, loaded on that card's free lane, is served there."""
        scheduler, process_map, job_tracker = _build_two_card_scheduler(second_card_models=[_OTHER_CARD_MODEL])
        process_map[2].loaded_horde_model_name = _OTHER_CARD_MODEL
        await track_popped_job_async(job_tracker, make_job_pop_response(_OTHER_CARD_MODEL))
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_PAST_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=1,
            device_index=0,
        )

        scheduler._restore_siblings_after_whole_card()

        scheduler._process_lifecycle.scale_inference_processes.assert_not_called()
        assert state.model == _FLUX_MODEL

    async def test_a_queued_head_that_demands_the_card_releases_the_residency_and_is_rate_limited(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A drained residency yields to a head of another whole-card model, and the limiter bounds the rotation.

        The head's establishment starts from a card without a grant, so the establish-rate limiter applies to it.
        The second establishment in the window is granted and the third is deferred.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)
        monkeypatch.setattr(
            resource_budget,
            "predict_job_sampling_vram_mb",
            lambda job, baseline: _FLUX_WEIGHTS_MB + 2500,
        )
        scheduler, _process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=4)
        scheduler.set_measured_marginal_overhead_mb(_PER_PROCESS_OVERHEAD_MB)
        scale = Mock(return_value=1)
        scheduler._process_lifecycle.scale_inference_processes = scale
        scheduler._runtime_config.bridge_data.whole_card_residency_cooldown_seconds = _DRAINED_COOLDOWN_SECONDS
        ledger = scheduler._whole_card_ledger

        async def serve_the_head_then_queue(next_model: str) -> None:
            """Record the head's job as dispatched and finished, then queue a job for ``next_model``."""
            head = job_tracker.undispatched_head()
            if head is None or not ledger.holds_model_on_card(head.model, None):
                pytest.fail(f"precondition: the card is held for the head's model. {ledger.state_for(None)}")
            ledger.note_job_dispatched(None, model=head.model)
            await job_tracker.drop_pending_inference(head)
            await track_popped_job_async(job_tracker, make_job_pop_response(next_model))

        await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))
        scheduler.preload_models()
        if len(ledger.state_for(None).establishments) != 1:
            pytest.fail("precondition: the first head established the residency")
        await serve_the_head_then_queue(_SECOND_WHOLE_CARD_MODEL)
        scale.reset_mock()

        scheduler.preload_models()

        assert ledger.state_for(None).model == _SECOND_WHOLE_CARD_MODEL
        assert len(ledger.state_for(None).establishments) == _ESTABLISH_WINDOW_LIMIT
        assert ledger.teardown_release_counts() == {_FLUX_MODEL: 1}
        # The release regrows the pool and the head's establishment shrinks it again in the same pass.
        assert [call.args[0] for call in scale.call_args_list] == [4, 1]

        await serve_the_head_then_queue(_FLUX_MODEL)
        scheduler.preload_models()

        assert ledger.state_for(None).model is None, "the third establishment in the window is deferred"
        assert ledger.governor_deferred_head(None, now=time.time()) == _FLUX_MODEL
        assert len(ledger.state_for(None).establishments) == _ESTABLISH_WINDOW_LIMIT
        assert ledger.teardown_release_counts() == {_FLUX_MODEL: 1, _SECOND_WHOLE_CARD_MODEL: 1}

    async def test_a_dispatch_under_the_grant_is_recorded_on_the_ledger(self) -> None:
        """The dispatch commit records a job of the held model against the grant, and not a job of another model."""
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        process_map[2].loaded_horde_model_name = _RESIDENT_SDXL
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=0,
        )
        other_job = await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))
        flux_job = await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))

        await scheduler._commit_dispatch(NextJobAndProcess(next_job=other_job, process_with_model=process_map[2]))

        assert state.jobs_dispatched == 0

        await scheduler._commit_dispatch(NextJobAndProcess(next_job=flux_job, process_with_model=process_map[1]))

        assert flux_job in job_tracker.jobs_in_progress
        assert state.jobs_dispatched == 1

    async def test_a_dispatch_that_fails_to_send_is_not_recorded_on_the_ledger(self) -> None:
        """A job whose start command does not reach the lane has not run, so the minimum hold still applies."""
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        process_map[1] = make_mock_process_info(1, model_name=_FLUX_MODEL, safe_send_returns=False)
        state = _grant_drained_teardown(
            scheduler,
            granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS,
            jobs_dispatched=0,
        )
        flux_job = await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))

        await scheduler._commit_dispatch(NextJobAndProcess(next_job=flux_job, process_with_model=process_map[1]))

        assert flux_job not in job_tracker.jobs_in_progress
        assert state.jobs_dispatched == 0

    async def test_a_dispatch_without_a_grant_ends_the_released_teardown_record(self) -> None:
        """A job of a released teardown's model that is dispatched without a new grant ends the release record.

        The record marks a copy usable by a job only after a new establishment. A dispatch without a grant
        shows that the copy serves a job in place, so the lane is not reported as holding a left-behind copy.
        """
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=1, max_inference=2)
        process_map[1].loaded_horde_model_name = _FLUX_MODEL
        ledger = scheduler._whole_card_ledger
        _grant_drained_teardown(scheduler, granted_seconds_ago=_INSIDE_THE_MINIMUM_HOLD_SECONDS, jobs_dispatched=1)
        ledger.record_restore(None, now=time.time())
        if scheduler.released_teardown_copies().process_ids != frozenset({1}):
            pytest.fail("precondition: the lane holds the copy left by the released residency")
        flux_job = await track_popped_job_async(job_tracker, make_job_pop_response(_FLUX_MODEL))

        await scheduler._commit_dispatch(NextJobAndProcess(next_job=flux_job, process_with_model=process_map[1]))

        assert ledger.released_teardown_model(None) is None
        assert scheduler.released_teardown_copies().process_ids == frozenset()
        assert ledger.state_for(None).model is None

    async def test_a_growth_hold_on_the_heads_preload_asks_back_a_released_residencys_copy(self) -> None:
        """When the growth hold declines the head's preload, the released residency's retained copy is unloaded.

        The copy leaves the device through the retention eviction, so the ledger counts it as returned unused and
        tracks the unload until the card shows the room. The lane still records the model, which stays in host RAM, so
        the lane is still reported as holding a left-behind copy.
        """
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=2)
        copy_lane = _retain_a_released_teardown_copy(scheduler, process_map[1])
        scheduler.set_vram_growth_hold(0, True)
        head = await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))

        scheduler.preload_models()

        _fail_unless_the_growth_hold_declined(scheduler, head)
        unloads = _vram_unloads_sent_to(copy_lane)
        assert [message.horde_model_name for message in unloads] == [_FLUX_MODEL]
        assert copy_lane.retained_resident_model is None
        assert scheduler.retention.pending_eviction_process_ids() == frozenset({copy_lane.process_id})
        assert scheduler.retention.evicted_unused == 1
        assert scheduler.retention.revokes == 0
        assert scheduler.released_teardown_copies().process_ids == frozenset({copy_lane.process_id})

        scheduler.preload_models()

        assert len(_vram_unloads_sent_to(copy_lane)) == 1, "a later pass does not unload the same copy again"

    async def test_a_released_residencys_copy_stays_while_nothing_is_queued(self) -> None:
        """With nothing queued the released copy stays on the card, so the model's next job does not reload it."""
        scheduler, process_map, _job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=2)
        copy_lane = _retain_a_released_teardown_copy(scheduler, process_map[1])
        scheduler.set_vram_growth_hold(0, True)

        scheduler.preload_models()

        assert _vram_unloads_sent_to(copy_lane) == []
        assert copy_lane.retained_resident_model == _FLUX_MODEL
        assert scheduler.retention.evicted_unused == 0

    async def test_a_growth_hold_does_not_ask_back_a_copy_that_no_released_residency_left(self) -> None:
        """A retained copy without a release record is left to the stale-hold sweep under a growth hold."""
        scheduler, process_map, job_tracker = _build_context_overcommit_scheduler(num_processes=2, max_inference=2)
        copy_lane = process_map[1]
        copy_lane.loaded_horde_model_name = _FLUX_MODEL
        copy_lane.retained_resident_model = _FLUX_MODEL
        scheduler.set_vram_growth_hold(0, True)
        head = await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))

        scheduler.preload_models()

        _fail_unless_the_growth_hold_declined(scheduler, head)
        assert _vram_unloads_sent_to(copy_lane) == []
        assert copy_lane.retained_resident_model == _FLUX_MODEL

    async def test_on_two_cards_a_growth_hold_does_not_ask_back_a_released_residencys_copy(self) -> None:
        """On a host with more than one card the released copy stays, since the model's next job can reuse it."""
        scheduler, process_map, job_tracker = _build_two_card_scheduler(second_card_models=[_OTHER_CARD_MODEL])
        copy_lane = _retain_a_released_teardown_copy(scheduler, process_map[1], device_index=0)
        scheduler.set_vram_growth_hold(0, True)
        head = await track_popped_job_async(job_tracker, make_job_pop_response(_RESIDENT_SDXL))

        scheduler.preload_models()

        _fail_unless_the_growth_hold_declined(scheduler, head)
        assert _vram_unloads_sent_to(copy_lane) == []
        assert copy_lane.retained_resident_model == _FLUX_MODEL

    def test_forecast_stops_charging_safety_once_paused(self) -> None:
        """Once safety is paused off-GPU, the forecast must stop charging it.

        If the forecast keeps subtracting the (now-freed) safety footprint while safety is paused, the
        structural floor (free_after_model_evict) stays below Flux's demand, so the whole-card branch defers
        Flux every tick forever and it never loads. The forecast must read the live pause state, not just the
        safety_on_gpu config.
        """
        scheduler, process_map, _job_tracker = _build_context_overcommit_scheduler(num_processes=1)
        scheduler.set_measured_marginal_overhead_mb(_PER_PROCESS_OVERHEAD_MB)
        process_map[0] = make_mock_process_info(
            0,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            process_type=HordeProcessType.SAFETY,
        )
        job = make_job_pop_response(_FLUX_MODEL)

        scheduler._process_lifecycle.is_safety_gpu_paused = False
        on_gpu = scheduler._forecast_streaming(job, "flux_1")
        scheduler._process_lifecycle.is_safety_gpu_paused = True
        paused = scheduler._forecast_streaming(job, "flux_1")

        # Pausing safety frees its whole device footprint, so the structural floor rises by that charge.
        assert on_gpu.free_after_model_evict_mb is not None
        assert paused.free_after_model_evict_mb == on_gpu.free_after_model_evict_mb + SAFETY_GPU_LOAD_CHARGE_MB

    def test_grace_suppresses_structural_wedge_during_establishment(self) -> None:
        """While a whole-card residency establishes, the intentionally-held queue is not a structural wedge.

        Regression for the save-our-ship soft reset that fired mid-setup: the establishment now cycles the
        safety process off-GPU (~20s) on top of the teardown and the ~11GB load, so the heavy head is
        deferred long enough to look like a sustained queue deadlock. The grace must suppress that, bounded
        so a residency that never loads still trips the supervisor.
        """
        scheduler, _process_map, _job_tracker = _build_context_overcommit_scheduler(num_processes=4)
        assert scheduler.whole_card_residency_grace_active() is False

        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).established_at = time.time()
        assert scheduler.whole_card_residency_grace_active() is True

        # Past the bounded grace window the suppression lifts (a genuinely-stuck residency trips the SOS).
        scheduler._whole_card_ledger.state_for(None).established_at = time.time() - (
            WHOLE_CARD_ESTABLISH_GRACE_SECONDS + 1.0
        )
        assert scheduler.whole_card_residency_grace_active() is False

        # The restore window is also covered: respawning siblings + cycling safety back on-GPU is churn
        # that must not read as a wedge either.
        scheduler._whole_card_ledger.state_for(None).model = None
        scheduler._whole_card_ledger.state_for(None).restore_at = time.time()
        assert scheduler.whole_card_residency_grace_active() is True
        scheduler._whole_card_ledger.state_for(None).restore_at = time.time() - (
            WHOLE_CARD_RESTORE_GRACE_SECONDS + 1.0
        )
        assert scheduler.whole_card_residency_grace_active() is False


class TestWholeCardResidencyState:
    """The status accessor must surface the posture heads-up and a held residency's live detail for the TUI."""

    def test_possible_when_feature_on_and_a_teardown_can_occur(self) -> None:
        """`possible` is true when the feature and budget are on and more than one inference process can run."""
        scheduler = _make_inference_scheduler(
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                whole_card_exclusive_residency=True,
                vram_reserve_mb=_VRAM_RESERVE_MB,
                ram_reserve_mb=_RAM_RESERVE_MB,
            ),
            max_inference=2,
        )
        scheduler._process_lifecycle.is_safety_gpu_paused = False

        state = scheduler.whole_card_residency_state()

        assert state.possible is True
        assert state.enabled is True
        assert state.active is False
        assert state.processes_max == 2

    def test_not_possible_when_feature_disabled(self) -> None:
        """With the feature off there is no heads-up, even on a multi-process worker."""
        scheduler = _make_inference_scheduler(
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                whole_card_exclusive_residency=False,
                vram_reserve_mb=_VRAM_RESERVE_MB,
                ram_reserve_mb=_RAM_RESERVE_MB,
            ),
            max_inference=4,
        )
        scheduler._process_lifecycle.is_safety_gpu_paused = False

        assert scheduler.whole_card_residency_state().possible is False

    def test_not_possible_single_process_without_safety_teardown(self) -> None:
        """One inference process and no safety-on-GPU means nothing to tear down, so no heads-up."""
        scheduler = _make_inference_scheduler(
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                whole_card_exclusive_residency=True,
                whole_card_residency_safety_off_gpu=False,
                safety_on_gpu=False,
                vram_reserve_mb=_VRAM_RESERVE_MB,
                ram_reserve_mb=_RAM_RESERVE_MB,
            ),
            max_inference=1,
        )
        scheduler._process_lifecycle.is_safety_gpu_paused = False

        assert scheduler.whole_card_residency_state().possible is False

    def test_possible_single_process_when_safety_can_move_off_gpu(self) -> None:
        """Even with one inference process, moving safety off-GPU is a teardown worth the heads-up."""
        scheduler = _make_inference_scheduler(
            bridge_data=make_mock_bridge_data(
                enable_vram_budget=True,
                whole_card_exclusive_residency=True,
                whole_card_residency_safety_off_gpu=True,
                safety_on_gpu=True,
                vram_reserve_mb=_VRAM_RESERVE_MB,
                ram_reserve_mb=_RAM_RESERVE_MB,
            ),
            max_inference=1,
        )
        scheduler._process_lifecycle.is_safety_gpu_paused = False

        assert scheduler.whole_card_residency_state().possible is True

    def test_active_state_reports_model_phase_and_forecast_numbers(self) -> None:
        """A held residency surfaces its model, establishing phase, target/ceiling, and forecast numbers."""
        scheduler = _make_inference_scheduler(bridge_data=_storm_bridge_data(), max_inference=2)
        scheduler._process_lifecycle.is_safety_gpu_paused = True
        forecast = StreamForecast(
            weights_mb=_FLUX_WEIGHTS_MB,
            reserve_mb=3700.0,
            free_now_mb=_FREE_WITH_SIBLINGS_MB,
            free_if_alone_mb=15087.0,
            free_after_model_evict_mb=12000.0,
            total_vram_mb=float(_DEVICE_TOTAL_VRAM_MB),
            per_process_overhead_mb=float(_PER_PROCESS_OVERHEAD_MB),
        )
        # Simulate the state _establish_whole_card_residency leaves: model reserved, forecast cached, grace running.
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.set_forecast(None, forecast)
        scheduler._whole_card_ledger.state_for(None).established_at = time.time()
        scheduler._whole_card_ledger.state_for(None).cooldown_until = time.time() + 45.0

        state = scheduler.whole_card_residency_state()

        assert state.active is True
        assert state.model == _FLUX_MODEL
        assert state.phase == "establishing"
        assert state.safety_paused is True
        assert state.processes_max == 2
        # (16375 - 11500 - 3700) // 1288 -> 0 -> floored to a single surviving (loading) process.
        assert state.processes_target == 1
        assert state.max_resident_processes == 1
        assert state.weights_mb == _FLUX_WEIGHTS_MB
        assert state.free_if_alone_mb == 15087.0
        assert state.cooldown_remaining_seconds is not None
        assert state.cooldown_remaining_seconds > 0

    def test_active_state_reports_the_standing_pop_claim(self) -> None:
        """A held residency that claims the offer says which model it is advertising, and for how long."""
        scheduler = _make_inference_scheduler(bridge_data=_storm_bridge_data(), max_inference=2)
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).established_at = time.time()

        state = scheduler.whole_card_residency_state()

        max_hold = scheduler._runtime_config.bridge_data.whole_card_residency_max_hold_seconds
        assert state.pop_claim_model == _FLUX_MODEL
        assert state.pop_claim_remaining_seconds is not None
        assert 0 < state.pop_claim_remaining_seconds <= max_hold
        assert state.pop_claim_release is None, "a standing claim has not ended, so nothing explains its end"

    def test_a_released_claim_reports_why_the_offer_widened(self) -> None:
        """Once the claim ends the snapshot carries which of its ends fired, so the widening is explained."""
        scheduler = _make_inference_scheduler(bridge_data=_storm_bridge_data(), max_inference=2)
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).established_at = time.time()
        # Disclose the standing claim, then let the empty-pop evidence end it: the run has to both reach its
        # count and cover its span, so the pops are spread over the window the ledger requires.
        scheduler._pop_claim_tracker.disclose_edge(scheduler.whole_card_pop_claim(), now=scheduler._clock())
        for _ in range(_POP_CLAIM_EMPTY_POP_RUN):
            scheduler.note_whole_card_pop_outcome(served=False)
        state = scheduler._whole_card_ledger.state_for(None)
        state.pop_claim_empty_pop_since -= _POP_CLAIM_EMPTY_POP_WINDOW_SECONDS + 1.0
        scheduler.note_whole_card_pop_outcome(served=False)
        scheduler._pop_claim_tracker.disclose_edge(scheduler.whole_card_pop_claim(), now=scheduler._clock())

        snapshot = scheduler.whole_card_residency_state()

        assert snapshot.pop_claim_model is None
        assert snapshot.pop_claim_remaining_seconds is None
        assert snapshot.pop_claim_release == WholeCardPopClaimRelease.NO_FURTHER_WORK.value

    def test_a_stale_release_stops_explaining_the_current_offer(self) -> None:
        """Past its visibility window the reason is dropped: an unclaimed offer is then the ordinary state."""
        scheduler = _make_inference_scheduler(bridge_data=_storm_bridge_data(), max_inference=2)
        scheduler._pop_claim_tracker._release = (
            WholeCardPopClaimRelease.MAXIMUM_HOLD,
            time.time() - (POP_CLAIM_RELEASE_VISIBLE_SECONDS + 1.0),
        )

        assert scheduler.whole_card_residency_state().pop_claim_release is None

    def test_phase_holding_after_establish_grace(self) -> None:
        """Once the establish grace elapses, an active residency reads as holding (serving), not establishing."""
        scheduler = _make_inference_scheduler(bridge_data=_storm_bridge_data(), max_inference=2)
        scheduler._process_lifecycle.is_safety_gpu_paused = False
        scheduler._whole_card_ledger.state_for(None).model = _FLUX_MODEL
        scheduler._whole_card_ledger.state_for(None).forecast = None
        scheduler._whole_card_ledger.state_for(None).established_at = time.time() - (
            WHOLE_CARD_ESTABLISH_GRACE_SECONDS + 1.0
        )

        state = scheduler.whole_card_residency_state()

        assert state.active is True
        assert state.phase == "holding"


# --- Regression: a moderate-weight checkpoint must NOT claim the whole card; high-res Flux must take it ---
#
# Both faults trace to one term: forecast reserve = max(base_floor, predict_job_sampling_vram_mb - weights),
# where the sampling-phase peak scales with width x height x batch. For a moderate-weight SDXL checkpoint
# that reserve balloons with batch and resolution and can flip the model into needs_exclusive /
# needs_process_count_reduction, so a model occupying a fraction of the card claims the whole device. For a high-res
# Flux fp8 job the same reserve can edge past free_if_alone and falsely mark it streams_unavoidably, so it
# skips the clean whole-card branch and is admitted co-resident into a zero-free hang. Exclusivity is gated
# on the persistent *weight* footprint (the weight-headroom gate) rather than the transient activation peak,
# and fits_alone is based on weights too.

_SDXL_BASELINE = "stable_diffusion_xl"
_FLUX_BASELINE = "flux_schnell"
# A representative 16GB topology: 4 inference processes plus the GPU-resident safety process.
_LIVE_NUM_PROCESSES = 4
_SDXL_MODEL = "CyberRealistic Pony"


def _live_forecast(
    model: str,
    baseline: str,
    *,
    free_now_mb: float,
    width: int,
    height: int,
    n_iter: int = 1,
) -> StreamForecast:
    """Build a forecast for the 16GB / 4-process + safety topology, with dims driving the real burden.

    Calls the real ``forecast_weight_streaming`` (and hence hordelib's ``estimate_job_burden``) so the
    activation peak is the genuine seeded figure, not a stub: these tests assert on the actual numbers the
    forecast produces.
    """
    job = make_job_pop_response(model, width=width, height=height, n_iter=n_iter)
    return forecast_weight_streaming(
        job,
        baseline,
        free_now_mb=free_now_mb,
        total_vram_mb=_DEVICE_TOTAL_VRAM_MB,
        per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
        num_inference_processes=_LIVE_NUM_PROCESSES,
        configured_reserve_floor_mb=float(_VRAM_RESERVE_MB),
        # Production-faithful: the live scheduler prices the GPU-resident safety process by its whole
        # device footprint, the same figure admission and placement charge, not by a bare context marginal.
        safety_context_charge_mb=SAFETY_GPU_LOAD_CHARGE_MB,
        # Production-faithful: the real scheduler sets this from the model's size tier, so an EXTRA_LARGE
        # baseline (Flux) takes the whole-card-intent branch as it does live. Without it Flux would be judged
        # purely on weight-dominance, which a roomy-context card no longer treats as needing the whole card.
        wants_whole_card=model_size_tier(model, baseline) >= ModelSizeTier.EXTRA_LARGE,
    )


class TestSdxlStaysCoResident:
    """An SDXL checkpoint (~4.9GB weights) must never claim the whole card, whatever its activation peak."""

    @pytest.mark.parametrize(
        ("width", "height", "n_iter"),
        [
            (1024, 1024, 2),  # square, batch 2
            (896, 1152, 2),  # portrait, batch 2
            (832, 1216, 2),  # taller portrait, batch 2
            (1024, 1024, 3),  # larger batch: activation reserve climbs past the structural floor
        ],
    )
    def test_sdxl_never_needs_exclusive_or_teardown(self, width: int, height: int, n_iter: int) -> None:
        """With siblings resident (low free) the forecast must keep SDXL co-resident, not claim the card.

        free_now is low because sibling SD/SDXL models are resident: the condition under which an
        activation-inflated reserve could otherwise flip SDXL to needs_exclusive / a process-count cut.
        """
        forecast = _live_forecast(
            _SDXL_MODEL,
            _SDXL_BASELINE,
            free_now_mb=2000.0,
            width=width,
            height=height,
            n_iter=n_iter,
        )
        assert forecast.needs_exclusive_residency is False
        assert forecast.needs_process_count_reduction is False
        assert forecast.streams_unavoidably is False

    def test_sdxl_fits_coresident_when_card_has_room(self) -> None:
        """On a card with healthy free VRAM an SDXL job simply loads co-resident (sanity, green both ways)."""
        forecast = _live_forecast(
            _SDXL_MODEL,
            _SDXL_BASELINE,
            free_now_mb=13000.0,
            width=1024,
            height=1024,
            n_iter=2,
        )
        assert forecast.fits_coresident is True
        assert forecast.needs_exclusive_residency is False


class TestFluxHighResTakesWholeCard:
    """High-res Flux fp8 fits the card alone, so it must take the whole-card path, not stream unavoidably."""

    @pytest.mark.parametrize(("width", "height"), [(1216, 1216), (1280, 1280)])
    def test_flux_highres_is_exclusive_not_unavoidable(self, width: int, height: int) -> None:
        """At >=1216^2 the activation reserve edges past free_if_alone, but the fp8 weights still fit alone."""
        forecast = _live_forecast(_FLUX_MODEL, _FLUX_BASELINE, free_now_mb=2000.0, width=width, height=height)
        assert forecast.streams_unavoidably is False, "fp8 Flux weights fit the card alone; only fp16 streams"
        assert forecast.needs_exclusive_residency is True


def _build_overhead_storm_scheduler(
    *,
    free_mb: float,
    resident_models: list[str],
    max_inference: int = 4,
) -> tuple[InferenceScheduler, ProcessMap, JobTracker]:
    """A storm scheduler with a configured per-process overhead so the weight-headroom gate is deterministic.

    Unlike ``_build_storm_scheduler`` (overhead 0, relying on a measured value), this pins
    ``vram_per_process_overhead_mb`` so ``StreamForecast._weights_dominant`` evaluates against a known
    ``total - 2*overhead`` ceiling. Sibling processes hold the given resident models; device-free reads
    ``free_mb``.
    """
    procs: dict[int, object] = {}
    for pid, model_name in enumerate(resident_models, start=1):
        proc = make_mock_process_info(pid, model_name=model_name, state=HordeProcessState.WAITING_FOR_JOB)
        proc.total_vram_mb = _DEVICE_TOTAL_VRAM_MB
        proc.vram_usage_mb = _DEVICE_TOTAL_VRAM_MB - free_mb
        procs[pid] = proc
    process_map = ProcessMap(procs)

    job_tracker = JobTracker()
    bridge_data = make_mock_bridge_data(
        enable_vram_budget=True,
        whole_card_exclusive_residency=True,
        vram_reserve_mb=_VRAM_RESERVE_MB,
        ram_reserve_mb=_RAM_RESERVE_MB,
        vram_per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
        overbudget_exclusive_mode=True,
        safety_on_gpu=True,
        image_models_to_load=resident_models,
        max_threads=1,
    )
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        bridge_data=bridge_data,
        max_concurrent=1,
        max_inference=max_inference,
        model_metadata=_flux_model_metadata(),
    )
    return scheduler, process_map, job_tracker


class TestSchedulerResidencyRouting:
    """End to end: the scheduler must route SDXL to normal reclaim and high-res Flux to the whole-card path."""

    async def test_sdxl_head_is_not_marked_exclusive(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An SDXL head on a busy card reclaims a sibling and loads co-resident; it never claims the device."""
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: 4900.0)
        monkeypatch.setattr(resource_budget, "predict_job_sampling_vram_mb", lambda job, baseline: 9517.0)

        scheduler, _process_map, job_tracker = _build_overhead_storm_scheduler(
            free_mb=2000.0,
            resident_models=[_RESIDENT_SD15, "Abyss OrangeMix"],
        )
        head_job = make_job_pop_response(_SDXL_MODEL, width=1024, height=1024, n_iter=2)
        await track_popped_job_async(job_tracker, head_job)

        scheduler.preload_models()

        assert job_tracker.is_admitted_exclusive(head_job) is False
        assert scheduler._whole_card_ledger.state_for(None).model is None
        assert scheduler.whole_card_residency_grace_active() is False

    async def test_flux_highres_head_establishes_whole_card(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A 1216^2 Flux head must take the whole-card branch, not fall through to a co-resident admit.

        An inflated reserve that marked this job streams_unavoidably would skip the whole-card branch
        (the ledger holds no model, no establishment grace) and admit it into a zero-free
        hang. The weight-based ``fits_alone`` routes it to sole residency instead.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)
        monkeypatch.setattr(resource_budget, "predict_job_sampling_vram_mb", lambda job, baseline: 15218.0)

        scheduler, _process_map, job_tracker = _build_overhead_storm_scheduler(
            free_mb=2000.0,
            resident_models=[_RESIDENT_SD15, _RESIDENT_SDXL],
        )
        _assert_flux_on_rung_two(scheduler)
        head_job = make_job_pop_response(_FLUX_MODEL, width=1216, height=1216)
        await track_popped_job_async(job_tracker, head_job)

        scheduler.preload_models()

        assert scheduler._whole_card_ledger.state_for(None).model == _FLUX_MODEL
        assert job_tracker.is_admitted_exclusive(head_job) is True
        assert scheduler.whole_card_residency_grace_active() is True


class TestHeavyHeadLoadGrace:
    """A genuinely-unservable heavy head admitted best-effort must not read as a structural wedge while it loads."""

    def test_grace_active_within_window_then_lifts(self) -> None:
        """The grace is bounded by ``HEAVY_HEAD_LOAD_GRACE_SECONDS`` so a head that never loads still trips SOS."""
        scheduler = _make_inference_scheduler(bridge_data=_storm_bridge_data(), max_inference=2)

        assert scheduler.heavy_head_load_grace_active() is False
        scheduler.head_admission.heavy_head_admitted_at = time.time()
        assert scheduler.heavy_head_load_grace_active() is True
        scheduler.head_admission.heavy_head_admitted_at = time.time() - (HEAVY_HEAD_LOAD_GRACE_SECONDS + 1.0)
        assert scheduler.heavy_head_load_grace_active() is False

    def test_assess_wedge_suppressed_during_heavy_head_load(self) -> None:
        """A sustained queue deadlock that would trip save-our-ship is suppressed while a heavy head loads.

        Mirrors the transient-wedge repro: a sustained queue deadlock is structural and would normally fault
        the queued backlog. While a heavy head is in its bounded load grace it must not, so the never-run jobs
        are not given up under the heavy head's establishment window.
        """
        pm = make_testable_process_manager()
        dispatcher = pm._message_dispatcher
        dispatcher._in_queue_deadlock = True
        dispatcher._last_queue_deadlock_detected_time = time.time() - 60.0
        assert pm._recovery_coordinator.assess_wedge() is True

        pm._inference_scheduler.head_admission.heavy_head_admitted_at = time.time()
        assert pm._recovery_coordinator.assess_wedge() is False


def _sole_residency_scheduler(
    *,
    free_mb: float,
    safety_paused: bool = True,
    max_inference: int = 4,
) -> tuple[InferenceScheduler, JobTracker, HordeProcessInfo]:
    """A scheduler already collapsed to a single (loading) inference process, safety cycled off-GPU.

    Mirrors the post-teardown state ("inference processes 3 -> 1 of 4, target 1"): the whole-card residency
    reduced the pool to its target of one process and moved safety off the card, but the heavy head still does
    not fit co-resident. The lone idle process holds a resident model that the head's preload would swap out.
    ``max_inference`` is the *ceiling* (4 here); the map holds only the one surviving process, so
    ``num_loaded_inference_processes()`` is 1.
    """
    proc = make_mock_process_info(1, model_name=_RESIDENT_SDXL, state=HordeProcessState.WAITING_FOR_JOB)
    proc.total_vram_mb = _DEVICE_TOTAL_VRAM_MB
    proc.vram_usage_mb = _DEVICE_TOTAL_VRAM_MB - free_mb
    process_map = ProcessMap({1: proc})
    job_tracker = JobTracker()
    bridge_data = make_mock_bridge_data(
        enable_vram_budget=True,
        whole_card_exclusive_residency=True,
        vram_reserve_mb=_VRAM_RESERVE_MB,
        ram_reserve_mb=_RAM_RESERVE_MB,
        vram_per_process_overhead_mb=_PER_PROCESS_OVERHEAD_MB,
        overbudget_exclusive_mode=True,
        safety_on_gpu=True,
        image_models_to_load=[_RESIDENT_SDXL, _FLUX_MODEL],
        max_threads=1,
    )
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        bridge_data=bridge_data,
        max_concurrent=1,
        max_inference=max_inference,
        model_metadata=_flux_model_metadata(),
    )
    # The residency has already cycled safety off-GPU, so its context is not on the card.
    scheduler._process_lifecycle.is_safety_gpu_paused = safety_paused
    return scheduler, job_tracker, proc


class TestWholeCardTerminalAdmit:
    """A whole-card model at its target sole residency that could not fit co-resident, now admitted not wedged.

    Reproduces a Flux.1-Schnell fp8 head with ``post_processing: False``: the scheduler tears the pool down to
    its target of one process for the heavy head, and once teardown is structurally exhausted and the card has
    drained the whole-card demand falls through to the ordinary measured arbiter evaluation. On a cleared card
    the weights are priced against a drained device, so the head admits (rather than deferring every tick until
    the queue wedges and save-our-ship soft-resets at the 120 s establish grace). The load is protected from
    wedge misdiagnosis by the whole-card establishment grace, not the over-budget heavy-head grace, so an
    ordinary within-capacity fit sets no over-budget marker. When a realistic baseline consumes the card the
    identity instead says no while the truthful device-free reading still physically holds the weights, and the
    admit takes the foreign-pressure fit-into-reality path, which does set the over-budget marker.
    """

    async def test_flux_at_target_residency_is_admitted_not_wedged_forever(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """At one live process the cleared card admits the head on the ordinary within-capacity fit path.

        Wedge geometry: weights 11500 + sampling peak 15218 -> reserve 3718, so weights + reserve (15218)
        exceed even ``free_if_alone`` (15087). ``fits_alone`` (weights + 2048 floor) is True, so this is a
        whole-card model (not streams-unavoidably); ``fits_coresident`` can never flip, even at one process.
        With the fixture baseline near zero the measured admission capacity comfortably holds the 11500 weights,
        so the admit is an ordinary fit: it sets no over-budget marker. Exclusive is still marked (the whole-card
        residency establishment marks it), and the establishment grace, not the heavy-head grace, protects the
        multi-gigabyte load from wedge misdiagnosis.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)
        monkeypatch.setattr(resource_budget, "predict_job_sampling_vram_mb", lambda job, baseline: 15218.0)

        scheduler, job_tracker, proc = _sole_residency_scheduler(free_mb=15007.0)
        _assert_flux_on_rung_two(scheduler)
        head_job = make_job_pop_response(_FLUX_MODEL, width=1216, height=1216)
        await track_popped_job_async(job_tracker, head_job)

        # The forecast at one live process is genuinely the unsatisfiable-teardown trap.
        forecast = scheduler._forecast_streaming(head_job, _FLUX_BASELINE)
        assert forecast.needs_exclusive_residency is True
        assert forecast.max_resident_processes() == 1  # already at target; no sibling left to stop

        admitted = any(scheduler.preload_models() for _ in range(30))

        # Teardown is structurally exhausted and the card has drained, so the head loads on the ordinary fit
        # path instead of deferring until the recovery supervisor soft-resets.
        assert admitted is True, "head must be admitted, not deferred until save-our-ship"
        assert proc.last_control_flag == HordeControlFlag.PRELOAD_MODEL
        # An ordinary within-capacity fit sets no over-budget marker; the establishment grace covers the load.
        assert job_tracker.is_admitted_over_budget(head_job) is False
        assert scheduler.whole_card_residency_grace_active() is True
        # The whole-card residency establishment still marks the head exclusive, independent of the admit path.
        assert job_tracker.is_admitted_exclusive(head_job) is True

    async def test_undrained_card_defers_no_premature_admit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Drain guard: at target residency but the card not yet drained, the head still defers (no OOM load).

        Right after the idle siblings' processes are stopped, their VRAM has not been returned to the driver,
        so the measurement reads low. ``fits_weights_now`` is False there, so the terminal admit must hold off
        (loading the multi-GB checkpoint into VRAM that is still occupied would fault the load itself).
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _FLUX_WEIGHTS_MB)
        monkeypatch.setattr(resource_budget, "predict_job_sampling_vram_mb", lambda job, baseline: 15218.0)

        # free_now is still low: the stopped siblings' VRAM has not been returned to the driver yet.
        scheduler, job_tracker, proc = _sole_residency_scheduler(free_mb=2000.0)
        _assert_flux_on_rung_two(scheduler)
        head_job = make_job_pop_response(_FLUX_MODEL, width=1216, height=1216)
        await track_popped_job_async(job_tracker, head_job)

        admitted = any(scheduler.preload_models() for _ in range(30))

        assert admitted is False
        assert proc.last_control_flag != HordeControlFlag.PRELOAD_MODEL
        assert job_tracker.is_admitted_over_budget(head_job) is False

    def test_teardown_exhausted_requires_target_safety_and_drain(self) -> None:
        """The whole-card load gate fires only at-target AND safety-settled AND the card drained."""
        drained = StreamForecast(
            weights_mb=_FLUX_WEIGHTS_MB,
            reserve_mb=3718.0,
            base_reserve_mb=float(_VRAM_RESERVE_MB),
            free_now_mb=15007.0,
            free_if_alone_mb=15087.0,
            free_after_model_evict_mb=15087.0,
            total_vram_mb=float(_DEVICE_TOTAL_VRAM_MB),
            per_process_overhead_mb=float(_PER_PROCESS_OVERHEAD_MB),
        )
        assert drained.max_resident_processes() == 1  # target is sole residency

        # At target (1 process), safety off-GPU, and drained -> exhausted: admit.
        at_target, _jt, _proc = _sole_residency_scheduler(free_mb=15007.0)
        assert at_target._whole_card_teardown_exhausted(drained) is True

        # Safety still on the card (this residency needs it off) -> not yet exhausted.
        at_target._process_lifecycle.is_safety_gpu_paused = False
        assert at_target._whole_card_teardown_exhausted(drained) is False

        # Card not drained yet (fits_weights_now False) -> not yet exhausted, even at target + safety settled.
        not_drained = StreamForecast(
            weights_mb=_FLUX_WEIGHTS_MB,
            reserve_mb=3718.0,
            base_reserve_mb=float(_VRAM_RESERVE_MB),
            free_now_mb=12000.0,
            free_if_alone_mb=15087.0,
            free_after_model_evict_mb=15087.0,
            total_vram_mb=float(_DEVICE_TOTAL_VRAM_MB),
            per_process_overhead_mb=float(_PER_PROCESS_OVERHEAD_MB),
        )
        drained_sched, _jt2, _proc2 = _sole_residency_scheduler(free_mb=12000.0)
        assert drained_sched._whole_card_teardown_exhausted(not_drained) is False

        # A sibling inference process is still up (current 2 > target 1) -> more teardown possible, defer.
        two_proc, _pmap, _jt3 = _build_overhead_storm_scheduler(
            free_mb=15007.0,
            resident_models=[_RESIDENT_SD15, _RESIDENT_SDXL],
        )
        two_proc._process_lifecycle.is_safety_gpu_paused = True
        assert two_proc._whole_card_teardown_exhausted(drained) is False

    def test_fits_weights_now_keys_on_measured_free_and_bounded_floor(self) -> None:
        """``fits_weights_now`` is the weight-headroom test against the *live* free, distinct from fits_alone."""
        base = {
            "weights_mb": _FLUX_WEIGHTS_MB,
            "reserve_mb": 3718.0,  # the activation-inclusive peak reserve
            "base_reserve_mb": float(_VRAM_RESERVE_MB),  # 2048 bounded weight floor
            "free_if_alone_mb": 15087.0,
            "free_after_model_evict_mb": 15087.0,
        }
        # free_now leaves weights + 2048 floor (13548) room but NOT weights + full 3718 reserve: keys on floor.
        fits = StreamForecast(free_now_mb=13800.0, **base)
        assert fits.fits_weights_now is True
        assert fits.fits_coresident is False  # the activation peak still does not fit at this free
        # Below weights + floor: the load itself would fault, so the gate is False.
        too_tight = StreamForecast(free_now_mb=13000.0, **base)
        assert too_tight.fits_weights_now is False
        assert too_tight.fits_alone is True  # structurally fits alone (keyed on free_if_alone, not free_now)
        # No measurement (cold start): not safe to load, so False.
        assert StreamForecast(free_now_mb=None, **base).fits_weights_now is False


# --- Regression: a 24GB 4090 at startup must not give a moderate SDXL head whole-card residency ---
#
# When the first job (a plain SDXL checkpoint) is popped while sibling inference processes are still
# PROCESS_STARTING, the clean *all-idle* baseline cannot be captured (a starting process is not
# WAITING_FOR_JOB), so the scheduler's idle-residency derivation of the per-additional-context marginal is
# unavailable. Without a marginal the forecast sizes free_after_model_evict as ``total - contexts *
# per_process_overhead``; on a 4090 the per-process overhead is the device-wide CUDA-runtime figure (~4.1GB,
# dominated by the one-time runtime), so 5 contexts manufacture a ~20GB phantom shortfall (free_after_model_
# evict collapses to ~3.5GB, below the SDXL checkpoint's ~4.9GB weights), ``needs_process_count_reduction``
# fires, and the scheduler reserves the whole card for a moderate model that ~20GB free would have co-resided.
#
# The accelerator probe's *directly measured* marginal (a second-context delta, ~455MB on a 4090) is hard
# data available from the first scheduling tick, so it covers exactly this startup window, before any sibling
# reaches idle. These tests inject that probe figure (set_measured_marginal_overhead_mb) and assert the head
# co-resides. The SDXL-stays-co-resident coverage elsewhere does not exercise this case: it pins a small
# (1288MB) overhead and never asserts on needs_process_count_reduction.

_DEVICE_TOTAL_VRAM_MB_4090 = 24074.0
# The first inference process's device-wide used VRAM at its memory report: dominated by the one-time CUDA
# runtime allocation, NOT a true per-additional-context cost. The forecast takes this as per_process_overhead.
_MEASURED_OVERHEAD_4090_MB = 4112.0
# The probe's measured marginal (second-context delta) on a 4090: the real cost of each additional inference
# context, ~9x smaller than the one-time-inclusive overhead.
_MEASURED_MARGINAL_4090_MB = 455.0
_SDXL_WEIGHTS_MB = 4900.0  # the registry seed for an SDXL checkpoint
_SDXL_SAMPLING_PEAK_MB = 8000.0  # -> reserve ~3100MB activation working set for a 1024x1024 SDXL job
_NUM_PROCESSES_4090 = 5


def _build_4090_startup_scheduler() -> tuple[InferenceScheduler, ProcessMap, JobTracker]:
    """Five inference processes on a 24GB 4090, ~20GB free, with siblings still starting (no idle baseline).

    Process 1 is up and idle (model-free), reporting the device-wide free; the other four are still
    PROCESS_STARTING, which is the startup window in which the first job is popped. While any process is not
    yet WAITING_FOR_JOB the clean all-contexts idle baseline cannot be captured; but the probe's directly
    measured marginal (injected here, as the manager does at startup) covers exactly this window, so the
    forecast sizes free_after_model_evict from the real per-context cost rather than overhead-times-N.
    """
    used_mb = _MEASURED_OVERHEAD_4090_MB  # ~4.1GB used: one context materialised, ~19962MB free
    procs: dict[int, object] = {}
    for pid in range(1, _NUM_PROCESSES_4090 + 1):
        state = HordeProcessState.WAITING_FOR_JOB if pid == 1 else HordeProcessState.PROCESS_STARTING
        proc = make_mock_process_info(pid, model_name=None, state=state)
        proc.total_vram_mb = _DEVICE_TOTAL_VRAM_MB_4090
        proc.vram_usage_mb = used_mb
        procs[pid] = proc
    process_map = ProcessMap(procs)

    job_tracker = JobTracker()
    bridge_data = make_mock_bridge_data(
        enable_vram_budget=True,
        whole_card_exclusive_residency=True,
        vram_reserve_mb=_VRAM_RESERVE_MB,
        ram_reserve_mb=_RAM_RESERVE_MB,
        vram_per_process_overhead_mb=_MEASURED_OVERHEAD_4090_MB,  # pin the measured figure for determinism
        overbudget_exclusive_mode=True,
        safety_on_gpu=False,
        image_models_to_load=[_SDXL_MODEL],
        max_threads=2,
    )
    scheduler = _make_inference_scheduler(
        process_map=process_map,
        job_tracker=job_tracker,
        bridge_data=bridge_data,
        max_concurrent=2,
        max_inference=_NUM_PROCESSES_4090,
    )
    scheduler._process_lifecycle.is_safety_gpu_paused = False
    # The manager feeds the probe's startup-measured marginal to the scheduler; with siblings still starting
    # this is the only marginal available, and it is what closes the startup-window phantom shortfall.
    scheduler.set_measured_marginal_overhead_mb(_MEASURED_MARGINAL_4090_MB)
    return scheduler, process_map, job_tracker


class TestSdxlStartupResidencyRace:
    """A moderate SDXL head on a 24GB card with ~20GB free must never be forced into whole-card residency."""

    def test_forecast_does_not_demand_teardown_at_startup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With the probe's measured marginal, the SDXL head co-resides at startup (no phantom teardown).

        Without a marginal the forecast would model free_after_model_evict as 24074 - 4112 - 4*4112 == 3514MB
        (below the 4900MB weights) and demand a sibling-process teardown. The probe's ~455MB marginal sizes it
        as 24074 - 4112 - 4*455 == 18142MB instead, so the ~4.9GB checkpoint co-resides; no teardown.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _SDXL_WEIGHTS_MB)
        monkeypatch.setattr(
            resource_budget,
            "predict_job_sampling_vram_mb",
            lambda job, baseline: _SDXL_SAMPLING_PEAK_MB,
        )

        scheduler, _process_map, _job_tracker = _build_4090_startup_scheduler()
        head_job = make_job_pop_response(_SDXL_MODEL, width=1024, height=1024, n_iter=1)

        forecast = scheduler._forecast_streaming(head_job, _SDXL_BASELINE)

        assert forecast.needs_exclusive_residency is False
        assert forecast.needs_process_count_reduction is False, (
            "a 4.9GB SDXL checkpoint with ~20GB free must co-reside, not demand a sibling-process teardown; "
            f"free_after_model_evict modeled as {forecast.free_after_model_evict_mb} MB is a phantom shortfall"
        )

    async def test_scheduler_does_not_reserve_whole_card_for_sdxl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """End to end: with the probe marginal the scheduler never reserves the whole card for SDXL at startup.

        A phantom shortfall would mark the head exclusive and record the SDXL model as the residency
        model, so the TUI would show the whole card reserved for it. With ~20GB free and the measured marginal,
        SDXL reclaims through the normal co-resident path and never claims the device.
        """
        monkeypatch.setattr(resource_budget, "predict_job_weight_mb", lambda job, baseline: _SDXL_WEIGHTS_MB)
        monkeypatch.setattr(
            resource_budget,
            "predict_job_sampling_vram_mb",
            lambda job, baseline: _SDXL_SAMPLING_PEAK_MB,
        )

        scheduler, _process_map, job_tracker = _build_4090_startup_scheduler()
        head_job = make_job_pop_response(_SDXL_MODEL, width=1024, height=1024, n_iter=1)
        await track_popped_job_async(job_tracker, head_job)

        scheduler.preload_models()

        assert scheduler._whole_card_ledger.state_for(None).model is None, "SDXL must not reserve the whole card"
        assert job_tracker.is_admitted_exclusive(head_job) is False
        assert scheduler.whole_card_residency_grace_active() is False
