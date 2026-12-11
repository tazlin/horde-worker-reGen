"""Shared fixtures for process management tests."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from unittest.mock import Mock

import pytest
from horde_model_reference import KNOWN_IMAGE_GENERATION_BASELINE
from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_model_reference.text_backend_names import TEXT_BACKENDS
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse, LorasPayloadEntry, TIPayloadEntry
from pydantic import JsonValue

from horde_worker_regen.alchemy_forms import AuxiliaryFetchNeeds
from horde_worker_regen.bridge_data.data_model import ModelPoolConfig
from horde_worker_regen.compute_mode import TextBackendAccelerator
from horde_worker_regen.process_management.config.runtime_config import RuntimeConfig
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger
from horde_worker_regen.process_management.ipc.api_sessions import ApiSessions
from horde_worker_regen.process_management.ipc.messages import HordeProcessState
from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle import owned_process_registry
from horde_worker_regen.process_management.lifecycle.horde_process import (
    MEMORY_REPORT_INTERVAL_SECONDS,
    HordeProcessType,
)
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.lifecycle.recovery_supervisor import RecoverySupervisor
from horde_worker_regen.process_management.lifecycle.worker_recovery_coordinator import (
    RecoveryDisposition,
    WorkerRecoveryCoordinator,
)
from horde_worker_regen.process_management.models.model_metadata import ModelMetadata
from horde_worker_regen.process_management.process_manager import (
    HordeWorkerProcessManager,
    MultiprocessingPrimitives,
    SystemResources,
)
from horde_worker_regen.process_management.resources.device_info import TorchDeviceInfo, TorchDeviceMap
from horde_worker_regen.process_management.resources.device_memory_source import DeviceMemoryReading, nvml_reading
from horde_worker_regen.process_management.resources.model_serviceability import (
    check_card_weight_budget,
    model_footprint_figures_for_baseline,
)
from horde_worker_regen.process_management.resources.reclaim_ladder import LadderCandidates
from horde_worker_regen.process_management.resources.resource_budget import CommittedReserveLedger
from horde_worker_regen.process_management.scheduling.governance.whole_card import WholeCardClaimPolicy
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler


@pytest.fixture(scope="session", autouse=True)
def _isolate_owned_process_registry(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point the durable owned-process registry at a throwaway dir for the whole session.

    Belt-and-suspenders behind the ``AI_HORDE_TESTING`` guard (which normally stops a test manager from
    building the registry at all): a real ``HordeWorkerProcessManager`` reaps orphaned child pids from
    ``.horde_worker_regen/owned_pids.json`` on startup and kills any still-alive match. Redirecting the
    registry's state dir to a temp path keeps it empty, so even a test that unsets the guard can never
    terminate a real process (for example a live worker's children sharing this working directory).
    """
    isolated_state_dir = tmp_path_factory.mktemp("owned_process_registry_state")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(owned_process_registry, "default_app_state_dir", lambda: isolated_state_dir)
        yield


async def run_scheduling_pass_with_dispatch_inert(scheduler: InferenceScheduler) -> None:
    """Run one governance tick then one ``run_scheduling_cycle`` with the dispatch half stubbed inert.

    Mirrors the control loop's ordering (the process manager drives ``run_governance_tick`` before the
    scheduling cycle) without starting inference or probing for a next job, so a test can assert on the
    governance and preload side effects of one pass in isolation.
    """

    async def _no_next_job(*args: object, **kwargs: object) -> None:
        return None

    async def _no_inference_started(*args: object, **kwargs: object) -> bool:
        return False

    scheduler.get_next_job_and_process = _no_next_job  # type: ignore[method-assign]
    scheduler.start_inference = _no_inference_started  # type: ignore[method-assign]
    scheduler.run_governance_tick()
    await scheduler.run_scheduling_cycle({})


async def track_popped_job_async(
    job_tracker: JobTracker,
    job: object,
    *,
    time_popped: float | None = None,
) -> ImageGenerateJobPopResponse:
    """Record a popped job in JobTracker using the async mutation API.

    If ``job`` is not already an ``ImageGenerateJobPopResponse``, this helper
    will coerce it into one using any compatible attributes found on the object.
    """
    if isinstance(job, ImageGenerateJobPopResponse):
        pop_response = job
    else:
        payload = getattr(job, "payload", None)

        def _coerce_int(value: object, default: int) -> int:
            if isinstance(value, bool):
                return int(value)
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                return int(value)
            if isinstance(value, str):
                try:
                    return int(value)
                except ValueError:
                    return default
            return default

        model = getattr(job, "model", "stable_diffusion") or "stable_diffusion"
        width = _coerce_int(getattr(payload, "width", 512), 512)
        height = _coerce_int(getattr(payload, "height", 512), 512)
        ddim_steps = _coerce_int(getattr(payload, "ddim_steps", 30), 30)
        n_iter = _coerce_int(getattr(payload, "n_iter", 1), 1)
        seed = getattr(payload, "seed", "42")
        prompt = getattr(payload, "prompt", "test prompt")

        loras = getattr(payload, "loras", None)
        if not isinstance(loras, list):
            loras = None

        r2_upload = getattr(job, "r2_upload", None)
        if r2_upload is not None and not isinstance(r2_upload, str):
            r2_upload = None

        pop_response = make_job_pop_response(
            model=str(model),
            width=width,
            height=height,
            ddim_steps=ddim_steps,
            n_iter=n_iter,
            seed=str(seed) if seed is not None else "42",
            prompt=str(prompt) if prompt is not None else "test prompt",
            loras=loras,
            r2_upload=r2_upload,
        )

    await job_tracker.record_popped_job(pop_response, time_popped=time_popped)
    return pop_response


def make_mock_job(
    *,
    model: str = "stable_diffusion",
    width: int = 512,
    height: int = 512,
    ddim_steps: int = 30,
    n_iter: int = 1,
    post_processing: list[str] | None = None,
    loras: list[LorasPayloadEntry] | None = None,
    control_type: str | None = None,
    hires_fix: bool = False,
    workflow: object | None = None,
) -> Mock:
    """Create a mock job with sensible defaults for testing.

    The returned mock has a ``.payload`` sub-mock with standard image-generation
    fields sufficient for megapixelstep calculation and job tracking. Callers
    can override or add any attribute after creation.
    """
    job = Mock()
    job.model = model
    job.payload.width = width
    job.payload.height = height
    job.payload.ddim_steps = ddim_steps
    job.payload.n_iter = n_iter
    default_post_processing: list[str] = []
    job.payload.post_processing = post_processing if post_processing is not None else default_post_processing
    default_loras: list[LorasPayloadEntry] = []
    job.payload.loras = loras if loras is not None else default_loras
    job.payload.control_type = control_type
    job.payload.hires_fix = hires_fix
    job.payload.workflow = workflow
    return job


async def mark_job_in_progress_async(job_tracker: JobTracker, job: object) -> None:
    """Mark a job as in-progress using the async mutation API."""
    await job_tracker.mark_inference_started(job)  # type: ignore[arg-type]


def mark_job_aux_prepared(job_tracker: JobTracker, job: ImageGenerateJobPopResponse) -> None:
    """Simulate the prefetch pipeline placing a job's auxiliary files and clearing its preparation gate.

    Drives the real preparation API (``record_aux_present`` for each LoRA/TI the job needs, as the download
    process's per-job presence report does, then ``mark_job_aux_prepared_if_ready``) so the job's aux-prepared
    flag transitions exactly as it does in production, without a live download process. The job must already be
    tracked. A job whose files are only partially seeded is left unprepared, matching the all-or-nothing gate.
    """
    if job.id_ is None:
        return
    for lora in job.payload.loras or []:
        job_tracker.record_aux_present(job.id_, lora.name, is_version=bool(lora.is_version), is_ti=False)
    for ti in job.payload.tis or []:
        job_tracker.record_aux_present(job.id_, ti.name, is_version=False, is_ti=True)
    job_tracker.mark_job_aux_prepared_if_ready(job.id_)


async def queue_job_for_safety_async(job_tracker: JobTracker, job_info: object) -> None:
    """Queue a completed job for safety checking via JobTracker."""
    await job_tracker.queue_for_safety(job_info)  # type: ignore[arg-type]


async def queue_job_for_submit_async(job_tracker: JobTracker, job_info: object) -> None:
    """Queue a completed job for submission via JobTracker."""
    await job_tracker.queue_for_submit(job_info)  # type: ignore[arg-type]


async def move_job_to_being_safety_checked_async(
    job_tracker: JobTracker,
    job_info: object,
    *,
    process_id: int | None = None,
    process_launch_identifier: int | None = None,
) -> None:
    """Move a job into the being-safety-checked collection via JobTracker.

    ``process_id``/``process_launch_identifier`` record which safety launch owns the check, as the
    orchestrator does when it dispatches one.
    """
    await queue_job_for_safety_async(job_tracker, job_info)
    await job_tracker.begin_safety_check(  # type: ignore[arg-type]
        job_info,
        process_id=process_id,
        process_launch_identifier=process_launch_identifier,
    )


async def add_job_fault_async(job_tracker: JobTracker, job_id: object, fault_entry: object) -> None:
    """Append a fault entry for a job via JobTracker."""
    await job_tracker.record_source_image_fault(job_id, fault_entry)  # type: ignore[arg-type]


def make_mock_bridge_data(**overrides: object) -> Mock:
    """Create a mock reGenBridgeData with sensible defaults.

    Any keyword argument overrides the corresponding attribute on the mock.
    """
    bd = Mock()
    bd.image_models_to_load = ["stable_diffusion"]
    bd.custom_models = []  # pyrefly: ignore - this field is required but not relevant to our tests, so we can just set it to an empty list
    bd.custom_model_records = {}
    bd.custom_model_ready_names = frozenset()
    bd.custom_model_issue_summaries = ()
    bd.custom_model_configured_count = 0
    bd.extra_model_directories = []
    bd.max_threads = 1
    bd.queue_size = 1
    bd.high_performance_mode = False
    bd.moderate_performance_mode = False
    bd.safety_on_gpu = False
    bd.nsfw = False
    bd.post_process_job_overlap = False
    bd.unload_models_from_vram_often = False
    bd.legacy_comfy_vram_unload = False
    bd.gpu_sampling_lease_enabled = False
    bd.gpu_sampling_lease_slots = None
    bd.gpu_sampling_lease_tail_overlap = True
    bd.gpu_sampling_lease_two_phase = False
    bd.vram_admission_noise_mb = None
    bd.measured_load_probe_seconds = 10
    bd.starved_head_lane_reclaim = True
    bd.starved_head_utilities_pause = True
    bd.whole_card_models = []
    # Multi-GPU config: default to the single-GPU shape (no per-card overrides, auto-detect all). An empty
    # dict (not a Mock) is required so the effective-config resolver returns the base config unchanged.
    bd.gpu_overrides = {}
    bd.gpu_device_indices = None
    bd.gpu_pop_balance_threshold = 0.5
    bd.standby_job_when_busy = True
    bd.cycle_process_on_model_change = False
    bd.enable_pipeline_disaggregation = False
    bd.very_fast_disk_mode = False
    bd.remove_maintenance_on_init = False
    bd.stats_output_frequency = 20.0
    bd.process_timeout = 120
    bd.inference_step_timeout = 60
    bd.inference_first_step_timeout = 120
    bd.contended_step_timeout = 120
    bd.overbudget_step_timeout = 120
    bd.overbudget_exclusive_mode = True
    bd.whole_card_residency_safety_off_gpu = True
    bd.whole_card_residency_cooldown_seconds = 0
    bd.whole_card_residency_max_hold_seconds = 180
    bd.whole_card_claim_policy = WholeCardClaimPolicy.WHEN_IT_PAYS
    bd.whole_card_claim_always_models = []
    bd.whole_card_low_earning_return_seconds = 180
    bd.large_model_switch_min_seconds = 0
    bd.large_model_reentry_cooldown_seconds = -1
    bd.unservable_model_fault_threshold = 3
    bd.unservable_model_cooldown_seconds = 900
    bd.idle_fill_threshold_seconds = 5
    bd.self_maintenance_fault_threshold = 6
    bd.self_maintenance_window_seconds = 600
    bd.self_maintenance_cooldown_seconds = 300
    bd.auto_clear_server_maintenance = True
    bd.post_processing_fault_breaker_enabled = True
    bd.post_processing_fault_threshold = 4
    bd.post_processing_fault_window_seconds = 1800
    bd.max_inference_attempts = 2
    bd.preload_timeout = 120
    bd.download_timeout = 120
    bd.post_process_timeout = 60
    bd.max_batch = 1
    bd.max_power = 8
    bd.exit_on_unhandled_faults = False
    bd.suppress_speed_warnings = True
    bd.capture_kudos_training_data = False
    bd.limited_console_messages = False
    # The SDK validates API keys as exactly 22 characters
    bd.api_key = "T" * 22
    bd.dreamer_worker_name = "test-worker"
    bd.dreamer = True
    bd.horde_model_stickiness = 0
    bd.blacklist = []  # pyrefly: ignore - this field is required but not relevant to our tests, so we can just set it to an empty list
    bd.require_upfront_kudos = False
    bd.allow_img2img = True
    bd.allow_inpainting = True
    bd.allow_unsafe_ip = False
    bd.allow_post_processing = True
    bd.post_processing_lane_available = True
    bd.auxiliary_fetch_needs = AuxiliaryFetchNeeds(post_processing=True, strip_background=True)
    bd.allow_controlnet = True
    bd.allow_sdxl_controlnet = True
    bd.extra_slow_worker = False
    bd.limit_max_steps = False
    bd.allow_lora = True
    bd.min_lora_disk_free_gb = 1.0
    bd.alchemist = False
    bd.alchemist_name = "test-alchemist"
    bd.alchemy_allow_concurrent = True
    bd.alchemy_max_concurrency = 1
    bd.alchemy_vram_headroom_mb = 2000
    bd.alchemy_ram_headroom_mb = 2048
    bd.alchemy_caption_enabled = False
    # The scribe role and its settings. Off by default, and read through ``scribe is True`` so that a
    # Mock's truthy attribute cannot give every mocked test a text flow.
    bd.scribe = False
    bd.scribe_name = "test-scribe"
    bd.kai_url = "http://localhost:5000"
    bd.max_length = 80
    bd.max_context_length = 1024
    bd.text_model = None
    bd.text_models_dir = None
    bd.text_model_name = None
    bd.text_threads = 1
    bd.text_generation_timeout_seconds = None
    bd.text_stall_seconds = 30.0
    bd.text_backend_kind = TEXT_BACKENDS.koboldcpp
    bd.text_backend_managed = False
    bd.text_backend_executable = None
    bd.text_backend_password = None
    bd.text_backend_accelerator = TextBackendAccelerator.AUTO
    bd.text_backend_port = 5001
    bd.text_gpu_layers = 99
    bd.text_gpu_device_index = None
    bd.aesthetic_scoring_enabled = True
    bd.forms = []
    bd.image_models_to_skip = None
    # A real (disabled) fixed-pool config, not an auto-Mock, so the manager and popper read a false
    # ``enabled`` flag and leave the pool wiring inert by default.
    bd.model_pool = ModelPoolConfig()
    bd.max_throughput_mode = False
    bd._loaded_from_env_vars = False
    bd.dry_run_skip_inference = False
    bd.dry_run_skip_safety = False
    bd.dry_run_skip_api = False
    bd.dry_run_inference_delay = 1.0
    for k, v in overrides.items():
        setattr(bd, k, v)
    return bd


def make_mock_sd_reference() -> dict[str, Mock]:
    """Create an empty stand-in for the stable diffusion model reference dict."""
    return {}


def make_test_runtime_config(
    bridge_data: Mock | None = None,
    **bridge_overrides: object,
) -> RuntimeConfig:
    """Create a RuntimeConfig wrapping a mock bridge data for testing."""
    if bridge_data is None:
        bridge_data = make_mock_bridge_data(**bridge_overrides)
    return RuntimeConfig(initial=bridge_data)  # type: ignore[arg-type]


def make_test_api_sessions(
    *,
    horde_client_session: object | None = None,
    aiohttp_session: object | None = None,
) -> ApiSessions:
    """Create an ApiSessions with optional mocked session handles."""
    sessions = ApiSessions()
    if horde_client_session is not None:
        sessions.set_horde_client_session(horde_client_session)  # type: ignore[arg-type]
    if aiohttp_session is not None:
        sessions.set_aiohttp_session(aiohttp_session)  # type: ignore[arg-type]
    return sessions


def make_test_model_metadata(
    reference: object | None = None,
) -> ModelMetadata:
    """Create a ModelMetadata, optionally pre-loaded with a reference."""
    metadata = ModelMetadata()
    if reference is not None:
        metadata.set_reference(reference)  # type: ignore[arg-type]
    return metadata


BELOW_RECOMMENDED_CARD_MARGIN_MB = 256.0
"""How far below the ``moss_image`` recommended minimum card the test card is.

Small enough that the card's weight budget still holds the seed's core weights.
"""


def moss_card_below_recommended_minimum_mb() -> float:
    """Return a card total below the ``moss_image`` recommended minimum card whose weight budget holds the weights.

    The total is derived from hordelib's seed, so a changed seed moves the card with it or fails the precondition
    instead of silently changing which rule a test exercises.
    """
    figures = model_footprint_figures_for_baseline(KNOWN_IMAGE_GENERATION_BASELINE.moss_image)
    assert figures is not None, "precondition: hordelib has a moss_image burden seed"
    total_vram_mb = figures.min_recommended_card_mb - BELOW_RECOMMENDED_CARD_MARGIN_MB
    budget = check_card_weight_budget(total_vram_mb=total_vram_mb, weight_mb=figures.weights_mb)
    assert budget.fits, (
        f"precondition: the moss_image core weights must pass the card's weight budget. {budget.reason()}"
    )
    return total_vram_mb


def make_job_pop_response(
    model: str = "stable_diffusion",
    *,
    width: int = 512,
    height: int = 512,
    ddim_steps: int = 30,
    n_iter: int = 1,
    sampler_name: str = "k_euler",
    seed: str = "42",
    prompt: str = "test prompt",
    loras: list[LorasPayloadEntry] | None = None,
    tis: list[TIPayloadEntry] | None = None,
    r2_upload: str | None = None,
    post_processing: list[str] | None = None,
    workflow: str | None = None,
    use_nsfw_censor: bool = False,
    hires_fix: bool = False,
) -> ImageGenerateJobPopResponse:
    """Create a real ImageGenerateJobPopResponse for testing."""
    job_id = uuid.uuid4()
    data: dict[str, JsonValue] = {
        "id": str(job_id),
        "ids": [str(job_id)],
        "model": model,
        "payload": {
            "prompt": prompt,
            "width": width,
            "height": height,
            "ddim_steps": ddim_steps,
            "n_iter": n_iter,
            "seed": seed,
            "sampler_name": sampler_name,
            "use_nsfw_censor": use_nsfw_censor,
        },
        "skipped": {},
        "source_processing": "txt2img",
    }
    if hires_fix:
        data["payload"]["hires_fix"] = True  # pyrefly: ignore - validated by pydantic
    if workflow is not None:
        data["payload"]["workflow"] = workflow  # pyrefly: ignore - validated by pydantic
    if post_processing is not None:
        data["payload"]["post_processing"] = post_processing  # pyrefly: ignore - validated by pydantic
    if loras is not None:
        data["payload"]["loras"] = loras  # pyrefly: ignore - type safety doesn't matter here; violations will be caught elsewhere
    if tis is not None:
        data["payload"]["tis"] = tis  # pyrefly: ignore - validated by pydantic
    if r2_upload is not None:
        data["r2_upload"] = r2_upload
    return ImageGenerateJobPopResponse(**data)  # pyrefly: ignore - type violations will be caught by pydantic


def make_test_system_resources(
    total_ram_bytes: int = 32 * 1024 * 1024 * 1024,
) -> SystemResources:
    """Create a SystemResources with fake hardware info."""
    device_map = TorchDeviceMap(
        root={
            0: TorchDeviceInfo(device_name="TestGPU", device_index=0, total_memory=8 * 1024 * 1024 * 1024),
        },
    )
    return SystemResources(total_ram_bytes=total_ram_bytes, device_map=device_map)


def make_test_mp_primitives(device_indices: tuple[int, ...] = (0,)) -> MultiprocessingPrimitives:
    """Create MultiprocessingPrimitives with mocks instead of real OS primitives.

    The GPU-concurrency semaphores are per-card maps; the default single fake card (index 0) mirrors the
    single-GPU test path. Pass more indices to exercise a multi-card layout.
    """
    process_message_queue = Mock()
    return MultiprocessingPrimitives(
        process_message_queue=process_message_queue,
        child_facing_queues=[process_message_queue],
        inference_semaphores={index: Mock() for index in device_indices},
        disk_lock=Mock(),
        vae_decode_semaphores={index: Mock() for index in device_indices},
        download_bandwidth_semaphore=Mock(),
    )


def make_test_card_runtimes(
    *,
    target_process_count: int = 2,
    device_indices: tuple[int, ...] = (0,),
    max_concurrent_inference: int = 1,
    config: object | None = None,
    kind: str = "cuda",
    mask_kind: str | None = None,
    total_vram_mb: float | None = 24576.0,
) -> dict[int, CardRuntime]:
    """Create a per-card runtime map with mock semaphores, for constructing a ProcessLifecycleManager.

    Defaults to the single-GPU shape (one card, index 0, unmasked). ``target_process_count`` is summed into
    the lifecycle's ``_max_inference_processes`` just as the real per-card plan is, so a test that wants N
    total inference processes on one card sets it to N. ``mask_kind`` is None by default (the byte-identical
    single-GPU path); set it to a backend kind to exercise the masked multi-GPU spawn path.
    """
    bridge_config = config if config is not None else make_mock_bridge_data()
    return {
        index: CardRuntime(
            device_index=index,
            kind=kind,
            config=bridge_config,  # pyrefly: ignore - a mock stands in for reGenBridgeData in tests
            total_vram_mb=total_vram_mb,
            inference_semaphore=Mock(),
            vae_decode_semaphore=Mock(),
            target_process_count=target_process_count,
            max_concurrent_inference=max_concurrent_inference,
            mask_kind=mask_kind,
        )
        for index in device_indices
    }


def make_testable_process_manager(
    bridge_data: Mock | None = None,
    stable_diffusion_reference: dict[str, Mock] | None = None,
    system_resources: SystemResources | None = None,
    mp_primitives: MultiprocessingPrimitives | None = None,
    device_free_mb: float | None = 24000.0,
    **bridge_overrides: object,
) -> HordeWorkerProcessManager:
    """Build a HordeWorkerProcessManager that can be constructed without torch/psutil/network.

    All external dependencies are replaced with mocks or test doubles. ``device_free_mb`` seeds the
    manager's truthful device-free reading for card 0 (the measured-truth admission identity's primary
    input) so admission-neutral tests are not deferred on a missing reading; pass a small figure to model
    VRAM pressure or None to model a card the parent has not read yet.
    """
    if bridge_data is None:
        bridge_data = make_mock_bridge_data(**bridge_overrides)
    if stable_diffusion_reference is None:
        stable_diffusion_reference = make_mock_sd_reference()
    if system_resources is None:
        system_resources = make_test_system_resources()
    if mp_primitives is None:
        mp_primitives = make_test_mp_primitives()

    mock_ctx = Mock()
    mock_model_ref_manager = Mock()

    process_manager = HordeWorkerProcessManager(
        ctx=mock_ctx,
        bridge_data=bridge_data,
        horde_model_reference_manager=mock_model_ref_manager,
        max_safety_processes=1,
        system_resources=system_resources,
        mp_primitives=mp_primitives,
        skip_api_init=True,
        stable_diffusion_reference=stable_diffusion_reference,
    )
    if device_free_mb is not None:
        process_manager._last_device_reading_by_device[0] = device_wide_reading(device_free_mb)
    # Pin the RAM admission gates to an ample host, mirroring the device-free seeding above: an unpinned
    # scheduler reads the suite machine's real free RAM through psutil, so a scenario admitting a heavy
    # model would pass on a large dev box and defer on a small CI runner regardless of the scenario's own
    # constructed state. Tests exercising RAM pressure install their own provider over this one. Commit is pinned
    # unreported for the same reason: a live read prices loads against the Windows machine running the suite.
    process_manager._inference_scheduler.set_available_ram_mb_provider(lambda: 65536.0)
    process_manager._inference_scheduler.set_available_commit_mb_provider(lambda: None)
    return process_manager


_DEFAULT_READING_TOTAL_MB = 24576.0
"""The card total a test reading carries when the test states only a free figure."""


def device_wide_reading(free_mb: float, total_mb: float | None = None) -> DeviceMemoryReading:
    """Return the reading an NVML-read card gives: ``free_mb`` free, device-wide.

    ``total_mb`` defaults to a 24 GB card, raised to ``free_mb`` where a test states more free than that.
    """
    return nvml_reading(
        free_mb=free_mb,
        total_mb=max(free_mb, _DEFAULT_READING_TOTAL_MB) if total_mb is None else total_mb,
    )


def device_wide_reading_provider(
    free_mb: Callable[[int], float | None],
    total_mb: Callable[[int], float | None] | None = None,
) -> Callable[[int], DeviceMemoryReading | None]:
    """Return a reading provider over a per-card free figure, for a test that states the card as a number.

    A card whose ``free_mb`` is None has no reading. ``total_mb`` supplies each card's total where the test
    states one.
    """

    def provider(device_index: int) -> DeviceMemoryReading | None:
        free = free_mb(device_index)
        if free is None:
            return None
        return device_wide_reading(free, None if total_mb is None else total_mb(device_index))

    return provider


def make_mock_process_info(
    process_id: int = 0,
    *,
    model_name: str | None = "stable_diffusion",
    state: HordeProcessState = HordeProcessState.WAITING_FOR_JOB,
    process_type: HordeProcessType = HordeProcessType.INFERENCE,
    device_index: int = 0,
    safe_send_returns: bool = True,
) -> HordeProcessInfo:
    """Create a real HordeProcessInfo with a mocked mp_process and pipe_connection.

    Uses real HordeProcessInfo so Pydantic models that require it (e.g. NextJobAndProcess)
    pass validation. ``device_index`` is the card the process is pinned to (0 on a single-GPU host).
    """
    mp_process = Mock()
    mp_process.is_alive.return_value = True
    # A started process has a real integer OS pid (and no exitcode yet); mirror that so HordeProcessInfo
    # captures an int os_pid rather than a Mock (the action ledger validates os_pid as int | None).
    mp_process.pid = 100000 + process_id
    mp_process.exitcode = None
    pipe_connection = Mock()
    if not safe_send_returns:
        pipe_connection.send.side_effect = Exception("mock send failure")

    proc = HordeProcessInfo(
        mp_process=mp_process,
        pipe_connection=pipe_connection,
        process_id=process_id,
        process_type=process_type,
        last_process_state=state,
        process_launch_identifier=0,
        device_index=device_index,
    )
    proc.loaded_horde_model_name = model_name
    return proc


def mark_ram_unload_settled(process_info: HordeProcessInfo) -> None:
    """Give a slot the evidence pair the stale-RAM reclaim requires of a retention candidate.

    That reclaim judges "the unload returned nothing" only against a memory report the child sampled at
    least one report interval *after* the unload was commanded, so a slot staged with neither stamp (or with
    a reading older than its unload) is not a candidate at all. This stamps the settled case: an unload, then
    a reading a full interval later.
    """
    unload_at = time.time() - MEMORY_REPORT_INTERVAL_SECONDS * 2
    process_info.last_ram_unload_requested_at = unload_at
    process_info.report_sampled_at = unload_at + MEMORY_REPORT_INTERVAL_SECONDS


def make_mock_model_reference_record(
    model_name: str = "stable_diffusion",
    description: str = "A test model",
    baseline: KNOWN_IMAGE_GENERATION_BASELINE = KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1,
    nsfw: bool = False,
    inpainting: bool | None = False,
) -> ImageGenerationModelRecord:
    """Create a mock ImageGenerationModelRecord with the given name."""
    return ImageGenerationModelRecord(
        name=model_name,
        baseline=baseline,
        nsfw=nsfw,
        description=description,
        inpainting=inpainting,
    )


@pytest.fixture()
def mock_job_pop_response() -> ImageGenerateJobPopResponse:
    """Create a concrete ImageGenerateJobPopResponse."""
    return make_job_pop_response(model="stable_diffusion")


@pytest.fixture()
def mock_horde_job_info(mock_job_pop_response: Mock) -> Mock:
    """Create a mock HordeJobInfo wrapping a pop response."""
    job_info = Mock()
    job_info.sdk_api_job_info = mock_job_pop_response
    job_info.state = None
    job_info.time_popped = 0.0
    job_info.time_to_generate = None
    job_info.censored = None
    job_info.job_image_results = None
    return job_info


@pytest.fixture()
def job_tracker() -> JobTracker:
    """Create a fresh JobTracker instance."""
    return JobTracker()


@pytest.fixture()
def mock_process_info() -> HordeProcessInfo:
    """Create a mock HordeProcessInfo."""
    return make_mock_process_info()


@pytest.fixture()
def process_manager() -> HordeWorkerProcessManager:
    """Create a testable HordeWorkerProcessManager with all external deps mocked."""
    return make_testable_process_manager()


class FakeClock:
    """A monotonic clock the test advances explicitly, so escalation timing is deterministic."""

    def __init__(self, now: float = 0.0) -> None:
        """Start the clock at ``now`` seconds."""
        self.now = now

    def __call__(self) -> float:
        """Return the current time, matching the ``Callable[[], float]`` clock contract."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Move the clock forward by ``seconds``."""
        self.now += seconds


def make_test_recovery_coordinator(
    *,
    job_tracker: JobTracker | None = None,
    clock: FakeClock | None = None,
    structural_wedge: bool = False,
    ready_lane: bool = True,
    lane_state: HordeProcessState = HordeProcessState.WAITING_FOR_JOB,
    head_block_reason_provider: Callable[[], str | None] | None = None,
    **scheduler_overrides: bool,
) -> WorkerRecoveryCoordinator:
    """Create a WorkerRecoveryCoordinator over a single inference lane with mocked collaborators.

    Every scheduler grace and hold defaults to inactive so a test asserts against exactly the condition
    it arranges. Pass a grace by name to activate it, for example
    ``whole_card_residency_grace_active=True``.

    Args:
        job_tracker: The tracker to wire in; a fresh one sharing ``clock`` when omitted.
        clock: Injectable monotonic clock shared by the coordinator, supervisor, and tracker.
        structural_wedge: What the message dispatcher's deadlock snapshot reports.
        ready_lane: Whether the process map contains an inference lane at all.
        lane_state: The lane's reported process state, so a test can present a slot that is running a job
            rather than idle.
        head_block_reason_provider: What the coordinator reads as the named constraint blocking the head.
            Omitted means "no reason is published", which is the unwired default.
        **scheduler_overrides: Scheduler predicate return values to override from their inactive default.

    Returns:
        A coordinator suitable for driving ``run_recovery_supervisor`` or the give-up path directly.
    """
    clock = clock if clock is not None else FakeClock()
    job_tracker = job_tracker if job_tracker is not None else JobTracker(clock=clock)

    process_map = ProcessMap(
        {1: make_mock_process_info(1, model_name=None, state=lane_state)} if ready_lane else {},
    )

    lifecycle = Mock()
    lifecycle._num_process_recoveries = 0
    lifecycle.has_pending_inference_starts.return_value = False
    lifecycle.pending_gpu_starts_backing_off.return_value = False
    lifecycle.has_pending_safety_starts.return_value = False
    lifecycle.quarantined_inference_slots = frozenset()
    lifecycle.num_inference_slots_retired = 0
    lifecycle.safety_pool_failing = False
    lifecycle.safety_pool_start_failing = False

    dispatcher = Mock()
    dispatcher.get_deadlock_snapshot.return_value.indicates_structural_wedge.return_value = structural_wedge

    scheduler = Mock()
    scheduler_defaults: dict[str, bool] = {
        "head_model_materializing": False,
        "whole_card_residency_grace_active": False,
        "whole_card_governor_defer_active": False,
        "heavy_head_load_grace_active": False,
        "dispatch_hold_liveness_active": False,
        "ram_reclaim_cycle_grace_active": False,
        "governance_healthy_but_held": False,
        "unload_post_process_models_from_vram": False,
    }
    scheduler_defaults.update(scheduler_overrides)
    for predicate_name, predicate_value in scheduler_defaults.items():
        getattr(scheduler, predicate_name).return_value = predicate_value
    # No reclaim candidates by default, so a test asserts against exactly the escalation it arranges. A test of
    # the constructive remedy cursor overrides this with the candidates it wants offered.
    scheduler.build_reclaim_ladder_candidates.return_value = LadderCandidates(device_index=None)
    scheduler.head_reclaim_shortfall_mb.return_value = None

    bridge_data = make_mock_bridge_data(max_threads=1, preload_timeout=150.0)

    return WorkerRecoveryCoordinator(
        state=WorkerState(),
        runtime_config=make_test_runtime_config(bridge_data=bridge_data),
        job_tracker=job_tracker,
        process_map=process_map,
        process_lifecycle=lifecycle,
        message_dispatcher=dispatcher,
        inference_scheduler=scheduler,
        action_ledger=ActionLedger(),
        reserve_ledger=CommittedReserveLedger(),
        bridge_data_provider=lambda: bridge_data,
        max_inference_processes_provider=lambda: 1,
        terminal_recovery_callback=lambda: RecoveryDisposition.RESTART_PROCESS,
        head_block_reason=head_block_reason_provider or (lambda: None),
        recovery_supervisor=RecoverySupervisor(clock=clock),
        clock=clock,
    )
