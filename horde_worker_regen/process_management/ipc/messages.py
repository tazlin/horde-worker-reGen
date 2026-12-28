"""Contains messages (and associated helper types) used for communication between the main process and the child processes."""  # noqa: E501

from __future__ import annotations

import enum
from enum import StrEnum, auto
from typing import ClassVar

from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import (
    GenMetadataEntry,
    ImageGenerateJobPopResponse,
)
from horde_sdk.ai_horde_api.consts import METADATA_TYPE
from horde_sdk.ai_horde_api.fields import GenerationID
from hordelib.metrics import DownloadEvent, JobPhaseMetrics
from loguru import logger
from pydantic import BaseModel, Field, model_validator

from horde_worker_regen.alchemy_forms import AuxiliaryFetchNeeds
from horde_worker_regen.process_management.ipc.supervisor_channel import DownloadStatusSnapshot
from horde_worker_regen.process_management.models.download_scheduler import DownloadPriorityPolicy
from horde_worker_regen.utils.image_utils import ImageEncoding

HOST_COMMIT_FAILED_INFO = "host-commit-failed"
"""Marker placed in a failed model-load report's ``info`` when the host refused to commit the checkpoint mapping.

It is a host memory condition at map time. The parent neither counts it
against the model nor replaces the process, which holds nothing half-loaded."""

AUX_RESOLVE_FAILED_INFO = "aux-resolve-failed"
"""Marker placed in a faulted inference result's ``info`` when a child cannot resolve a job's auxiliary files.

The parent's download process places a job's auxiliary (LoRa/TI) files on disk before the job becomes
dispatchable, so an unresolved file at inference time indicates a raced eviction between prefetch and
dispatch. The child faults the job retryably with this marker (its model kept resident); the parent's
prefetch reconcile sweep re-requests the file and re-admits the job, so the race self-heals."""


class ModelLoadState(enum.Enum):
    """The state of a model.

    e.g., if a model is `IN_USE` or `LOADED_IN_VRAM`
    """

    DOWNLOADING = auto()
    """The model is being downloaded."""
    ON_DISK = auto()
    """The model is on disk. It may or may not be loaded in RAM."""  # TODO: this caveat is subject to change
    LOADING = auto()
    """The model is being loaded into RAM."""
    LOADED_IN_RAM = auto()
    """The model is loaded in RAM."""
    LOADED_IN_VRAM = auto()
    """The model is loaded in VRAM."""
    IN_USE = auto()
    """The model is in use by a process."""
    FAILED = auto()
    """The model could not be loaded (the backend raised while loading it). Reported so the parent can
    track per-model load failures and quarantine a deterministically-unloadable model."""

    def is_loaded(self) -> bool:
        """Return if the model is loaded in RAM, VRAM, or in use."""
        return (
            self == ModelLoadState.LOADED_IN_RAM
            or self == ModelLoadState.LOADED_IN_VRAM
            or self == ModelLoadState.IN_USE
        )

    def is_active(self) -> bool:
        """Return if the model is loaded in VRAM or in use."""
        return self != ModelLoadState.ON_DISK and self != ModelLoadState.FAILED


class ModelInfo(BaseModel):
    """Information about a model loaded or used by a process."""

    horde_model_name: str
    """The name of the model as defined in the horde model reference."""
    horde_model_load_state: ModelLoadState
    """The state of the model."""
    process_id: int
    """The ID of the process that is using the model."""


class HordeProcessState(enum.Enum):
    """The state of a process.

    e.g., if a process is `INFERENCE_STARTING` or `WAITING_FOR_JOB`
    """

    PROCESS_STARTING = auto()
    """The process is starting."""

    PROCESS_ENDING = auto()
    """The process is ending."""
    PROCESS_ENDED = auto()
    """The process has ended."""

    WAITING_FOR_JOB = auto()
    """The process is waiting for a job."""
    JOB_RECEIVED = auto()
    """The process has received a job."""

    DOWNLOADING_MODEL = auto()
    """The process is downloading a model."""
    DOWNLOAD_COMPLETE = auto()
    """The process has finished downloading a model."""

    PRELOADING_MODEL = auto()
    """The process is preloading a model."""
    PRELOADED_MODEL = auto()
    """The process has finished preloading a model."""
    PRELOADING_FAILED = auto()
    """The process failed to load a model (e.g. an unsupported/corrupt checkpoint the backend cannot load).

    Distinct from a crash: the child names the offending model so the parent can quarantine *that model*
    after repeated failures, instead of mistaking a deterministically-unloadable model for a sick process and
    burning the slot down in an unbounded recovery loop."""

    UNLOADED_MODEL_FROM_VRAM = auto()
    """The process has unloaded a model from VRAM."""
    UNLOADED_MODEL_FROM_RAM = auto()
    """The process has unloaded a model from RAM."""

    INFERENCE_PRIMED = auto()
    """The job is dispatched to the slot and staging toward sampling, not yet in the ComfyUI denoise loop.

    Covers the window from dispatch through the one-time pre-sampling work (streaming a model's components
    through VRAM, the initial prompt encode) and the wait for the GPU sampling lease. The slot holds the
    job and its VRAM (it is busy and owns the job) but produces no sampling step yet. It advances to
    ``INFERENCE_STARTING`` on the first ``INFERENCE_STEP``. Kept distinct from ``INFERENCE_STARTING`` so a
    slot waiting for the lease is not reported as actively sampling."""
    INFERENCE_STARTING = auto()
    """The process is inside the ComfyUI denoise loop, producing sampling steps (reached on the first step)."""
    INFERENCE_COMPLETE = auto()
    """The process has finished inference."""
    INFERENCE_FAILED = auto()
    """The process has failed inference."""

    ALCHEMY_STARTING = auto()
    """The process is starting performing alchemy jobs."""
    ALCHEMY_COMPLETE = auto()
    """The process has finished performing alchemy jobs."""
    ALCHEMY_FAILED = auto()
    """The process has failed performing alchemy jobs."""

    POST_PROCESSING = auto()
    """The dedicated post-processing process is running the post-processing phase of an image job."""
    POST_PROCESSING_COMPLETE = auto()
    """The dedicated post-processing process has finished an image job's post-processing phase."""
    POST_PROCESSING_FAILED = auto()
    """The dedicated post-processing process failed an image job's post-processing phase."""

    EVALUATING_SAFETY = auto()
    """The process is evaluating safety."""
    SAFETY_FAILED = auto()
    """The process has failed evaluating safety."""

    TORCH_GPU_INCOMPATIBLE = auto()
    """The installed PyTorch does not carry CUDA kernels for this GPU's architecture (reported by an inference child).

    A non-retryable hardware/build mismatch detected at inference-process start, once torch is loaded: the
    wheel's compiled architectures do not include the device's compute capability, so every job would die at
    the first kernel launch with ``no kernel image is available for execution on the device`` (which ComfyUI
    hides behind a generic "no images produced" fault). The child includes the device/build detail in ``info``.
    The orchestrator latches a worker-state flag from this and stops popping jobs, and the TUI surfaces it
    prominently, all without importing torch (the invariant is that only the torch-bearing inference child
    ever touches torch; the parent and TUI learn of the problem through this torch-free signal)."""

    ACCELERATOR_UNUSABLE = auto()
    """The accelerator refused the first allocation an inference child made on it at start.

    The torch build matches the card, and the device still raised when a tensor was moved to it. That is a
    host driver fault, such as NVIDIA user-space libraries that no longer match the loaded kernel module. No
    job can run on the device until the host is repaired, and nothing the worker restarts repairs it. The
    child includes the error in ``info`` and exits. The orchestrator latches a worker-state flag from this and
    stops popping jobs, without importing torch."""

    TORCH_BUILD_CPU_ONLY = auto()
    """The installed PyTorch is a CPU-only build, so image generation is disabled (reported by an inference child).

    Distinct from ``TORCH_GPU_INCOMPATIBLE``: nothing is broken and the child does not exit. The torch wheel
    simply has no GPU backend (no CUDA/HIP/XPU/MPS), so image generation would run ~100x slower and is
    disabled, while the CPU-friendly alchemy forms keep running on this same process. The orchestrator
    latches a worker-state flag from this and stops popping *image* jobs (alchemy is unaffected), all
    without importing torch. This is build-based (it would not fire for a merely masked or broken GPU on a
    GPU build), so it is the runtime counterpart to the ``bin/backend`` 'cpu' sentinel: it makes a CPU torch
    build prevent image generation even when the install sentinel was never set (e.g. a manual CPU install).
    A transient signal: the child reports it once at startup, then proceeds to its normal idle state."""


TERMINAL_PROCESS_STATES: frozenset[HordeProcessState] = frozenset(
    {HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED},
)
"""States a process launch does not leave for a live state.

A replacement is a new launch with a new map entry that starts in ``PROCESS_STARTING``, so an ending launch does not
return to work. A live state reported after one of these is stale (a health probe that was in flight when the
shutdown landed, for example) and is dropped."""


class HordeProcessMessage(BaseModel):
    """Process messages are sent from the child processes to the main process."""

    process_id: int
    """The ID of the process that sent the message."""
    process_launch_identifier: int
    """The identifier of the process launch."""
    reported_os_pid: int | None = None
    """The sender's own ``os.getpid()``, self-reported over IPC, or None on an older child.

    The authoritative OS pid for per-PID telemetry (WDDM paging attribution, the owned-PID registry, crash
    diagnostics). It must come from the child, not from the parent's ``mp_process.pid`` spawn handle: where
    the interpreter is launched through a stub ``python.exe`` (some managed-venv layouts) the handle is the
    stub's pid while the real interpreter, and the CUDA context, live in a grandchild, so a handle-derived pid
    makes every per-PID lookup miss. The parent overwrites its handle-derived ``os_pid`` with this value on the
    first message that carries it."""
    info: str
    """Information about this operation sent the process."""
    time_elapsed: float | None = None
    """The time elapsed since the process started."""


class HeldComponentSnapshot(BaseModel):
    """One resident component-cache entry a child reports: its kind, content identity, and approximate RAM.

    The worker-side twin of hordelib's ``HeldComponentSnapshot`` (``hordelib.execution.component_cache``).
    The parent is torch-free and must never import hordelib, so the field shape is duplicated here as a
    plain pydantic model rather than shared: the child reads hordelib's snapshot inside the process that holds
    the cache and copies each field onto this transport type, which the parent decodes without any hordelib
    dependency. ``kind`` is one of ``unet``/``clip``/``vae``/``checkpoint`` (kept as ``str`` so a future
    hordelib kind survives an older parent); for a monolithic ``checkpoint`` entry ``identity`` is the bare
    horde model name, which is what makes the checkpoint-kind identities the worker's staged-model set.
    """

    kind: str
    """The component kind (``unet``/``clip``/``vae``/``checkpoint``); a ``str`` so an unknown future kind survives."""
    identity: str
    """The content identity of the cached entry (a checkpoint entry's identity is the bare horde model name)."""
    approx_ram_mb: float
    """The entry's approximate resident RAM cost in megabytes, as hordelib's budget estimates it."""
    mutated: bool = False
    """Whether the entry carries patch residue that restoring would clear.

    This is what lets the reclaim path choose restoring over evicting: a restore hands back the component's
    weight-memory claim while its pristine weights stay resident, so the next job re-uploads rather than
    re-reading from disk. An entry with nothing to restore gains nothing from being asked. Defaults False so
    a child built before the field reports as though it had no residue."""


class HordeProcessMemoryMessage(HordeProcessMessage):
    """Memory messages that are sent from the child processes to the main process."""

    ram_usage_bytes: int
    """The number of bytes of RAM used by the process."""
    ram_private_bytes: int | None = None
    """Unique/private working-set bytes, excluding shared pages; None when the platform cannot report them."""
    ram_private_peak_bytes: int | None = None
    """The highest private reading during the model load this report completes; None on every other report."""
    open_fds: int | None = None
    """Open file descriptors/handles held by the process, or None if the platform metric is unavailable.

    Reported so the parent can watch descriptor headroom and surface a leak (which ends in EMFILE, "Too
    many open files") as it grows, rather than only after it has poisoned the slot."""
    fd_soft_limit: int | None = None
    """The process's soft ``RLIMIT_NOFILE`` ceiling, or None where there is no finite limit (e.g. Windows)."""
    vram_usage_mb: int | None = None
    """Device-wide used VRAM (MB) as this process measures it, NOT this process's own share.

    On Linux this is a true device-wide reading (``torch_total - torch_free`` from ``mem_get_info``, which is
    device-wide from any process), so the parent turns it into device-wide free. On Windows/WDDM
    ``mem_get_info`` is a *per-process view*: a process sees roughly its own baseline plus context plus usage
    and is blind to siblings, so this must never be treated as device truth nor as a per-process charge. The
    honest per-process VRAM charge is ``process_reserved_mb`` (plus the platform context constant); the
    truthful device-wide figure on Windows comes only from the parent-side NVML device-total-used read."""
    vram_total_mb: int | None = None
    """The total MB of VRAM available on the GPU."""
    process_allocated_mb: int | None = None
    """This process's own live (in-use) device memory (MB) from the torch allocator, or None off-GPU.

    The in-use subset of ``process_reserved_mb``. Byte-exact and platform-independent per-process
    attribution: it moves only for the process that allocates."""
    process_reserved_mb: int | None = None
    """This process's own committed device memory (MB) from ``torch.cuda.memory_reserved`` (allocations plus
    the allocator's cached free blocks), excluding the CUDA context, or None off-GPU.

    The honest per-process VRAM charge, verified to move only for the owning process (siblings +0) on both
    Windows/WDDM and native Linux. The process's full device footprint is ``context_constant +
    process_reserved_mb``; the parent sums that over live GPU processes to get committed device VRAM. This is
    the attribution the device-wide (Linux) / per-process-view (Windows) ``vram_usage_mb`` cannot provide."""
    process_peak_reserved_mb: int | None = None
    """This process's peak reserved device memory (MB) since the previous memory report, or None off-GPU.

    Read from the allocator's peak counter, which the child resets after each report, so this is the
    high-water reserved over the last report interval (the activation spike that never shows in a snapshot
    ``process_reserved_mb`` sampled between jobs)."""
    process_aimdo_mb: int | None = None
    """This process's device memory held by the engine's direct-IO weight pool (MB), or None off-GPU.

    Captures the ``comfy_aimdo`` direct-IO pool *if* that subsystem is initialised: such weights would be
    reserved outside the torch caching allocator and so invisible to ``process_reserved_mb``. In the current
    embedding the subsystem is inert (nothing calls its native init, so it reports 0) and weights flow through
    the torch allocator, counted by ``process_reserved_mb``. The field is kept as a disjoint, future-proof
    complement: the full per-process footprint is ``context_constant + process_reserved_mb + process_aimdo_mb``,
    the two memory terms never double-counting (aimdo does not install its pluggable allocator as torch's). It
    is 0 for children whose allocations pass through the torch allocator and None where there is no GPU
    allocator to read."""
    sampled_at: float | None = None
    """Wall-clock (``time.time()`` epoch) when the child sampled the figures in this report, or None (older children).

    Epoch seconds, not ``time.monotonic()``: monotonic clocks are per-process and have no cross-process zero, so
    a child's monotonic value is meaningless to the parent, whereas both run on the same host wall clock. The
    parent stores it so the attribution reconciler can age each process's contribution and treat a stale report
    as an UNKNOWN tenant (an incomparable ledger) rather than as stale-but-trusted truth."""
    device_index: int = 0
    """The stable index of the GPU this process is pinned to (0 on a single-GPU host).

    A device-pinned child measures its own (masked) device and reports under its global index, so the
    parent can aggregate VRAM usage/total per card. Defaults to 0 for single-GPU and older children."""
    held_components: list[HeldComponentSnapshot] | None = None
    """The component-cache entries this process holds resident in RAM, or None off the budgeted-cache path.

    Populated only by a GPU-bearing child whose hordelib backend is loaded (inference, the VAE lane, the
    component lane); every other process, and any child without a reachable component cache, reports None.
    An additive, optimistic-IPC field: an older parent ignores it, and a newer parent treats None as "no
    residency data from this process" rather than "nothing resident". The parent maps the checkpoint-kind
    identities to the staged-model set and to the RAM-pressure component-eviction rung."""
    components_marked: int | None = None
    """Cumulative acquisitions in this process that declared they would patch the component handed over.

    Carried as counters rather than log lines because the readable questions are ratios over time. This
    one alone answers whether jobs are still declaring: if it stops rising while work continues, the
    declaration stopped arriving, which no amount of watching for restores would distinguish from a
    quiet period with nothing to restore. None where the process has no component cache."""
    components_restored: int | None = None
    """Cumulative marked entries this process restored, on acquisition or by an explicit request.

    Read against ``components_marked``: rising together means residue is being found and cleared, while
    marks rising with restores flat means the declarations arrive and there is nothing to clear."""
    components_restored_mb: float | None = None
    """Cumulative device weight memory those restores gave up, in megabytes.

    The weights return to host RAM, so this is what the component stopped claiming on the card rather
    than memory handed back to the system; the card only sees it once the allocator cache is released."""
    clearance_wait_entry: bool = False
    """Whether this report is the job's encode boundary, sent after the child released the text encoder as it
    requests the first lease permit of the job.

    Sent once per job, before the child probes the permit, so it arrives whether the acquire then waits, takes a
    waiting grant or times out. The reservation in this report is what the job holds once the encoder is off the
    card. An additive field, left unset by a child that does not send the boundary."""
    clearance_wait_job_id: str | None = None
    """The job of the encode boundary, or None on any other report and on a disaggregated sample stage.

    The parent books a granted job's sampling charge against this report only while the sending launch still owns
    this job, so a late report from a previous job or launch does not move the booking."""


class HordeHeartbeatType(enum.Enum):
    """The state of the heartbeat."""

    OTHER = auto()
    PIPELINE_STATE_CHANGE = auto()
    INFERENCE_STEP = auto()


class HordeProcessHeartbeatMessage(HordeProcessMessage):
    """Heartbeat messages that are sent from the child processes to the main process."""

    heartbeat_type: HordeHeartbeatType
    """The type of the heartbeat."""
    process_warning: str | None = None
    """A warning message from the process."""

    percent_complete: int | None = None
    """The percentage (int) of the current operation that is complete, if applicable."""

    current_step: int | None = None
    """The current sampling step of the running inference, if applicable."""
    total_steps: int | None = None
    """The total sampling steps of the running inference, if applicable."""
    iterations_per_second: float | None = None
    """The instantaneous sampling rate (-1.0 when not yet known), if applicable."""

    nonadvancing_step_repeats: int = 0
    """Consecutive progress reports the child has received at the *same* sampling step without advancing.

    A healthy job reports each step (including the final one) exactly once, so this stays 0. When the
    underlying ComfyUI generation loops on a single step (in practice the final step), the child keeps
    receiving identical progress callbacks and keeps emitting heartbeats, so the parent's silence-based
    hang watchdog never fires. The child counts those non-advancing reports and forwards the running
    count here so the parent can reap the wedged slot even though it is not silent."""


class HordeProcessStateChangeMessage(HordeProcessMessage):
    """State change messages that are sent from the child processes to the main process."""

    process_state: HordeProcessState
    """The state of the process."""
    vram_unload_served: bool = False
    """Set when the child serves one ``UNLOAD_MODELS_FROM_VRAM`` or ``UNLOAD_MODELS_FROM_RAM`` command.

    Both commands remove the device copy. The child acknowledges each command even if it does not free memory.

    The parent counts outstanding unloads per lane and does not credit the device copy until the count reaches
    zero. The child sends the memory report before this message, so by then the parent has the post-unload
    allocator reading."""


class HordeModelStateChangeMessage(HordeProcessStateChangeMessage):
    """Model state change messages that are sent from the child processes to the main process.

    See also `ModelLoadState`.
    """

    horde_model_name: str
    """The name of the model as defined in the horde model reference."""
    horde_model_state: ModelLoadState
    """The state of the model."""
    vram_unload_refused: bool = False
    """Set when this report follows a VRAM unload the device did not honour.

    A full free is a request the backend answers by dropping what it can; an entry a live reference still
    pins is skipped and stays on the card, and the command itself reports nothing. Without this the parent
    would record host-RAM residency for weights the device is holding, and the ledger would then show room
    that does not exist for the rest of the session. The accompanying ``horde_model_state`` is the residency
    the device really has, so the flag adds the *reason* rather than the fact."""


class HordeDownloadProgressMessage(HordeModelStateChangeMessage):
    """Download progress messages that are sent from the child processes to the main process."""

    total_downloaded_bytes: int
    """The total number of bytes downloaded so far."""
    total_bytes: int
    """The total number of bytes that will be downloaded."""

    @property
    def progress_percent(self) -> float:
        """The progress of the download as a percentage."""
        return self.total_downloaded_bytes / self.total_bytes * 100


class HordeDownloadCompleteMessage(HordeModelStateChangeMessage):
    """Download complete messages that are sent from the child processes to the main process."""


class HordeDownloadAvailabilityMessage(HordeProcessMessage):
    """A full snapshot of on-disk image-model availability, sent by the dedicated download process.

    Unlike the per-process model-state messages, this is not tied to an entry in the process map:
    the download process lives outside it. The snapshot is sent once after the process loads its
    model managers and again after each model finishes (or fails) downloading, so the main process
    can keep its advertised-models set in sync without per-event bookkeeping.
    """

    available_model_names: list[str]
    """Every configured image model currently present on disk."""
    currently_downloading: str | None = None
    """The model being downloaded right now, if any."""
    pending_downloads: list[str] = Field(default_factory=list)
    """Models still queued to download (excludes the one in progress)."""
    failed_downloads: list[str] = Field(default_factory=list)
    """Models whose download was attempted and failed (will not be retried automatically)."""
    scan_complete: bool = True
    """False for early initializing/scanning reports whose on-disk set is not yet authoritative."""
    safety_models_present: bool = False
    """True once the required safety models (DeepDanbooru + CLIP) are confirmed on disk. The main
    process defers the safety-process launch until this is set, so the safety process finds them
    already downloaded instead of fetching ~2.3GB synchronously (and invisibly) in its constructor."""
    safety_models_attempted: bool = False
    """True once the download process has finished its one-shot ensure of the safety models, whether it
    succeeded or failed. Lets the main process tell 'not tried yet' (a transient post-scan idle report,
    keep waiting) apart from 'tried and could not provide them' (start the safety process so it self-fetches
    and surfaces the real error). Always True alongside ``safety_models_present``."""
    controlnet_present: bool | None = None
    """On-disk readiness of the ControlNet feature (its models plus the annotators), or None until probed.
    None means undeterminable (the manager is not loaded, e.g. the feature is not opted in), which the
    parent treats as "do not gate", mirroring image-model availability."""
    sdxl_controlnet_present: bool | None = None
    """On-disk readiness of the SDXL-ControlNet feature (its ControlNet models, the annotators, and the
    auxiliary miscellaneous models), or None when undeterminable."""
    post_processing_present: bool | None = None
    """On-disk readiness of the post-processing feature (the GFPGAN/ESRGAN/CodeFormer models), or None
    when undeterminable."""
    post_processors_present: list[str] | None = None
    """The upscalers and face fixers on disk and validated, by reference key, or None when the probe could
    not run. The alchemy offer withholds a lane-bound post-processor missing from a known set."""
    strip_background_present: bool | None = None
    """Whether the background-removal weight is in the utilities lane's cache, or None when unknown."""
    caption_model_present: bool | None = None
    """Whether the caption model is in the shared hub cache, or None when unknown."""
    controlnet_failed: bool = False
    """True once the ControlNet annotator verify has permanently failed (the detector checkpoints download
    but do not run, even after one re-fetch). ControlNet is then withheld and the operator is notified;
    distinct from ``controlnet_present=False`` (still downloading), which recovers on its own."""
    status: DownloadStatusSnapshot | None = None
    """Rich, display-oriented status (phase, current download, queue, failures) for the TUI/console."""
    reference_changed: bool = False
    """True on the snapshot following a completed download that altered on-disk references (a new image
    model, or the LoRa/TI/aux pass). The main process broadcasts a reload so inference subprocesses
    re-read the updated reference (notably lora.json/ti.json) without a restart."""


class HordeImageResult(BaseModel):
    """Contains information about a single image that has been generated in a job."""

    image_bytes: bytes
    """The encoded bytes of one image generated by the job."""
    image_encoding: ImageEncoding = ImageEncoding.PNG
    """How ``image_bytes`` is encoded; bytes already in the upload encoding are uploaded unchanged."""
    generation_faults: list[GenMetadataEntry] = Field(default_factory=list)
    """The generation faults recorded for that image."""


class HordeInferenceResultMessage(HordeProcessMessage):
    """Inference result messages that are sent from the child processes to the main process."""

    job_image_results: list[HordeImageResult] | None = None
    """The per-image results (encoded image bytes plus faults) generated by the job."""
    state: GENERATION_STATE
    """The state of the job to be sent to the API."""
    sdk_api_job_info: ImageGenerateJobPopResponse
    cuda_context_fault: bool = False
    """Whether the job failed with a CUDA runtime error, after which the process's CUDA context is not trusted.

    The child sets it from the exception's type. The parent replaces the process on the first such fault and counts
    it against neither the model nor the card's capacity."""
    host_commit_refused: bool = False
    """Whether the job failed because the host refused to commit a checkpoint mapping during the run.

    The in-run counterpart of :data:`HOST_COMMIT_FAILED_INFO`. It is a typed field because a faulted result's
    ``info`` includes the exception summary logged by the parent. The child sets it from the exception's type, and the
    parent requeues the job against host memory without counting a fault, up to a cap."""

    non_reportable_faults: ClassVar[set[METADATA_TYPE | str]] = {
        METADATA_TYPE.aesthetic_score,
        METADATA_TYPE.information,
    }

    @property
    def faults_count(self) -> int:
        """Return a count of all generation faults."""
        if self.job_image_results is None:
            return 0
        total = 0
        for f in self.job_image_results:
            if f.generation_faults is not None:
                total += sum(
                    1
                    for fault in f.generation_faults
                    if fault.type_ not in HordeInferenceResultMessage.non_reportable_faults
                )
        return total


class PipelineStageTag(StrEnum):
    """Identifies which disaggregated pipeline stage produced a per-job metrics snapshot.

    Set on a :class:`HordeJobMetricsMessage` by the process that ran a single disaggregated stage, so
    each model-load event (disk->RAM, RAM->VRAM) keeps the attribution of the stage that incurred it,
    which lets the run metrics count reloads per stage instead of per whole job. Each stage drains the
    collector when it finishes, so a multi-slice sample batch attributes its loads to the slice that
    triggered them. The monolithic inference emission covers an entire job in one process (no single
    stage owns its loads), so it stays untagged (``stage is None``).
    """

    TEXT_ENCODE = auto()
    """Prompt conditioning produced by the component lane's text-encode service."""
    VAE_ENCODE = auto()
    """Source-image start latent produced by the VAE lane (img2img/remix/inpaint front-end)."""
    SAMPLE = auto()
    """UNet sampling of one slice on a pinned sampler process, producing the job's latent."""
    VAE_DECODE = auto()
    """Final images decoded from the sampled latent by the VAE lane."""


class SamplingWindow(BaseModel):
    """Child-stamped first/last sampling progress on the host's shared monotonic clock.

    This interval excludes loading and decode. It proves observed overlap conservatively: work before
    the first reported step and after the last reported step is deliberately omitted.
    """

    first_step: float
    last_step: float
    lease_wait_seconds: float = 0.0
    """Seconds the child blocked on its stage and clearance permits before this window, timed by the child."""
    lease_timed_out: bool = False
    """Whether a permit acquire returned without a grant, so the job loaded or sampled without being priced."""


class HordeJobMetricsMessage(HordeProcessMessage):
    """Per-job performance metrics, sent by a child right after a job (or alchemy form) finishes.

    Carries the snapshot from hordelib's in-process metrics collector: model-load phase
    timings (disk->RAM, RAM->VRAM), sampling stats (steps, iterations/second), and
    memory high-water marks observed during the job.
    """

    job_id: str
    """The generation ID of the image job, or the form ID of the alchemy form."""
    is_alchemy: bool = False
    """Whether these metrics belong to an alchemy form rather than an image job."""
    stage: PipelineStageTag | None = None
    """The disaggregated pipeline stage these metrics belong to, or None for a whole-job (monolithic)
    or otherwise unstaged emission. Additive over IPC: an older consumer that lacks the field ignores it."""
    phase_metrics: JobPhaseMetrics
    """The per-job metrics snapshot from hordelib."""
    sampling_window: SamplingWindow | None = None


class HordeDownloadMetricsMessage(HordeProcessMessage):
    """Completed ad-hoc download events (lora/ti), drained from hordelib's metrics collector.

    Downloads run on background threads with no job affinity, so they are reported
    separately from per-job metrics whenever the child finds drained events.
    """

    events: list[DownloadEvent]
    """The download events observed since the last drain."""


class HordeSafetyEvaluation(BaseModel):
    """The result of a safety evaluation."""

    is_nsfw: bool
    """If the image is NSFW."""
    is_csam: bool
    """If the image is CSAM."""
    replacement_image_bytes: bytes | None
    """The encoded bytes of the replacement image if it was censored."""
    failed: bool = False
    """If the safety evaluation failed."""
    aesthetic_score: float | None = None
    """The LAION 0-10 aesthetic score for the image, computed for free from the CLIP embedding the
    safety pass already produces. ``None`` when scoring is disabled or the predictor is unavailable."""


class HordeSafetyResultMessage(HordeProcessMessage):
    """Safety result messages that are sent from the child processes to the main process."""

    job_id: GenerationID
    """The ID of the job that was evaluated."""
    safety_evaluations: list[HordeSafetyEvaluation]
    """A list of safety evaluations for each image in the job."""
    evaluated_on_cpu: bool = False
    """Whether the evaluations were computed on the CPU, because the parent asked or the device ran out of
    memory. ``time_elapsed`` is then what a CPU check costs on this machine."""


class HordeSafetyCpuCheckTimedMessage(HordeProcessMessage):
    """Represents the timing of a CPU check on a synthetic image, run by a starting safety process.

    The child sends it before it announces ``WAITING_FOR_JOB``, so the parent has a CPU check time before the
    first job is checked.
    """

    cold_seconds: float
    """The duration (seconds) of the first run, which includes building the CPU side of the text-feature caches."""
    warm_seconds: float
    """The duration (seconds) of the second run, which is what each later CPU check costs."""


class HordeControlFlag(enum.Enum):
    """Control flags are sent from the main process to the child processes."""

    DOWNLOAD_MODEL = auto()
    """Signal the child process to download a model."""
    PRELOAD_MODEL = auto()
    """Signal the child process to preload a model."""
    WARM_MODEL = auto()
    """Names :class:`HordeWarmInferenceModelMessage` only.

    The parent never records it as a slot's ``last_control_flag``: a warm changes no model or process state, so
    nothing downstream may read the slot as acting on it."""
    PREFETCH_AUX_MODELS = auto()
    """Signal the dedicated download process to fetch a set of a popped job's LoRAs/TIs ahead of dispatch.

    The sole background downloader places the files on disk while the job stays pending, so dispatch finds
    them already cached; the inference child then only resolves them read-only and never downloads."""
    START_INFERENCE = auto()
    """Signal the child process to start inference."""
    START_ALCHEMY = auto()
    """Signal the child process to run an alchemy form (upscale, caption, etc.)."""
    START_POST_PROCESS = auto()
    """Signal the dedicated post-processing process to run an image job's post-processing phase."""
    START_TEXT_ENCODE = auto()
    """Signal the encode service to run a job's text-encode stage (disaggregated pipeline)."""
    START_SAMPLE = auto()
    """Signal a sampler process to run one or more jobs' sample stage from injected conditioning."""
    START_VAE_ENCODE = auto()
    """Signal the image lane to VAE-encode a source image to a latent (img2img/inpaint front-end)."""
    START_VAE_DECODE = auto()
    """Signal the image lane to VAE-decode a latent to raw images (post-processing runs on its own lane)."""
    START_ANNOTATION = auto()
    """Signal the image-utilities process to derive a ControlNet control map from a source image.

    The utilities process runs the annotator (canny/depth/etc.) in its own venv and returns the control
    map as PNG bytes, so the annotator's native stack never enters the worker's main environment."""
    START_BACKGROUND_STRIP = auto()
    """Signal the image-utilities process to remove the background from a generation job's images.

    The strip is the last image transform in a generation job's post-processing tail (after any upscale or
    face-fix on the post-processing lane), run here because its ``rembg`` stack never enters the worker's
    main environment. The utilities process returns the stripped images so the job proceeds to safety."""
    EVALUATE_SAFETY = auto()
    """Signal the child process to evaluate safety of images from inference."""
    UNLOAD_MODELS_FROM_VRAM = auto()
    """Signal the child process to unload models from VRAM."""
    UNLOAD_MODELS_FROM_RAM = auto()
    """Signal the child process to unload models from RAM."""
    EVICT_COMPONENTS = auto()
    """Signal a GPU-bearing child to evict specific component-cache entries (a targeted, partial RAM reclaim).

    Unlike ``UNLOAD_MODELS_FROM_RAM`` (which clears the whole cache), this drops only the named content
    identities, so the RAM-pressure path can reclaim an idle, unprotected staged component while leaving a
    queued job's staged model resident. Naming an identity the cache does not hold is a no-op, never a fault."""
    RESTORE_COMPONENTS = auto()
    """Signal a GPU-bearing child to restore specific component-cache entries to the state they loaded in.

    The cheaper rung below ``EVICT_COMPONENTS`` on the same ladder: restoring clears a component's patch
    residue and hands back its weight-memory claim while the pristine weights stay resident in host RAM, so
    the next job that needs it re-uploads instead of re-reading it from disk. Prefer this where the pressure
    is on device memory rather than host RAM, and where the named entries report residue worth clearing.
    Naming an identity the cache does not hold, or one with nothing to restore, is a no-op, never a fault."""
    RELEASE_ALLOCATOR_CACHE = auto()
    """Signal the child to release the torch allocator's cached free blocks WITHOUT unloading any models.

    The torch caching allocator retains freed device blocks for reuse; emptying that cache returns the
    unused reservation to the device while every resident model stays loaded. A child handling this clears
    its allocator cache and sends a fresh memory report so the parent's ``process_reserved_mb`` reflects
    the release promptly. Distinct from ``UNLOAD_MODELS_FROM_VRAM`` (which evicts models): this is the
    cheap, model-preserving reclaim the future VRAM arbiter uses to recover cached-but-unused VRAM."""
    DEMOTE_SAFETY_WEIGHTS = auto()
    """Ask the on-GPU safety process to hold its CLIP weights in host RAM between evaluations.

    The process and its CUDA context stay up; each evaluation stages CLIP onto the device for the batch and
    returns it afterwards. Reclaims most of the safety footprint within a second, without the rebuild and
    cooldown a full move off-GPU costs, so an admission short by less than safety's weights can be served."""
    PROMOTE_SAFETY_WEIGHTS = auto()
    """Ask a demoted safety process to keep its CLIP weights resident on the device again."""
    DOWNLOAD_MODELS = auto()
    """Signal the dedicated download process to ensure a set of models are present on disk."""
    RELOAD_MODEL_DATABASE = auto()
    """Signal a child process to reload its model managers' references from disk (no download).

    Sent after the parent refreshes the on-disk reference, or after the download process reports new
    LoRa/TI availability, so subprocesses pick up the changes without restarting."""
    END_PROCESS = auto()
    """Signal the child process to end."""


class HordeControlMessage(BaseModel):
    """Control messages are sent from the main process to the child processes."""

    control_flag: HordeControlFlag
    """The control flag signaling the child process to perform an action."""


class UnsupportedControlMessageError(TypeError):
    """A control message arrived at a process whose dispatch contract does not include it.

    Raised by a child's control dispatch when the message type or flag is not one that process handles: a
    parent-side routing error, not a child-side execution failure. The base receive loop drops such a
    message loudly and keeps the process alive, because no handler ran and no state was disturbed. An
    exception escaping a *supported* handler mid-action remains terminal: the process state is then
    genuinely unknown.
    """


class HordeControlModelMessage(HordeControlMessage):
    """Control messages that are sent from the main process to the child processes that involve models."""

    horde_model_name: str
    """The name of the model as defined in the horde model reference."""


class HordeEvictComponentsControlMessage(HordeControlMessage):
    """Ask a GPU-bearing child to evict specific component-cache entries by content identity.

    The RAM-pressure path sends this to relieve host RAM by dropping only idle, unprotected staged
    components, in preference to the coarser whole-cache ``UNLOAD_MODELS_FROM_RAM``. The child evicts every
    cache entry whose identity is listed and ignores any identity it does not hold, so a raced eviction (a
    component already gone) is harmless.
    """

    control_flag: HordeControlFlag = HordeControlFlag.EVICT_COMPONENTS
    identities: list[str] = Field(default_factory=list)
    """The content identities to evict (a checkpoint entry's identity is the bare horde model name)."""


class HordeRestoreComponentsControlMessage(HordeControlMessage):
    """Ask a GPU-bearing child to restore specific component-cache entries by content identity.

    The reclaim action to reach for before eviction: the named components keep their pristine weights in
    host RAM and give up their device-memory claim, so a later job for the same model re-uploads rather
    than re-reading it from disk. The child restores every entry whose identity is listed and ignores any
    it does not hold, so a raced request is harmless.
    """

    control_flag: HordeControlFlag = HordeControlFlag.RESTORE_COMPONENTS
    identities: list[str] = Field(default_factory=list)
    """The content identities to restore (a checkpoint entry's identity is the bare horde model name)."""


class HordeDownloadControlMessage(HordeControlMessage):
    """Ask the dedicated download process to ensure a set of image models are present on disk.

    The process downloads any not already present, sequentially in the background, reporting
    a fresh :class:`HordeDownloadAvailabilityMessage` snapshot as each completes.
    """

    control_flag: HordeControlFlag = HordeControlFlag.DOWNLOAD_MODELS
    model_names: list[str] = Field(default_factory=list)
    """The horde image-model names to ensure are downloaded."""
    desired_image_models: list[str] | None = None
    """When set, the authoritative configured image-model set. The download process prunes any pending
    download not in this set and aborts the in-flight download if it is an image model not in this set,
    so a config edit that removes a model stops it downloading. ``None`` means no reconciliation (an
    additive-only message), preserving callers that only add work or set pause/rate controls."""
    download_aux: bool = False
    """If True, also run the one-time auxiliary/default downloads (LoRa defaults, controlnet,
    post-processing, safety helpers) permitted by the worker config."""
    set_paused: bool | None = None
    """If not None, pause (True) or resume (False) downloads; applied live, mid-download."""
    set_rate_limit_kbps: int | None = None
    """If not None, set the bandwidth cap in kB/s; 0 or negative clears the limit."""
    set_max_parallel_downloads: int | None = None
    """If not None, retune the global concurrent-download ceiling (across all hosts), applied live."""
    set_per_host_concurrency: int | None = None
    """If not None, retune how many concurrent downloads to a single host are allowed, applied live."""
    set_connections_per_file: int | None = None
    """If not None, retune the max concurrent connections used to fetch a single large file, applied live."""
    set_priority_policy: DownloadPriorityPolicy | None = None
    """If not None, switch how the pending queue is ordered, applied live; in-flight transfers finish."""
    set_nsfw: bool | None = None
    """If not None, retune nsfw filtering of the default-LoRa pass live (replaces a download-process restart)."""
    set_allow_lora: bool | None = None
    """If not None, enable/disable the LoRa aux category live. Enabling re-arms the one-shot aux pass so the
    newly-permitted category downloads without restarting the process; disabling just stops future enqueues."""
    set_allow_controlnet: bool | None = None
    """If not None, enable/disable the ControlNet aux category live (re-arms the aux pass when enabling)."""
    set_allow_sdxl_controlnet: bool | None = None
    """If not None, enable/disable the SDXL-ControlNet aux category live (re-arms the aux pass when enabling)."""
    set_fetch_needs: AuxiliaryFetchNeeds | None = None
    """If not None, replace which auxiliary model groups (post-processing, background removal, caption) the
    process fetches, applied live; a newly needed group re-arms the aux pass."""
    set_purge_loras: bool | None = None
    """If not None, retune whether the default-LoRa pass purges unused LoRas, applied live."""


class AuxModelKind(StrEnum):
    """Which ad-hoc auxiliary category a prefetch entry names (selects the manager that fetches it)."""

    LORA = "lora"
    TI = "ti"


class AuxPrefetchFailureKind(StrEnum):
    """Why an auxiliary prefetch did not place its file on disk. The parent handles each kind separately."""

    DOWNLOAD_FAILED = auto()
    """The fetch returned neither a file nor a reason. A transfer or upstream failure that the CDN backoff counts."""
    REJECTED = auto()
    """The fetch terminally refused the file (``rejection_reason`` gives the reason). Its jobs proceed without it."""
    DISK_FULL = auto()
    """The cache volume could not hold the file above its free-space floor with every unpinned ad-hoc entry
    evicted. A local disk condition handled by the disk guard, not a CDN strike."""


class AuxModelRef(BaseModel):
    """Identity of an ad-hoc auxiliary file: the payload reference plus which manager resolves it.

    ``name`` and ``is_version`` are the same fields the API payload carries; the download process resolves
    them to a manager reference key (LoRAs by version or fuzzy name, TIs by fuzzy name) when it fetches or
    pins the file. TIs do not have versions, so ``is_version`` is meaningful only for LoRAs.
    """

    kind: AuxModelKind
    name: str
    is_version: bool = False


class AuxPrefetchEntry(AuxModelRef):
    """One auxiliary file a popped job needs, tagged with the job that requested it.

    The requesting job id rides along so a per-entry download outcome can be routed back to the exact
    pending job(s) waiting on it, without the parent re-deriving the mapping.
    """

    requesting_job_id: GenerationID
    """The generation id of the pending job that referenced this auxiliary file."""


class HordeAuxPrefetchControlMessage(HordeControlMessage):
    """Ask the download process to place a popped job's LoRAs/TIs on disk while the job stays pending.

    Each entry is fetched at most once (deduplicated across jobs), reporting a per-entry outcome as a
    :class:`HordeAuxPrefetchResultMessage`. ``pins`` is the full set of auxiliary files any tracked job
    still references; the download process applies it as eviction protection so a file another pending job
    needs is not evicted out from under it before that job dispatches.
    """

    control_flag: HordeControlFlag = HordeControlFlag.PREFETCH_AUX_MODELS
    entries: list[AuxPrefetchEntry] = Field(default_factory=list)
    """The auxiliary files to ensure on disk: every reference of the job not skipped, cooling or already reported
    present for it. An entry already on disk is reported as an immediate success."""
    pins: list[AuxModelRef] = Field(default_factory=list)
    """Every auxiliary file referenced by any tracked job, protected from eviction while still needed."""


class AuxPrefetchOutcome(BaseModel):
    """The result of ensuring one auxiliary file is on disk, routed back to its requesting job(s)."""

    kind: AuxModelKind
    name: str
    is_version: bool = False
    ok: bool
    """Whether the file is now present on disk (already-present entries report ok immediately)."""
    retryable: bool = True
    """Whether a failure is worth another attempt; False marks a terminal (not-found/invalid) failure."""
    detail: str | None = None
    """The failure summary (``"{type}: {message}"`` or a short reason) when ``ok`` is False, else None."""
    rejection_reason: str | None = None
    """A short reason an auxiliary file was terminally rejected from ad-hoc download (for a LoRA the
    ``LoRaRejectionReason`` value as a string: invalid metadata, larger than the ad-hoc size cap, or NSFW on an
    SFW-only worker; for a textual inversion the reason the fetch API permanently refused it). Set only on a
    failed (``ok`` False) outcome; it directs the parent to skip that file and dispatch the job without it
    rather than faulting the job. None for a success or a transient (retryable) failure."""
    failure_kind: AuxPrefetchFailureKind | None = None
    """Why the file is not on disk when ``ok`` is False, else None."""
    requesting_job_ids: list[GenerationID] = Field(default_factory=list)
    """The pending jobs that requested this file, so the parent can mark or fault them precisely."""


class HordeAuxPrefetchResultMessage(HordeProcessMessage):
    """Per-entry outcomes of an aux-prefetch request, sent by the dedicated download process.

    Like :class:`HordeDownloadAvailabilityMessage`, this is not tied to an entry in the process map: the
    download process lives outside it, so the parent routes it by the reserved download-process id.
    """

    outcomes: list[AuxPrefetchOutcome] = Field(default_factory=list)
    """One outcome per requested entry (success or failure), in no particular order."""


class HordePreloadInferenceModelMessage(HordeControlModelMessage):
    """Preload model (for image generation) messages that are sent from the main process to the child processes."""

    will_load_loras: bool
    """If the model will be patched with LoRa(s)."""
    seamless_tiling_enabled: bool
    """If seamless tiling will be enabled."""

    sdk_api_job_info: ImageGenerateJobPopResponse

    diffusion_model_only: bool = False
    """Load only the checkpoint's diffusion model: the job is disaggregation-class, so this process will run its
    sample stage while the component and VAE lanes serve the encoders and decoder. A monolithic run of the same
    model later reloads the full checkpoint on a cache miss."""

    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeWarmInferenceModelMessage(HordeControlModelMessage):
    """Ask an idle inference child to re-read the pages of the model it holds, ahead of a dispatch.

    A held model's weights are views over its checkpoint file, and the host may drop those pages while the lane
    idles. The child starts reading them back so the dispatch that follows does not wait on the disk. The warm
    changes no model state and books nothing; a child that no longer holds the named model, or is busy, ignores
    it.
    """

    control_flag: HordeControlFlag = HordeControlFlag.WARM_MODEL


class HordeInferenceControlMessage(HordeControlModelMessage):
    """Inference control messages that are sent from the main process to the child processes."""

    sdk_api_job_info: ImageGenerateJobPopResponse
    """The job as sent by the API."""

    keep_model_resident_after: bool = False
    """Keep this job's model resident in VRAM after the run instead of evicting it.

    Set by the scheduler only when the next pending-inference job reuses the same model and the VRAM
    budget confirms it can stay resident across the live process set, so the back-to-back force-reload
    (the dominant non-sampling cost on small jobs) is skipped. Defaults to False, preserving the
    aggressive per-job eviction that keeps sibling GPU instances from over-committing."""

    device_free_mb: float | None = None
    """The parent's NVML device-level free VRAM (MB) measured at dispatch.

    The child forwards it to hordelib so shortfall-based freeing acts against device truth rather than the
    process-local view, which overstates free memory under WDDM: a child that believes it has room frees
    nothing, allocates anyway, and the card's real free figure craters. None when the parent has taken no
    device reading yet, which leaves the child on its own view exactly as before."""

    skipped_aux_models: list[AuxModelRef] = Field(default_factory=list)
    """Auxiliary files this job references that were terminally rejected from ad-hoc download and so will
    never be on disk. The inference child tolerates their absence at its read-only dispatch presence-check
    (letting the generator skip each and record a fault-metadata entry) instead of faulting the job for a
    missing file. A file missing for any other reason still faults the job retryably, so a raced eviction
    between prefetch and dispatch self-heals."""

    premade_control_map_bytes: bytes | None = None
    """The pre-computed ControlNet control map (PNG bytes) the image-utilities lane derived, or None.

    Set only for a ControlNet job whose control map the utilities lane annotated ahead of dispatch (the
    source image was not already a control map and no control map was requested as the output). The
    inference child injects it as the generation's premade control map so hordelib runs the ``none``
    preprocessor over it instead of re-deriving the annotation in the main venv. None for every other
    job, preserving the normal in-graph preprocessing path."""

    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class AlchemyFormSpec(BaseModel):
    """A single alchemy form (one unit of alchemy work) ready for a child process.

    The source image is already downloaded and decoded to raw bytes by the main process, so
    child processes never perform network IO for job inputs.
    """

    form_id: str
    """The generation ID of this form, used for submit."""
    form: str
    """The form name (a `KNOWN_ALCHEMY_TYPES` value; kept as str to survive unknown forms)."""
    source_image_bytes: bytes
    """The encoded source image bytes to process."""
    r2_upload: str | None = None
    """The R2 URL to upload image-form results to, when applicable."""
    control_type: str | None = None
    """The requested control-map type for an ``annotation`` form, otherwise ``None``."""


class HordeAlchemyControlMessage(HordeControlMessage):
    """Dispatch one alchemy form to a child process (control_flag == START_ALCHEMY)."""

    form: AlchemyFormSpec
    """The alchemy form to process."""

    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeAlchemyResultMessage(HordeProcessMessage):
    """The result of one alchemy form, sent from a child process to the main process.

    Matches the legacy alchemist submit protocol: inline forms carry ``result_payload``
    (e.g. ``{"caption": "..."}`` or ``{"aesthetic": 6.42}``); image forms carry
    ``image_bytes`` (WebP, ready for R2) and submit ``{"<form>": "R2"}``.
    """

    form_id: str
    """The generation ID of the form that was processed."""
    form: str
    """The form name that was processed."""
    state: GENERATION_STATE
    """The state of the form to send to the API."""
    result_payload: dict[str, str | bool | int | float | dict | list] | None = None
    """The inline result for non-image forms (caption/interrogation/nsfw/aesthetic/etc.)."""
    image_bytes: bytes | None = None
    """The WebP-encoded result image bytes for graph forms, to be uploaded to R2."""


class HordeStartAnnotationControlMessage(HordeControlMessage):
    """Dispatch a source image to the image-utilities process for ControlNet annotation (START_ANNOTATION).

    The source image is already downloaded and decoded to raw PNG bytes by the main process, so the
    utilities process never performs network IO for job inputs. The annotator identity is the
    ``control_type`` (canny, depth, etc.); the utilities process derives the control map at ``resolution``
    and returns it as :class:`HordeAnnotationResultMessage`.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_ANNOTATION
    job_id: GenerationID
    """The ID of the job the control map is being derived for."""
    control_type: str
    """The annotator to run (a ControlNet control type such as ``canny`` or ``depth``)."""
    source_image_bytes: bytes
    """The encoded (PNG) source image bytes to annotate."""
    resolution: int = 512
    """The resolution the annotator should produce the control map at."""
    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeAnnotationResultMessage(HordeProcessMessage):
    """The control map from a job's annotation stage, sent from the image-utilities process.

    Mirrors the other result-message fault idiom (:class:`HordePostProcessResultMessage`): a successful
    stage carries ``control_map_bytes``; a faulted stage carries None plus ``fault_reason``, and ``state``
    tells the parent whether the annotation succeeded.
    """

    job_id: GenerationID
    """The ID of the job the control map was derived for."""
    control_map_bytes: bytes | None = None
    """The encoded (PNG) control map, or None if the annotation faulted."""
    state: GENERATION_STATE
    """The state of the stage to be sent to the API (``ok`` or ``faulted``)."""
    fault_reason: str | None = None
    """The originating error summary (``"{type}: {message}"``) when the stage faulted, else None.

    Carries the utilities process's real error text (for example a 409 when the annotator's weights are
    missing) so a faulted annotation is not blank."""


class HordeAnnotatorAvailabilityMessage(HordeProcessMessage):
    """A snapshot of which ControlNet control types the image-utilities lane can actually annotate.

    The utilities process cannot necessarily serve every control type: a detector whose heavy backend is
    not importable in the lane's environment (for example ``seg``'s UniFormer today), or whose weights are
    not pre-placed, is not servable and its ``GET /annotators`` entry reports it. The adapter polls that
    endpoint and emits this snapshot on bring-up and on refresh, so the job flow can pre-annotate only the
    control types the lane can serve and let every other controlnet job fall through to hordelib's in-graph
    preprocessor (which costs no extra dependencies). Availability-driven rather than hardcoded, so the set
    grows automatically as the lane gains detectors, with no carve-out to maintain here.
    """

    servable_control_types: list[str] = Field(default_factory=list)
    """The control types the lane can annotate right now (dependency importable and weights not missing)."""
    warming_control_types: list[str] = Field(default_factory=list)
    """The control types the lane is still priming: servable in every respect except that the detector is cold.

    The service primes its detectors after it starts accepting requests, so a snapshot taken during priming lists
    a subset of the final servable set. A type listed here joins ``servable_control_types`` in a later snapshot
    once its detector is primed. The service skips a detector whose priming raises, and that type stays listed
    here."""


class HordeStartStripControlMessage(HordeControlMessage):
    """Dispatch a generation job's images to the image-utilities process for background removal.

    The strip is the last image transform in the post-processing tail: the images carried here are the
    job's current images (raw from inference for a strip-only job, or already upscaled/face-fixed by the
    post-processing lane). The utilities process removes each image's background and returns the results as
    :class:`HordeStripResultMessage`, so the ``rembg`` stack never enters the worker's main environment.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_BACKGROUND_STRIP
    job_id: GenerationID
    """The ID of the job whose images are being stripped."""
    images_bytes: list[bytes]
    """The encoded images to strip, in order (one entry per generated image in the batch)."""
    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeStripResultMessage(HordeProcessMessage):
    """The stripped images from a generation job's background-removal stage, from the image-utilities process.

    Mirrors the other result-message fault idiom (:class:`HordePostProcessResultMessage`): a successful
    stage includes the stripped ``images_bytes``. A faulted stage has an empty list plus ``fault_reason``,
    and ``state`` tells the parent whether the strip succeeded. A fault routes the job to a no-image fault
    exactly as a failed post-processing pass does, because background removal has no in-graph fallback.
    """

    job_id: GenerationID
    """The ID of the job whose images were stripped."""
    images_bytes: list[bytes] = Field(default_factory=list)
    """The stripped images, in order, or empty if the strip faulted."""
    state: GENERATION_STATE
    """The state of the stage to be sent to the API (``ok`` or ``faulted``)."""
    fault_reason: str | None = None
    """The originating error summary (``"{type}: {message}"``) when the stage faulted, else None."""


class HordeSafetyControlMessage(HordeControlMessage):
    """Message with images and other information to be evaluated for safety."""

    job_id: GenerationID
    """The ID of the job that was evaluated."""
    prompt: str
    """The prompt used to generate the images."""
    censor_nsfw: bool
    """If NSFW images should be censored."""
    sfw_worker: bool
    """If the worker is SFW."""
    images_bytes: list[bytes]
    """The encoded bytes of the images generated by the job."""
    horde_model_info: ImageGenerationModelRecord | None = None
    """The model info as defined in the horde model reference."""
    include_aesthetic_score: bool = False
    """If set, the safety pass also scores each image with the LAION aesthetic head and returns the
    score on each evaluation, to be attached as per-generation ``gen_metadata`` (worker-configurable)."""
    evaluate_on_cpu: bool = False
    """If set, an on-GPU safety process runs this evaluation on the CPU without trying the device. The
    parent sets it for a check that waited out its window on a full card."""

    @model_validator(mode="after")
    def validate_censor_flags_logical(self) -> HordeSafetyControlMessage:
        """Validate that the censor flags are logical (reasonable)."""
        if not self.censor_nsfw and self.sfw_worker:
            logger.warning("HordeSafetyControlMessage: sfw_worker is True but censor_nsfw is False")
            self.censor_nsfw = True

        return self


class HordePostProcessControlMessage(HordeControlMessage):
    """Dispatch an image job's post-processing phase to the dedicated post-processing process.

    Carries the raw (pre-post-processing) images, the requested post-processor list and the face-fixer
    strength; the post-processing process runs one hordelib chain per image on models it keeps resident.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_POST_PROCESS
    job_id: GenerationID
    """The ID of the job whose images are to be post-processed."""
    images_bytes: list[bytes]
    """The encoded bytes of the raw images to post-process, in generation order."""
    post_processing: list[str]
    """The requested post-processor names (upscalers/face-fixers/strip-background), in request order."""
    facefixer_strength: float | None = None
    """The job's face-fixer strength, or None for hordelib's default."""
    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordePostProcessResultMessage(HordeProcessMessage):
    """The result of an image job's post-processing phase, sent from the post-processing process.

    Mirrors :class:`HordeInferenceResultMessage`: the processed images (and any faults recorded during
    post-processing) replace the raw images before the job proceeds to the safety stage.
    """

    job_id: GenerationID
    """The ID of the job whose images were post-processed."""
    job_image_results: list[HordeImageResult] | None = None
    """The post-processed per-image results, or None if post-processing faulted with no usable output."""
    state: GENERATION_STATE
    """The state of the job to be sent to the API (``ok`` or ``faulted``)."""
    fault_is_resource_class: bool = False
    """Whether the post-processing fault was a device-resource failure, such as CUDA out-of-memory.

    Set by the lane when the fault is a CUDA out-of-memory (or its swallowed fingerprint), so the parent can
    preserve the true failure class in diagnostics and feature-level fault accounting. Meaningless when
    ``state`` is not ``faulted``."""
    fault_reason: str | None = None
    """The originating exception summary (``"{type}: {message}"``) when the stage faulted, else None."""
    chain_seconds: float | None = None
    """Seconds spent inside hordelib's post-processing chain, summed over the job's images; None when unmeasured."""
    encode_seconds: float | None = None
    """Seconds spent encoding the chain output for upload, summed over the job's images; None when unmeasured."""
    output_width: int | None = None
    """The width of the job's first post-processed image, or None when unmeasured."""
    output_height: int | None = None
    """The height of the job's first post-processed image, or None when unmeasured."""
    operations: list[str] | None = None
    """The post-processor names in the order hordelib ran them, or None when unmeasured."""


# ---------------------------------------------------------------------------------------------------
# Disaggregated pipeline stages (encode service, sampler, image lane).
#
# A job is split into stages that run in separate processes and exchange small activations, not
# weights (see the disaggregation plan): text-encode -> sample -> vae-decode, with an optional
# vae-encode front-end for img2img. Each stage includes the model identity for the partial load
# (via HordeCheckpointLoader's output_model/clip/vae flags) plus the intermediate blobs, which are the
# serialized CONDITIONING/LATENT produced by hordelib's stage entry points. sdk_api_job_info rides
# along (as it does for monolithic inference) so a stage can derive prompts, LoRA/TI, sampler params
# and seed without the parent re-deriving them.
# ---------------------------------------------------------------------------------------------------


class HordeStageModelMixin(BaseModel):
    """The model identity a disaggregated stage loads a subset of, plus its load flags."""

    horde_model_name: str
    """The name of the model as defined in the horde model reference."""
    ckpt_name: str | None = None
    """The checkpoint file name to resolve on disk; None lets the stage resolve it from the model name."""
    file_type: str | None = None
    """The component file_type when the model is split (e.g. a bare unet/vae/text_encoder), else None."""
    will_load_loras: bool = False
    """Whether the stage patches the model with LoRa(s) (CLIP-side for encode, UNet-side for sample)."""
    seamless_tiling_enabled: bool = False
    """Whether seamless (circular-padding) tiling is enabled for this job."""


class HordeTextEncodeControlMessage(HordeControlMessage, HordeStageModelMixin):
    """Dispatch a job's text-encode stage to the encode service (control_flag == START_TEXT_ENCODE).

    The service loads only the text encoders, encodes the positive/negative prompts (applying any
    CLIP-side LoRa and textual inversions), and returns the two CONDITIONING blobs. The sampler that
    consumes them does not hold the text encoders.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_TEXT_ENCODE
    job_id: GenerationID
    """The ID of the job whose prompts are to be encoded."""
    sdk_api_job_info: ImageGenerateJobPopResponse
    """The job as sent by the API (prompt, LoRa/TI, clip_skip are derived from it)."""
    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeTextEncodeResultMessage(HordeProcessMessage):
    """The positive/negative CONDITIONING blobs from a job's text-encode stage."""

    job_id: GenerationID
    """The ID of the job whose prompts were encoded."""
    positive_conditioning_bytes: bytes | None = None
    """The serialized positive CONDITIONING, or None if the stage faulted."""
    negative_conditioning_bytes: bytes | None = None
    """The serialized negative CONDITIONING, or None if the stage faulted."""
    state: GENERATION_STATE
    """The state of the stage to be sent to the API (``ok`` or ``faulted``)."""
    fault_is_resource_class: bool = False
    """Whether a faulted stage failed for a resource (device out-of-memory) reason rather than a genuine error.

    Set by the child when the fault is a CUDA out-of-memory (or its swallowed fingerprint), so the
    orchestrator can defer-then-retry the stage as device pressure clears, and re-route the whole job to the
    monolithic path rather than forfeiting it. Meaningless (and ignored) when ``state`` is not ``faulted``."""
    fault_reason: str | None = None
    """The originating exception summary (``"{type}: {message}"``) when the stage faulted, else None.

    Carries the child's real error text to the parent so the faulted disaggregated result is not blank: the
    orchestrator threads it into the completion hand-off and the parent formats it into the synthetic result's
    ``info``, where the resource-failure classifier and the log-analysis fault detectors can read it. None on
    a successful stage."""


class SampleSliceSpec(BaseModel):
    """One job's sample-stage inputs within a (possibly batched) sample dispatch.

    The list supports same-model jobs sampled together. Dispatch sends exactly one slice.
    """

    job_id: GenerationID
    """The ID of the job this slice samples."""
    positive_conditioning_bytes: bytes
    """The serialized positive CONDITIONING injected into the sampler."""
    negative_conditioning_bytes: bytes
    """The serialized negative CONDITIONING injected into the sampler."""
    source_latent_bytes: bytes | None = None
    """The serialized source LATENT for img2img/remix (VAE-encoded by the lane), or None for txt2img."""
    sdk_api_job_info: ImageGenerateJobPopResponse
    """The job as sent by the API (seed, sampler params, UNet-side LoRa are derived from it)."""


class HordeSampleControlMessage(HordeControlMessage, HordeStageModelMixin):
    """Dispatch one or more same-model jobs' sample stage to a sampler process (START_SAMPLE).

    The sampler loads only the UNet, consumes each slice's injected CONDITIONING (and optional source
    LATENT), samples, and returns a LATENT per slice. Controlnet/hires stay sampler-side and are driven
    from ``sdk_api_job_info``; the text encoders and VAE live in other processes.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_SAMPLE
    slices: list[SampleSliceSpec]
    """The per-job sample inputs. Dispatch sends exactly one slice."""

    keep_model_resident_after: bool = False
    """Keep this stage's UNet resident in VRAM after the run instead of evicting it.

    A sampler runs the same end-of-run eviction the monolithic path does, so without this grant it returns
    the card after every sample stage and the next same-model sample re-uploads weights the device was
    holding moments earlier. Set by the scheduler from the same retention verdict a monolithic dispatch
    carries, and priced against the component (UNet-only) footprint a disaggregated sampler actually holds.
    Defaults to False, preserving the aggressive per-stage eviction."""

    device_free_mb: float | None = None
    """The parent's NVML device-level free VRAM (MB) measured when this stage was dispatched.

    Forwarded to hordelib so the sampler's shortfall-based freeing acts against device truth rather than the
    process-local view, which overstates free memory under WDDM. This stage loads the UNet and carries the
    job's whole sampling activation, so it is the stage that reaches the card hardest. None when the parent
    has taken no device reading yet, which leaves the child on its own view."""

    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class SamplerTruncationReport(BaseModel):
    """A sampler stopped at its iteration bound while producing a slice's LATENT.

    Mirrors the fields of hordelib's ``SamplerTruncation`` that the disclosure quotes, declared
    worker-side so the message stays a plain worker model (the parent never imports the engine) and so
    an engine build without the bounded sampler simply never produces one.
    """

    nominal_steps: int
    """The step count the requested schedule advertised."""
    iterations: int
    """The solver iterations run before the bound stopped the loop."""
    budget_multiplier: float
    """The multiple of the nominal schedule the bound allowed, quoted from the engine's own record."""


class SampleSliceResult(BaseModel):
    """One job's sample-stage output."""

    job_id: GenerationID
    """The ID of the job this result samples."""
    latent_bytes: bytes | None = None
    """The serialized LATENT, or None if this slice faulted."""
    state: GENERATION_STATE
    """The state of this slice to be sent to the API (``ok`` or ``faulted``)."""
    sampler_truncation: SamplerTruncationReport | None = None
    """The sampler-truncation record for this slice, or None if the sampler ran to its own completion.

    The coercion happens in the sampler process but is disclosed on the submitted generation, which the
    parent assembles after the decode stage, so the record has to cross the lane split here. None on
    every slice from an engine build without the bounded sampler."""


class HordeSampleResultMessage(HordeProcessMessage):
    """The per-slice LATENTs from a sampler process's sample stage."""

    results: list[SampleSliceResult]
    """The per-job sample results, in dispatch order."""
    fault_is_resource_class: bool = False
    """Whether a faulted sample failed for a resource (device out-of-memory) reason rather than a genuine error.

    Set by the sampler when the fault is a CUDA out-of-memory (or its swallowed fingerprint), so the
    orchestrator can defer-then-retry and re-route the job monolithically rather than forfeiting it.
    Meaningless (and ignored) for slices whose ``state`` is not ``faulted``."""


class HordeVaeEncodeControlMessage(HordeControlMessage, HordeStageModelMixin):
    """Dispatch a job's source-image VAE-encode to the image lane (START_VAE_ENCODE).

    The lane loads only the VAE, encodes the source image (and, for inpaint, the mask) to a LATENT the
    sampler starts from. img2img/remix/inpaint front-end only.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_VAE_ENCODE
    job_id: GenerationID
    """The ID of the job whose source image is to be encoded."""
    sdk_api_job_info: ImageGenerateJobPopResponse
    """The job as sent by the API (the source image and denoise/dimensions are derived from it)."""
    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeVaeEncodeResultMessage(HordeProcessMessage):
    """The source LATENT from a job's VAE-encode stage."""

    job_id: GenerationID
    """The ID of the job whose source image was encoded."""
    latent_bytes: bytes | None = None
    """The serialized source LATENT, or None if the stage faulted."""
    state: GENERATION_STATE
    """The state of the stage to be sent to the API (``ok`` or ``faulted``)."""
    fault_is_resource_class: bool = False
    """Whether a faulted stage failed for a resource (device out-of-memory) reason rather than a genuine error.

    Set by the lane when the fault is a CUDA out-of-memory (or its swallowed fingerprint), so the
    orchestrator can defer-then-retry the stage as device pressure clears, and re-route the whole job to the
    monolithic path rather than forfeiting it. Meaningless (and ignored) when ``state`` is not ``faulted``."""
    fault_reason: str | None = None
    """The originating exception summary (``"{type}: {message}"``) when the stage faulted, else None.

    Carries the lane's real error text to the parent so the faulted disaggregated result is not blank; see
    :class:`HordeTextEncodeResultMessage` for how it is threaded into the parent's synthetic result ``info``."""


class HordeVaeDecodeControlMessage(HordeControlMessage, HordeStageModelMixin):
    """Dispatch a job's latent decode to the VAE lane (START_VAE_DECODE).

    The lane loads only the VAE and decodes the sampler's LATENT to raw images. Post-processing never runs
    here: a job requesting upscale/face-fix routes to the dedicated post-processing lane after decode, so the
    VAE lane is never blocked on post-processing work.
    """

    control_flag: HordeControlFlag = HordeControlFlag.START_VAE_DECODE
    job_id: GenerationID
    """The ID of the job whose latent is to be decoded."""
    sdk_api_job_info: ImageGenerateJobPopResponse
    """The job as sent by the API (the VAE identity and output dimensions are derived from it)."""
    latent_bytes: bytes
    """The serialized LATENT to decode."""
    device_free_mb: float | None = None
    """The parent's NVML device-level free VRAM (MB) measured when the decode was dispatched.

    The lane clamps ComfyUI's free-VRAM view to it so a batch decode is split into passes that fit the card
    as it stands, rather than sized from the process-local reading that under WDDM shows the whole card free."""
    trace_context: str | None = None
    """W3C traceparent string for cross-process span correlation."""


class HordeVaeDecodeResultMessage(HordeProcessMessage):
    """The raw decoded images from a job's VAE-decode stage."""

    job_id: GenerationID
    """The ID of the job whose latent was decoded."""
    job_image_results: list[HordeImageResult] | None = None
    """The per-image raw decoded results, or None if the stage faulted with no output."""
    state: GENERATION_STATE
    """The state of the job to be sent to the API (``ok`` or ``faulted``)."""
    fault_is_resource_class: bool = False
    """Whether a faulted stage failed for a resource (device out-of-memory) reason rather than a genuine error.

    Set by the lane when the fault is a CUDA out-of-memory (or its swallowed fingerprint), so the
    orchestrator can defer-then-retry the stage as device pressure clears, and re-route the whole job to the
    monolithic path rather than forfeiting it. Meaningless (and ignored) when ``state`` is not ``faulted``."""
    fault_reason: str | None = None
    """The originating exception summary (``"{type}: {message}"``) when the stage faulted, else None.

    Carries the lane's real error text to the parent so the faulted disaggregated result is not blank; see
    :class:`HordeTextEncodeResultMessage` for how it is threaded into the parent's synthetic result ``info``."""
