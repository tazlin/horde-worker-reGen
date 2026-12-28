"""Contains the classes to form an inference process, which generate images."""

from __future__ import annotations

import contextlib
import gc
import io
import sys
import time
from dataclasses import dataclass, field

try:
    from multiprocessing.connection import PipeConnection as Connection  # type: ignore
except Exception:
    from multiprocessing.connection import Connection  # type: ignore
from multiprocessing.synchronize import Lock, Semaphore
from typing import TYPE_CHECKING, override

from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import (
    GenMetadataEntry,
    ImageGenerateJobPopResponse,
)
from loguru import logger

from horde_worker_regen.consts import SamplerTruncationRecord, sampler_truncation_disclosure
from horde_worker_regen.process_management._internal._aliased_types import ProcessQueue
from horde_worker_regen.process_management.ipc.inference_gate import InferenceGate
from horde_worker_regen.process_management.ipc.messages import (
    AUX_RESOLVE_FAILED_INFO,
    HOST_COMMIT_FAILED_INFO,
    AuxModelKind,
    AuxModelRef,
    HordeControlFlag,
    HordeControlMessage,
    HordeControlModelMessage,
    HordeDownloadMetricsMessage,
    HordeEvictComponentsControlMessage,
    HordeHeartbeatType,
    HordeImageResult,
    HordeInferenceControlMessage,
    HordeInferenceResultMessage,
    HordeJobMetricsMessage,
    HordeModelStateChangeMessage,
    HordePreloadInferenceModelMessage,
    HordeProcessState,
    HordeRestoreComponentsControlMessage,
    HordeSampleControlMessage,
    HordeSampleResultMessage,
    HordeWarmInferenceModelMessage,
    ModelLoadState,
    PipelineStageTag,
    SamplerTruncationReport,
    SampleSliceResult,
    SamplingWindow,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcess
from horde_worker_regen.process_management.models.component_residency_map import holds_model
from horde_worker_regen.process_management.scheduling.clearance_lease import ClearanceLeaseProxy
from horde_worker_regen.utils.private_memory import PrivateRamPeakSampler


def inject_premade_control_map(
    generation_parameters: ImageGenerationParameters,
    control_map_bytes: bytes,
) -> bool:
    """Assign a pre-computed control map onto a job's controlnet parameters, returning whether it applied.

    The image-utilities lane annotates a ControlNet job's control map ahead of dispatch; setting it here
    makes hordelib run the ``none`` preprocessor over the supplied map (``control_uses_premade_map``)
    instead of re-deriving the annotation in the main venv. A no-op (returns False) when the job carries
    no controlnet component, which should not happen for an annotated job but is guarded so a mismatched
    dispatch degrades to normal in-graph preprocessing rather than raising.
    """
    controlnet_params = generation_parameters.additional_params.controlnet_params
    if controlnet_params is None:
        return False
    controlnet_params.control_map = control_map_bytes
    return True


if TYPE_CHECKING:
    from horde_sdk.generation_parameters.image.object_models import ImageGenerationParameters
    from hordelib.api import (
        ComfyUIProgress,
        HordeLib,
        ProgressReport,
        ResultingImageReturn,
        SharedModelManager,
    )
else:
    # Create a dummy class to prevent type errors at runtime
    # This is so we can defer the import of these classes until runtime
    class HordeLib:  # noqa
        pass

    class SharedModelManager:  # noqa
        pass

    class ProgressReport:  # noqa
        pass


def _gpu_arch_supported(arch_list: list[str], capability: tuple[int, int]) -> bool:
    """Whether the installed CUDA torch build has a usable kernel/PTX for a device of ``capability``.

    ``torch.cuda.get_arch_list()`` reports the architectures the wheel was compiled for, as ``sm_<n>``
    binary cubins and/or ``compute_<n>`` PTX. A device of compute capability (major, minor) can run:

    * a binary ``sm_<n>`` kernel of the *same major* whose minor is <= the device minor (cubins are
      forward-compatible only within a major), or
    * any ``compute_<n>`` PTX whose (major, minor) <= the device, JIT-compiled at load time.

    If neither exists, every kernel launch raises ``cudaErrorNoKernelImageForDevice``, which ComfyUI
    swallows into a generic "no images produced" fault. This predicts that before the first launch.
    """
    dev_major, dev_minor = capability
    for entry in arch_list:
        kind, _, ver = entry.partition("_")
        if not ver.isdigit() or len(ver) < 2:
            continue
        major, minor = int(ver[:-1]), int(ver[-1])
        if kind == "sm" and major == dev_major and minor <= dev_minor:
            return True
        if kind == "compute" and (major, minor) <= (dev_major, dev_minor):
            return True
    return False


def reportable_step_counts(comfyui_progress: ComfyUIProgress | None) -> tuple[int | None, int | None]:
    """Return the (current, total) step counts worth forwarding from a progress report, or (None, None).

    Every progress report that has a real sampling position is worth reporting, including the ones
    that do not advance the step. ComfyUI clamps an error-controlled solver's progress at the nominal
    total, so its overshoot iterations all report the final step; a heartbeat that omitted the counts
    there would leave the parent's view of the slot frozen one step short of the truth, which is exactly
    the position the stuck-step watchdog needs in order to tell a final-step overshoot apart from a
    mid-run repeat loop. A report with no position yet (step 0, or a zero-step pipeline) carries nothing
    to forward.
    """
    if comfyui_progress is None or comfyui_progress.current_step <= 0 or comfyui_progress.total_steps <= 0:
        return None, None
    return comfyui_progress.current_step, comfyui_progress.total_steps


@dataclass
class _DryRunResultingImage:
    """Duck-type stand-in for hordelib's `ResultingImageReturn` used in dry-run mode."""

    rawpng: io.BytesIO
    faults: list[GenMetadataEntry] = field(default_factory=list)
    sampler_truncation: SamplerTruncationRecord | None = None
    retained_weights_evicted: bool = False


def read_sampler_truncation(result: object) -> SamplerTruncationRecord | None:
    """Read the sampler-truncation record off an inference result, if the engine attached one.

    Absent on every result from an engine without the bounded sampler, and on results whose
    sampler ran to its own completion.
    """
    truncation: SamplerTruncationRecord | None = getattr(result, "sampler_truncation", None)
    return truncation


def sampler_truncation_report(truncation: SamplerTruncationRecord | None) -> SamplerTruncationReport | None:
    """Convert an engine truncation record into the IPC report the parent disclosure path reads.

    The engine's record is a hordelib type; the parent never imports the engine, so the sample stage
    forwards the quoted numbers as a worker-owned message model instead. None passes through.
    """
    if truncation is None:
        return None
    return SamplerTruncationReport(
        nominal_steps=truncation.nominal_steps,
        iterations=truncation.iterations,
        budget_multiplier=truncation.budget_multiplier,
    )


_MODEL_UNAVAILABLE_MARKER = "is not available"
"""Substring identifying the backend's refusal to resolve a model name it does not know.

Deliberately narrow. The backend raises this while resolving the requested name against the model manager,
before it opens or maps a single weight file, which is what makes the failure safe to survive: the process
holds no half-initialised state afterwards. Every other preload failure keeps ending the process, because a
failure part-way through a real load leaves torch and the backend in an unknown condition."""


def _is_host_commit_error(error: BaseException) -> bool:
    """Whether a preload or inference failure is the host refusing to commit the checkpoint mapping.

    The backend's mapping guard raises before any weight is adopted, so the process holds nothing half-loaded
    and may stay available. Inside a job ComfyUI catches the node's exception, so the backend's pipeline error
    includes the type by name, built the way ComfyUI builds it. Imported lazily because the guard lives in the
    backend package, which a dry-run process never imports.
    """
    try:
        from hordelib.execution.zero_copy_load import HostCommitError
    except ImportError:
        return False
    if isinstance(error, HostCommitError):
        return True
    try:
        from hordelib.execution.interface import PipelineExecutionError
    except ImportError:
        return False
    if not isinstance(error, PipelineExecutionError):
        return False
    return error.exception_type == f"{HostCommitError.__module__}.{HostCommitError.__qualname__}"


def _is_cuda_context_fault(error: BaseException) -> bool:
    """Whether an inference failure is a CUDA runtime error, which leaves the process's CUDA context in doubt.

    After one, later kernels in the same process can keep failing while other processes on the card run normally.
    ComfyUI catches a node's exception inside its executor, so the backend's pipeline error includes the type by name,
    built the way ComfyUI builds it. Imported lazily because a dry-run process never imports torch or the backend.
    """
    try:
        from torch import AcceleratorError
    except ImportError:
        return False
    if isinstance(error, AcceleratorError):
        return True
    try:
        from hordelib.execution.interface import PipelineExecutionError
    except ImportError:
        return False
    if not isinstance(error, PipelineExecutionError):
        return False
    return error.exception_type == f"{AcceleratorError.__module__}.{AcceleratorError.__qualname__}"


def _is_model_unavailable_error(error: BaseException) -> bool:
    """Whether a preload failure is the backend rejecting the requested model name as unknown.

    Matched on the exception type and message rather than a dedicated exception class because the backend
    raises a plain ``ValueError`` here. Substring-based so it cannot itself raise on a surprising message.
    """
    return isinstance(error, ValueError) and _MODEL_UNAVAILABLE_MARKER in str(error)


class HordeInferenceProcess(HordeProcess):
    """Represents an inference process, which generates images."""

    _periodic_report_includes_vram: bool = True
    """Inference processes own the GPU, so their interval memory report samples device-wide VRAM."""

    _inference_semaphore: InferenceGate
    """A semaphore used to limit the number of concurrent inference jobs."""

    _vae_decode_semaphore: Semaphore

    _horde: HordeLib
    """The HordeLib instance used by this process. It is not shared between processes."""
    _shared_model_manager: SharedModelManager
    """The SharedModelManager instance used by this process. It is not shared between processes (despite the name)."""

    _active_model_name: str | None = None
    """The name of the currently active model. Note that other models may be loaded in RAM or VRAM."""
    _active_model_load_state: ModelLoadState | None = None
    """The load state last reported to the parent for the active model, or None before any report."""
    _active_model_diffusion_model_only: bool = False
    """Whether the active model's preload asked for its diffusion model alone.

    A warm repeats that request: the loader's cached entry only ever widens, so it serves the same subset as a hit,
    while asking for a component the preload left out would be a miss that reloads the checkpoint from disk."""
    _pending_load_peak_bytes: int | None = None
    """Private-RAM peak of the load just completed, sent with the next memory report and then cleared."""

    def __init__(
        self,
        process_id: int,
        process_message_queue: ProcessQueue,
        pipe_connection: Connection,
        inference_semaphore: InferenceGate,
        vae_decode_semaphore: Semaphore,
        disk_lock: Lock,
        process_launch_identifier: int,
        *,
        device_index: int = 0,
        dry_run_skip_inference: bool = False,
        dry_run_inference_delay: float = 1.0,
        gpu_sampling_lease: ClearanceLeaseProxy | None = None,
        expect_image_models: bool = True,
    ) -> None:
        """Initialise the HordeInferenceProcess.

        Args:
            process_id (int): The ID of the process. This is not the same as the process PID.
            process_message_queue (ProcessQueue): The queue the main process uses to receive messages from all worker \
                processes.
            pipe_connection (Connection): Receives `HordeControlMessage`s from the main process.
            inference_semaphore (Semaphore): A semaphore used to limit the number of concurrent inference jobs.
            vae_decode_semaphore (Semaphore): A semaphore used to limit the number of concurrent VAE decode jobs.
            disk_lock (Lock): A lock used to prevent multiple processes from accessing disk at the same time.
            process_launch_identifier (int): The identifier for the process launch.
            dry_run_skip_inference (bool, optional): Skip real inference and return a dummy image. Defaults to False.
            dry_run_inference_delay (float, optional): Seconds to sleep when dry-run inference is active. \
                Defaults to 1.0.
            gpu_sampling_lease (ClearanceLeaseProxy | None, optional): This process's own GPU denoise \
                clearance proxy, registered with hordelib so the process blocks at the sample call until the \
                parent clears it into its weight-load-plus-denoise window. None disables coordination. \
                Defaults to None.
            device_index (int, optional): The stable index of the GPU this process is pinned to. Defaults to 0.
            expect_image_models (bool, optional): Whether this worker is configured to serve image \
                generation. False for an alchemist-only (e.g. CPU) worker that loads no image models, where \
                an empty image-model database is expected rather than a fatal misconfiguration. Defaults to True.
        """
        super().__init__(
            process_id=process_id,
            process_message_queue=process_message_queue,
            pipe_connection=pipe_connection,
            disk_lock=disk_lock,
            process_launch_identifier=process_launch_identifier,
            device_index=device_index,
        )

        self._dry_run_skip_inference = dry_run_skip_inference
        self._dry_run_inference_delay = dry_run_inference_delay
        self._expect_image_models = expect_image_models
        # Only a loaded backend has a component cache to report residency from (and to evict from under RAM
        # pressure); a dry-run process has none and must not import hordelib on the report/evict paths.
        self._reports_held_components = not dry_run_skip_inference

        self._inference_semaphore = inference_semaphore
        self._vae_decode_semaphore = vae_decode_semaphore
        # The per-process GPU denoise clearance proxy (hordelib's sampling lease), or None when the lease is
        # disabled. Retained so each job can reset its per-job grant at start (see :meth:`start_inference`).
        self._gpu_sampling_lease = gpu_sampling_lease
        # The job of the next encode boundary report, set at each job start.
        self._clearance_boundary_job_id: str | None = None

        if dry_run_skip_inference:
            logger.info("Dry-run mode: skipping HordeLib/SharedModelManager initialisation")
            self._horde = None  # type: ignore[assignment]
            self._shared_model_manager = None  # type: ignore[assignment]
        else:
            # We import these here to guard against potentially importing them in the main process
            # which would create shared objects, potentially causing issues
            try:
                with logger.catch(reraise=True):
                    from hordelib.api import HordeLib, SharedModelManager
            except Exception as e:
                logger.critical(f"Failed to import HordeLib or SharedModelManager: {type(e).__name__} {e}")
                sys.exit(1)

            try:
                logger.info("Initialising HordeLib")
                with logger.catch(reraise=True):
                    self._horde = HordeLib(
                        comfyui_callback=self._comfyui_callback,
                        aggressive_unloading=True,
                    )
                    self._shared_model_manager = SharedModelManager(do_not_load_model_mangers=True)
            except Exception as e:
                logger.critical(f"Failed to initialise HordeLib: {type(e).__name__} {e}")
                sys.exit(1)

            self._verify_torch_supports_gpu()
            self._verify_accelerator_accepts_work()
            self._report_if_cpu_only_build()

            if gpu_sampling_lease is not None:
                # Coordinate the GPU denoise loop across inference processes: this process stages its
                # pipeline (checkpoint load, prompt encode) freely, then blocks at the sample call until the
                # parent clears it into its weight-load-plus-denoise window, so the GPU stays busy
                # back-to-back across jobs without heavy pairs co-loading weights.
                from hordelib.api import set_gpu_sampling_lease

                from horde_worker_regen.process_management.scheduling.clearance_lease import (
                    CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
                )

                # A shorter acquire timeout than the inference step-timeout kill deadline: a clearance-starved
                # child degrades into unpriced sampling (resuming step heartbeats) well before the hung-process
                # watchdog could mistake its clearance wait for a hang.
                set_gpu_sampling_lease(
                    gpu_sampling_lease,
                    acquire_timeout_seconds=CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
                )
                # The parent builds the proxy with a stage permit only under two-phase clearance. A hordelib
                # without the stage lease keeps loading the weights inside the sample window.
                stage_lease = gpu_sampling_lease.stage_lease
                if stage_lease is not None:
                    try:
                        from hordelib.api import set_gpu_stage_lease
                    except ImportError:
                        logger.info("hordelib has no stage lease; clearing each job's weights and denoise together")
                    else:
                        set_gpu_stage_lease(stage_lease)
                        logger.info("Registered GPU weight-stage lease for two-phase clearance")
                # hordelib releases the text encoder just before the first lease acquire of a job. The report sent
                # there is the encode boundary that the parent books the job's sampling charge against.
                gpu_sampling_lease.set_wait_entry_callback(self._send_clearance_wait_entry_report)
                # hordelib releases the stage lease once the weights are on the card. The parent nets the job's
                # sample charge by the slot's last report, so the report sent there shows the weights at once.
                gpu_sampling_lease.set_stage_release_callback(self._send_inference_memory_report)
                logger.info("Registered GPU denoise clearance proxy for cross-process pipelining")

            # Subprocesses never download model references: the parent process owns downloading and
            # has already written the converted files to disk. Pre-build an offline reference manager
            # so hordelib reuses it (instead of forcing a per-subprocess network fetch/convert).
            from horde_worker_regen.reference_helper import ensure_offline_reference_manager

            ensure_offline_reference_manager()

            # A boot progress beat before the model-manager load, which scans every model database under the
            # shared disk lock and can block on a busy host. No heartbeat is legal while starting (the main
            # loop is not running yet), so this repeat of the current state is the only liveness the parent
            # gets between the end of the hordelib bring-up and the slot reporting itself ready.
            self.send_process_state_change_message(
                process_state=HordeProcessState.PROCESS_STARTING,
                info="Loading model managers",
            )

            SharedModelManager.load_model_managers(
                multiprocessing_lock=self.disk_lock,
                # Reference saves are coordinated by this process under disk_lock; the lora
                # manager's per-process backup copies are unnecessary churn.
                lora_reference_backups=False,
                # The dedicated download process is the sole writer of the ad-hoc LoRA/TI caches; an
                # inference child only resolves already-present files, so it opens those managers read
                # only. Reads still coordinate with the writer through ``multiprocessing_lock``.
                adhoc_read_only=True,
            )

            if SharedModelManager.manager.compvis is None:
                logger.critical("Failed to initialise SharedModelManager")
                self.send_process_state_change_message(
                    process_state=HordeProcessState.PROCESS_ENDED,
                    info="Failed to initialise compvis in SharedModelManager",
                )
                sys.exit(1)

            # An alchemist-only worker (e.g. a CPU install) legitimately loads no image models; alchemy
            # graph and CLIP forms run through their own managers, so an empty image-model database is
            # expected there rather than a fatal misconfiguration. Only image-serving workers require a
            # model to be present.
            if self._expect_image_models and len(SharedModelManager.manager.compvis.available_models) == 0:
                # A model may have only just landed via the background download process; re-scan the
                # on-disk database a few times before giving up, so we do not hard-crash on a race
                # with a just-completed download. The main process only starts inference once at least
                # one model is present, so reaching this branch at all is already unusual.
                for _ in range(5):
                    time.sleep(2)
                    SharedModelManager.manager.compvis.load_model_database()
                    if len(SharedModelManager.manager.compvis.available_models) > 0:
                        break
                else:
                    logger.critical("No models available in SharedModelManager")
                    self.send_process_state_change_message(
                        process_state=HordeProcessState.PROCESS_ENDED,
                        info="No models available in SharedModelManager",
                    )
                    sys.exit(1)

        logger.info("HordeInferenceProcess initialised")

        self.send_process_state_change_message(
            process_state=HordeProcessState.WAITING_FOR_JOB,
            info="Waiting for job",
        )

    def _report_if_cpu_only_build(self) -> None:
        """Tell the parent when the installed torch is a CPU-only build, so it stops popping image jobs.

        Image generation on CPU is impractically slow, so a CPU-only torch build must not serve dreamer
        work even when the torch-free orchestrator's install sentinel (``bin/backend``) was never set to
        ``cpu`` (a manually installed CPU torch is the motivating case). The torch-bearing child is
        authoritative about the build, so it reports the fact; the parent latches it and the image popper
        stops, while alchemy (which runs acceptably on CPU) keeps serving on the safety process and the
        auxiliary lanes; no alchemy form runs here. Unlike :meth:`_verify_torch_supports_gpu` this never
        exits: the parent decides what becomes of the pool once it has the report.

        Build-based on purpose: it keys on the torch *build* having no GPU backend, so a merely masked or
        broken GPU on a real GPU build is not mistaken for a CPU install (which would wrongly disable image
        generation). Advisory and self-contained: any error determining the build type is logged and
        ignored (the check must never crash the process).
        """
        try:
            from hordelib.utils.torch_memory import torch_build_is_cpu_only

            is_cpu_build = torch_build_is_cpu_only()
        except Exception as e:
            logger.debug(f"Could not determine whether torch is a CPU-only build: {type(e).__name__} {e}")
            return

        if not is_cpu_build:
            return

        logger.warning(
            "The installed PyTorch is a CPU-only build, so image generation is disabled (it would run "
            "~100x slower); this worker will serve alchemy only. Reinstall a GPU build to enable image "
            "generation.",
        )
        # The info string is the operator-facing reason the parent relays verbatim to the TUI; keep it
        # self-contained (no torch references the parent would have to interpret).
        self.send_process_state_change_message(
            process_state=HordeProcessState.TORCH_BUILD_CPU_ONLY,
            info=(
                "Installed PyTorch is a CPU-only build; image generation is disabled (CPU inference is "
                "impractically slow). Alchemy forms continue to run. Reinstall a GPU build to enable image "
                "generation."
            ),
        )

    def _verify_torch_supports_gpu(self) -> None:
        """Fail fast (with an actionable message) when the installed torch does not carry kernels for this GPU.

        A torch wheel built for the wrong CUDA architecture set (e.g. a cu126 build on a Blackwell card,
        or a CUDA 13 build on a pre-Turing card) raises ``cudaErrorNoKernelImageForDevice`` at the first
        kernel launch. ComfyUI swallows that into a generic "no images produced" RuntimeError, so without
        this check the cause surfaces only as a stream of faults, the resource breaker never fires, and
        the worker self-pauses without ever naming the real problem. Detecting it here turns a silent,
        every-job failure into one clear instruction to reinstall the matching backend.

        On a mismatch the child reports ``TORCH_GPU_INCOMPATIBLE`` (so the torch-free orchestrator latches
        a stop-popping flag and the TUI surfaces it) and exits; the crash-loop breaker then quarantines the
        slot rather than respawning into the same failure. Reporting *before* the slot ever advertises
        readiness guarantees the parent latches the flag before it could dispatch a job here.

        Advisory and self-contained: any error querying torch is logged and ignored (the check must never
        be what crashes the process), and non-CUDA builds (ROCm/DirectML/CPU) are skipped since their
        arch tags do not apply.
        """
        try:
            import torch

            if not torch.cuda.is_available():
                return
            arch_list = torch.cuda.get_arch_list()
            # Only CUDA builds tag architectures as sm_/compute_; ROCm reports gfx*, so skip those.
            if not any(arch.startswith("sm_") for arch in arch_list):
                return
            capability = torch.cuda.get_device_capability(self.device_index)
            if _gpu_arch_supported(arch_list, capability):
                return
            device_name = torch.cuda.get_device_name(self.device_index)
            # The wheel's build tag (e.g. "12.6" -> a cu126 build) names *which* build was installed, so a
            # support log ties the mismatch straight back to the installer's choice without guesswork.
            torch_build = getattr(torch.version, "cuda", None)
            torch_version = getattr(torch, "__version__", "?")
        except Exception as e:
            logger.debug(f"Could not verify torch GPU architecture support: {type(e).__name__} {e}")
            return

        cap_tag = f"sm_{capability[0]}{capability[1]}"
        build_tag = f"CUDA {torch_build}" if torch_build else "an unknown CUDA"
        logger.critical(
            f"The installed PyTorch ({torch_version}, {build_tag} build) "
            "does not include CUDA kernels for this GPU. "
            f"{device_name} is compute capability {capability[0]}.{capability[1]} ({cap_tag}), but this "
            f"torch build only supports {' '.join(arch_list)}. Every job would fail at the first kernel "
            f"launch with 'no kernel image is available for execution on the device'. Reinstall the worker "
            f"so the installer picks the matching CUDA backend for your GPU and driver (update.cmd, or "
            f"re-run the installer), and update your NVIDIA driver if the installer asks for a newer one.",
        )
        # The info string is the operator-facing reason the parent relays verbatim to the TUI; keep it
        # self-contained (no torch references the parent would have to interpret).
        self.send_process_state_change_message(
            process_state=HordeProcessState.TORCH_GPU_INCOMPATIBLE,
            info=(
                f"The installed PyTorch ({build_tag} build) does not include CUDA kernels for {device_name} "
                f"(compute capability {cap_tag}). Reinstall the worker to get the matching CUDA backend, "
                f"and update your NVIDIA driver if asked. The worker will not pop jobs until this is fixed."
            ),
        )
        sys.exit(1)

    def _verify_accelerator_accepts_work(self) -> None:
        """Stop at start, with the cause stated, when the device refuses the first tensor moved to it.

        A host driver fault leaves torch able to enumerate the device and read its memory while every move of
        a tensor onto it raises. NVIDIA user-space libraries that no longer match the loaded kernel module do
        this. Without this check the slot reports ready, the worker pops, and each job faults at its first
        weight load, which the horde counts as a drop. No restart of the worker repairs the host, so the
        child reports ``ACCELERATOR_UNUSABLE`` for the parent to hold intake on, and exits.

        The move is one element to the device the backend loads weights onto, released again before the slot
        reports ready, so a working device is left as it was. A CPU device is skipped. An error finding the
        device is logged and ignored, since this check must not be what stops a working process.
        """
        try:
            import torch
            from hordelib.comfy_horde import get_torch_device

            device = get_torch_device()
        except Exception as e:
            logger.debug(f"Could not resolve the execution device for the accelerator check: {type(e).__name__} {e}")
            return
        if device.type == "cpu":
            return

        try:
            probe = torch.zeros(1).to(device)
            del probe
        except Exception as error:
            cause = f"{type(error).__name__}: {error}".strip()
            logger.critical(
                f"The accelerator ({device}) refused a one-element allocation at start: {cause} "
                "The installed PyTorch matches this device, so the fault is in the host's driver. Every job "
                "would fail at its first weight load. Reboot the host, or reload its GPU driver modules, then "
                "restart the worker.",
            )
            # The info string is the operator-facing reason the parent relays verbatim to the TUI.
            self.send_process_state_change_message(
                process_state=HordeProcessState.ACCELERATOR_UNUSABLE,
                info=(
                    f"The accelerator ({device}) refused work at start ({cause[:300]}). This is a host driver "
                    "fault. Reboot the host or reload its GPU driver modules, then restart the worker. The "
                    "worker will not pop jobs until then."
                ),
            )
            sys.exit(1)

    def _comfyui_callback(self, label: str, data: dict, _id: str) -> None:  # pyrefly: ignore[implicit-any-type-argument] - we don't control the type signature of this callback
        self.send_heartbeat_message(heartbeat_type=HordeHeartbeatType.PIPELINE_STATE_CHANGE)

    @override
    def get_vram_usage_mb(self) -> int:
        """Return VRAM used, or 0 in dry-run mode where torch is unavailable."""
        if self._dry_run_skip_inference:
            return 0
        return super().get_vram_usage_mb()

    @override
    def get_vram_total_mb(self) -> int:
        """Return total VRAM, or 0 in dry-run mode where torch is unavailable."""
        if self._dry_run_skip_inference:
            return 0
        return super().get_vram_total_mb()

    @override
    def send_memory_report_message(
        self,
        include_vram: bool = False,
        ram_private_peak_bytes: int | None = None,
        *,
        clearance_wait_entry: bool = False,
        clearance_wait_job_id: str | None = None,
    ) -> bool:
        """Send a memory report message to the main process.

        The first report after a preload carries that load's private-RAM peak; the parent learns a
        checkpoint's staging price only from such a report.

        Args:
            include_vram (bool, optional): Whether or not to include VRAM usage in the report. Defaults to False.
            ram_private_peak_bytes (int | None, optional): A load peak to report instead of the pending one.
            clearance_wait_entry (bool, optional): Whether the report is the job's encode boundary.
            clearance_wait_job_id (str | None, optional): The job of that boundary, or None.

        Returns:
            bool: Whether or not the message was sent successfully.
        """
        if ram_private_peak_bytes is None:
            ram_private_peak_bytes, self._pending_load_peak_bytes = self._pending_load_peak_bytes, None
        if not super().send_memory_report_message(
            include_vram=include_vram,
            ram_private_peak_bytes=ram_private_peak_bytes,
            clearance_wait_entry=clearance_wait_entry,
            clearance_wait_job_id=clearance_wait_job_id,
        ):
            self._end_process = True

        return not self._end_process

    @logger.catch(reraise=True)
    def on_horde_model_state_change(
        self,
        horde_model_name: str,
        process_state: HordeProcessState,
        horde_model_state: ModelLoadState,
        time_elapsed: float | None = None,
        vram_unload_refused: bool = False,
        info: str | None = None,
    ) -> None:
        """Update the main process with the current process state and model state.

        Args:
            horde_model_name (str): The name of the model.
            process_state (HordeProcessState): The state of the process.
            horde_model_state (ModelLoadState): The state of the model.
            time_elapsed (float | None, optional): The time elapsed during the last operation, if applicable. \
                Defaults to None.
            vram_unload_refused (bool, optional): Whether the device refused this VRAM unload, so the
                parent keeps the slot recorded as VRAM-resident. Defaults to False.
            info (str | None, optional): A marker the parent reads for the cause of a failed load
                (:data:`HOST_COMMIT_FAILED_INFO`). None sends the descriptive default.
        """
        if horde_model_name == self._active_model_name:
            self._active_model_load_state = horde_model_state
        model_update_message = HordeModelStateChangeMessage(
            process_state=process_state,
            process_id=self.process_id,
            process_launch_identifier=self.process_launch_identifier,
            info=f"Model {horde_model_name} {horde_model_state.name}" if info is None else info,
            horde_model_name=horde_model_name,
            horde_model_state=horde_model_state,
            time_elapsed=time_elapsed,
            vram_unload_refused=vram_unload_refused,
        )
        self.process_message_queue.put(model_update_message)

        self.send_memory_report_message(include_vram=True)

    def download_callback(
        self,
        downloaded_bytes: int,
        total_bytes: int,
    ) -> None:
        """Handle the callback for progress when a model is being downloaded.

        Args:
            downloaded_bytes (int): The number of bytes downloaded so far.
            total_bytes (int): The total number of bytes to download.
        """
        # TODO
        if downloaded_bytes % (total_bytes / 20) == 0:
            self.send_process_state_change_message(
                process_state=HordeProcessState.DOWNLOADING_MODEL,
                info=f"Downloading model ({downloaded_bytes} / {total_bytes})",
            )

    def download_model(self, horde_model_name: str) -> None:
        """Download a model as defined in the horde model reference.

        Args:
            horde_model_name (str): The name of the model to download.\
        """
        # TODO
        self.send_process_state_change_message(
            process_state=HordeProcessState.DOWNLOADING_MODEL,
            info=f"Downloading model {horde_model_name}",
        )

        if self._shared_model_manager.manager.is_model_available(horde_model_name):
            logger.info(f"Model {horde_model_name} already downloaded")

        time_start = time.time()

        success = self._shared_model_manager.manager.download_model(horde_model_name, self.download_callback)

        if success:
            self.send_process_state_change_message(
                process_state=HordeProcessState.DOWNLOAD_COMPLETE,
                info=f"Downloaded model {horde_model_name}",
                time_elapsed=time.time() - time_start,
            )

        self.on_horde_model_state_change(
            process_state=HordeProcessState.WAITING_FOR_JOB,
            horde_model_name=horde_model_name,
            horde_model_state=ModelLoadState.ON_DISK,
        )

    def _resolve_aux_models(
        self,
        job_info: ImageGenerateJobPopResponse,
        skipped_aux: list[AuxModelRef] | None = None,
    ) -> bool:
        """Confirm every LoRA/TI a job references is already on disk, using no network.

        The dedicated download process places a job's auxiliary files on disk before the job becomes
        dispatchable, so by inference time they are expected to be present. This performs a disk-and-memory
        only recheck: a stale-reference reload (to pick up files another process wrote) followed by a
        per-entry presence probe. It never fetches, so the ``inference_step_timeout`` watchdog cannot
        mistake a download for a hung sampler. A file listed in ``skipped_aux`` was terminally rejected from
        ad-hoc download (invalid, too large, or NSFW on an SFW-only worker) and is tolerated as intentionally
        absent: the generator skips it and records a fault-metadata entry. Any other missing file returns
        ``False`` and the caller faults the job retryably, and the parent's prefetch reconcile sweep requests the
        file from the download process again.

        Args:
            job_info (ImageGenerateJobPopResponse): The job whose auxiliary references are checked.
            skipped_aux (list[AuxModelRef] | None): Auxiliary files terminally rejected from ad-hoc download,
                tolerated as intentionally absent instead of faulting the job.

        Returns:
            bool: ``True`` when every referenced LoRA/TI resolves on disk or is tolerated as skipped (or the
                job references none), ``False`` on the first unresolved reference not in ``skipped_aux``.
        """
        if self._dry_run_skip_inference or self._shared_model_manager is None:
            return True

        loras = job_info.payload.loras or []
        tis = job_info.payload.tis or []
        if not loras and not tis:
            return True

        skipped = skipped_aux or []
        skipped_loras = {(ref.name, bool(ref.is_version)) for ref in skipped if ref.kind is AuxModelKind.LORA}
        skipped_tis = {ref.name for ref in skipped if ref.kind is AuxModelKind.TI}

        manager = self._shared_model_manager.manager
        lora_manager = manager.lora
        ti_manager = manager.ti

        if loras and lora_manager is not None:
            lora_manager.refresh_reference_if_stale()
        if tis and ti_manager is not None:
            ti_manager.refresh_reference_if_stale()

        for lora_entry in loras:
            if lora_manager is None or not lora_manager.is_lora_available(
                lora_entry.name,
                is_version=bool(lora_entry.is_version),
            ):
                if (lora_entry.name, bool(lora_entry.is_version)) in skipped_loras:
                    logger.info(
                        f"LoRA {lora_entry.name!r} for job {job_info.id_} was rejected from ad-hoc download; "
                        "generating without it.",
                    )
                    continue
                logger.warning(
                    f"LoRA {lora_entry.name!r} for job {job_info.id_} is not present on disk at dispatch; "
                    "faulting the job so the parent re-requests its prefetch.",
                )
                return False

        for ti_entry in tis:
            if ti_manager is None or ti_manager.fuzzy_find_ti_key(ti_entry.name) is None:
                if ti_entry.name in skipped_tis:
                    logger.info(
                        f"Textual inversion {ti_entry.name!r} for job {job_info.id_} was rejected from ad-hoc "
                        "download; generating without it.",
                    )
                    continue
                logger.warning(
                    f"Textual inversion {ti_entry.name!r} for job {job_info.id_} is not present on disk at "
                    "dispatch; faulting the job so the parent re-requests its prefetch.",
                )
                return False

        return True

    @logger.catch(reraise=True)
    def _device_reservation_mb(self) -> int | None:
        """Return the process's device reservation in MB, or None without a GPU allocator.

        Read the reservation without resetting the allocator's peak counter. The memory report resets it.
        """
        from hordelib.api import get_process_vram_stats

        stats = get_process_vram_stats(reset_peak=False)
        return stats.reserved_mb if stats is not None else None

    def preload_model(
        self,
        horde_model_name: str,
        will_load_loras: bool,
        seamless_tiling_enabled: bool,
        job_info: ImageGenerateJobPopResponse,
        diffusion_model_only: bool = False,
    ) -> None:
        """Preload a model into RAM.

        Args:
            horde_model_name (str): The name of the model to preload.
            will_load_loras (bool): Whether or not the model will be loaded into VRAM.
            seamless_tiling_enabled (bool): Whether or not seamless tiling is enabled.
            job_info (ImageGenerateJobPopResponse): The job the model is being preloaded for.
            diffusion_model_only (bool): Load only the diffusion model; the job's encoders and decoder run on
                the component and VAE lanes.
        """
        logger.debug(f"Currently active model is {self._active_model_name}. Requested model is {horde_model_name}")
        self._last_preload_host_commit_refused = False

        if not horde_model_name or not horde_model_name.strip():
            # A blank name is a bad argument, not a sick process: nothing has been touched, so the backend and
            # torch are exactly as they were. Report it as a load failure (the parent already handles that,
            # faulting the job for reissue) and stay in the loop, rather than letting the exception escape the
            # control-message handler and end an otherwise healthy slot over one unservable job.
            logger.error(
                f"Refusing to preload a blank model name (got {horde_model_name!r}) for job "
                f"{job_info.id_}; reporting a load failure and staying available.",
            )
            self.on_horde_model_state_change(
                process_state=HordeProcessState.PRELOADING_FAILED,
                horde_model_name=horde_model_name,
                horde_model_state=ModelLoadState.FAILED,
            )
            return

        if self._active_model_name == horde_model_name:
            return

        if self._is_busy:
            logger.warning("Cannot preload model while busy")

        if not self._dry_run_skip_inference:
            self.clear_gc_and_torch_cache()

        logger.debug(f"Preloading model {horde_model_name}")

        if self._active_model_name is not None and self._active_model_name != horde_model_name:
            self.on_horde_model_state_change(
                process_state=HordeProcessState.UNLOADED_MODEL_FROM_RAM,
                horde_model_name=self._active_model_name,
                horde_model_state=ModelLoadState.ON_DISK,
            )
            # The parent has now been notified that the previous model is gone, so the child's record matches. A
            # load that fails below does not leave an active model, and a later START_INFERENCE mismatch reports that.
            self._active_model_name = None
            self._active_model_load_state = None
            self._active_model_diffusion_model_only = False

        self.on_horde_model_state_change(
            process_state=HordeProcessState.PRELOADING_MODEL,
            horde_model_name=horde_model_name,
            horde_model_state=ModelLoadState.LOADING,
        )

        time_start = time.time()
        peak_sampler = PrivateRamPeakSampler()
        device_reserved_before_mb = self._device_reservation_mb()

        if not self._dry_run_skip_inference:
            with contextlib.nullcontext():  # self.disk_lock:
                try:
                    with peak_sampler:
                        try:
                            self._horde.preload_model(
                                horde_model_name,
                                will_load_loras=will_load_loras,
                                seamless_tiling_enabled=seamless_tiling_enabled,
                                diffusion_model_only=diffusion_model_only,
                            )
                        except TypeError:
                            # An older horde-engine predates the component-only preload; load the full checkpoint.
                            self._horde.preload_model(
                                horde_model_name,
                                will_load_loras=will_load_loras,
                                seamless_tiling_enabled=seamless_tiling_enabled,
                            )
                except Exception as preload_error:
                    # A load failure is a property of the *model* (an unsupported/corrupt checkpoint the
                    # backend cannot load), not of this process, but the backend may have left torch/ComfyUI
                    # in an indeterminate state, so the process still ends after reporting. Naming the model in
                    # a FAILED state lets the parent quarantine that specific model after repeated failures
                    # rather than mistaking a deterministically-unloadable model for a sick slot and churning
                    # the pool. The control-message handler logs and ends the process when this re-raises.
                    logger.error(
                        f"Failed to preload model {horde_model_name}: {type(preload_error).__name__} {preload_error}",
                    )
                    if _is_host_commit_error(preload_error):
                        # The host refused the checkpoint mapping before a weight was adopted, which is a
                        # memory condition of the moment. Reported under its own marker so the parent counts
                        # nothing against the model, and the slot stays available for the next load the
                        # admission lets through. The parent offers a load only to a slot reporting idle, and
                        # no later message of this handler reports it, so the idle report follows here.
                        self._last_preload_host_commit_refused = True
                        self.on_horde_model_state_change(
                            process_state=HordeProcessState.PRELOADING_FAILED,
                            horde_model_name=horde_model_name,
                            horde_model_state=ModelLoadState.FAILED,
                            info=HOST_COMMIT_FAILED_INFO,
                        )
                        self.send_process_state_change_message(
                            process_state=HordeProcessState.WAITING_FOR_JOB,
                            info="Waiting for job",
                        )
                        return
                    self.on_horde_model_state_change(
                        process_state=HordeProcessState.PRELOADING_FAILED,
                        horde_model_name=horde_model_name,
                        horde_model_state=ModelLoadState.FAILED,
                    )
                    if _is_model_unavailable_error(preload_error):
                        # The backend rejected the name before touching any weights, so nothing loaded and
                        # nothing is half-loaded. The failure is already reported; ending the process here
                        # would turn one unservable job into a full slot replacement with a backend re-init,
                        # and a repeating cause into a churn loop. Stay in the loop for the next job.
                        return
                    raise

        logger.info(f"Preloaded model {horde_model_name}")
        # Under the clearance lease, the parent prices only the load into system RAM. The price excludes any
        # device memory used by the preload. The backend selects the diffusion model's initial device based on
        # measured free memory, independently of the parent.
        device_reserved_after_mb = self._device_reservation_mb()
        logger.debug(
            f"Preload of {horde_model_name} moved this process's device reservation from "
            f"{device_reserved_before_mb} MB to {device_reserved_after_mb} MB.",
        )
        self._active_model_name = horde_model_name
        self._active_model_diffusion_model_only = diffusion_model_only
        self._pending_load_peak_bytes = peak_sampler.peak_bytes
        self.on_horde_model_state_change(
            process_state=HordeProcessState.PRELOADED_MODEL,
            horde_model_name=horde_model_name,
            horde_model_state=ModelLoadState.LOADED_IN_RAM,
            time_elapsed=time.time() - time_start,
        )

        self.send_memory_report_message(include_vram=True)

    def warm_model(self, horde_model_name: str) -> None:
        """Start re-reading the held model's checkpoint pages from disk, ahead of a dispatch.

        The weights are views over the checkpoint file, so pages the host dropped while the lane idled would
        otherwise be faulted in by the move into VRAM after the sampling lease is held. A preload request that hits
        the loader's cache starts hordelib's asynchronous prefetch of the served components and returns, so the
        child stays ``WAITING_FOR_JOB`` and reports no model state. The request repeats the last preload's
        component subset; ``will_load_loras`` and seamless tiling do not key the cache.

        A request naming another model, or arriving while a job runs, is stale and is dropped: the parent's next
        dispatch or preload says what the lane does next. So is one for a checkpoint the component cache no
        longer holds, since the loader would answer it with a cold load from disk.

        Args:
            horde_model_name (str): The model the parent believes this lane holds.
        """
        if self._active_model_name != horde_model_name or self._is_busy:
            logger.debug(
                f"Ignoring a warm of {horde_model_name}: the active model is {self._active_model_name} "
                f"and the process is {'busy' if self._is_busy else 'idle'}",
            )
            return

        if not self._dry_run_skip_inference:
            held = self._collect_held_components()
            if held is None or not holds_model(held, horde_model_name):
                logger.debug(f"Ignoring a warm of {horde_model_name}: its checkpoint is not in the component cache")
                return
            try:
                self._horde.preload_model(
                    horde_model_name,
                    will_load_loras=False,
                    seamless_tiling_enabled=False,
                    diffusion_model_only=self._active_model_diffusion_model_only,
                )
            except Exception as warm_error:
                if not _is_host_commit_error(warm_error):
                    raise
                # The loader answered the warm with a fresh mapping of the checkpoint (the cache lacked a
                # component the request named) and the host refused to commit it. Nothing was adopted and the
                # held weights are as they were, so the lane stays available and the dispatch loads what it needs.
                logger.warning(
                    f"Warm of {horde_model_name} skipped: {warm_error}",
                )
                return

        logger.debug(f"Warming {horde_model_name}'s checkpoint pages ahead of a dispatch")
        self.send_memory_report_message()

    _is_busy: bool = False

    _start_inference_time: float = 0.0

    _current_job_inference_steps_complete: bool = False
    _sampling_window: SamplingWindow | None = None

    _first_step_report_sent: bool = False
    """Whether this job's first sampling step has sent its memory report.

    The parent books a dispatched job's VRAM as a planned charge that decays only as this process's reported
    reservation grows, and the interval reporter can miss a sample shorter than its period entirely. The report at
    the first step, with the weights and the first step's activations allocated, lets that charge decay while the
    job samples instead of standing beside the allocation it describes."""
    _vae_lock_was_acquired: bool = False
    _inference_slot_released: bool = False

    _last_progress_step_seen: int | None = None
    """The sampling step reported by the previous progress callback for the current job, or None."""
    _nonadvancing_progress_repeats: int = 0
    """Consecutive progress callbacks at the same step without advancing (0 while sampling advances).

    A healthy generation reports each step (including the last) once, so this stays 0. It climbs only
    when ComfyUI loops on a single step and never returns; it is forwarded on every heartbeat so the
    parent's stuck-step watchdog can reap this slot, since the child cannot abort the wedged call itself
    (hordelib swallows exceptions raised inside the progress callback)."""

    _last_job_inference_rate: str | None = None
    _current_job_kept_model_resident: bool = False
    """Whether the job now finishing was dispatched with the keep-model-resident hint.

    Decides the post-job model-state report: LOADED_IN_VRAM only when the eviction was actually
    deferred, LOADED_IN_RAM otherwise. The parent's retention gate reads that map to enforce a single
    VRAM-resident model per card, so reporting VRAM residency for weights hordelib just evicted would
    make every recently-active sibling look like a resident and starve retention."""
    _retained_weights_evicted: bool = False
    """Whether the engine reported that the job now finishing lost its retained weights to the backend.

    ComfyUI frees other models on the device to fund an allocation, so a checkpoint held under a
    retention grant can be gone by the time the job ends. The parent's retained-resident record is a
    prediction made at dispatch, so it stays wrong for the rest of the session unless the divergence is
    reported; this latches the engine's verdict for the reconciliation that follows the result."""
    _last_inference_error: str | None = None
    """Summary of the exception that failed the current job's inference, or None if it succeeded.

    Surfaced as the faulted result's ``info`` so the main process can both log a real reason (previously
    a faulted result carried only the empty rate string) and classify a resource/OOM failure for retry."""
    _last_inference_cuda_context_fault: bool = False
    """Whether the exception that failed the current job was a CUDA runtime error (see ``_is_cuda_context_fault``)."""
    _last_inference_host_commit_refused: bool = False
    """Whether the exception that failed the current job was the host refusing a checkpoint commit.

    See ``_is_host_commit_error``. The parent requeues such a job against host memory, so the child never
    retries it itself."""
    _last_preload_host_commit_refused: bool = False
    """Whether the most recent preload failed because the host refused to commit the checkpoint mapping.

    A dispatch that preloads its own model reads this to fault the job back for re-admission. Running the
    pipeline instead would load the checkpoint inside the job without the mapping guard, under the same host
    memory condition that refused the preload."""

    def _note_sampling_step(self) -> None:
        now = time.monotonic()
        if self._sampling_window is None:
            self._sampling_window = SamplingWindow(first_step=now, last_step=now)
        else:
            self._sampling_window.last_step = now

    def _sampling_window_with_lease_wait(self) -> SamplingWindow | None:
        """Return the job's sampling window carrying the lease wait the proxy measured, taking the wait once.

        A job that never reached its first step has no window, and its wait is dropped with it.
        """
        window = self._sampling_window
        if self._gpu_sampling_lease is None:
            return window
        lease_wait = self._gpu_sampling_lease.take_job_lease_wait()
        if window is None:
            return None
        return window.model_copy(
            update={"lease_wait_seconds": lease_wait.seconds, "lease_timed_out": lease_wait.timed_out}
        )

    def _send_inference_memory_report(self) -> None:
        """Send a precise boundary VRAM report at a stage transition (sampling done, VAE decode).

        These stage-boundary reports include the working set at a known moment and complement the reporter
        thread's interval sampling, which runs independently while the main loop is blocked in the GPU op.
        """
        self.send_memory_report_message(include_vram=True)

    def _send_clearance_wait_entry_report(self) -> None:
        """Send the job's encode boundary report, marked with the job of the report.

        The proxy runs this once per job on the first lease acquire, after hordelib released the text encoder.
        The parent books a granted job's sampling charge against this report, and it is the one report that shows
        a staged sibling's encode is done.
        """
        self.send_memory_report_message(
            include_vram=True,
            clearance_wait_entry=True,
            clearance_wait_job_id=self._clearance_boundary_job_id,
        )

    def _release_inference_slot(self) -> None:
        """Release this job's sampling-concurrency slot, at most once per job.

        The slot is freed the moment sampling finishes (before VAE decode) so a queued job can
        begin sampling on the GPU while this job decodes VAE, rather than the slot sitting idle
        through VAE and result hand-off. This mirrors the long-standing early release at the
        post-processing boundary, extended to the sampling->VAE boundary so plain (no-PP) jobs
        overlap too. Idempotent: the post-sampling release and the ``finally`` cleanup both call
        this, so the semaphore can never be released twice (which would over-subscribe it and
        admit more concurrent sampling than ``max_threads``).
        """
        if self._inference_slot_released:
            return
        self._inference_slot_released = True
        try:
            self._inference_semaphore.release()
            logger.debug("Released inference semaphore (sampling slot freed for the next job)")
        except Exception as e:
            logger.error(f"Failed to release inference semaphore: {type(e).__name__} {e}")

    def progress_callback(
        self,
        progress_report: ProgressReport,
    ) -> None:
        """Handle progress updates from the HordeLib instance.

        Args:
            progress_report (ProgressReport): The progress report from the HordeLib instance.
        """
        from hordelib.api import ComfyUIProgressUnit, log_free_ram

        # Track non-advancing sampling progress before any early return, so the post-completion repeats
        # (the wedge signature: ComfyUI re-reporting the final step forever) are counted too. A healthy
        # job reports each step once, so an advancing step resets the counter to 0.
        reported_step = (
            progress_report.comfyui_progress.current_step if progress_report.comfyui_progress is not None else None
        )
        if reported_step is not None:
            if reported_step == self._last_progress_step_seen:
                self._nonadvancing_progress_repeats += 1
            else:
                self._nonadvancing_progress_repeats = 0
                self._last_progress_step_seen = reported_step

        saturated_current_step, saturated_total_steps = reportable_step_counts(progress_report.comfyui_progress)

        if reported_step is not None and reported_step > 0 and not self._current_job_inference_steps_complete:
            self._note_sampling_step()

        if self._current_job_inference_steps_complete:
            if not self._vae_lock_was_acquired:
                self._vae_lock_was_acquired = True
                # Sampling is done; free the slot so the next job can sample on the GPU while we
                # wait our turn for and then perform the (VRAM-serialized) VAE decode.
                self._release_inference_slot()
                self._vae_decode_semaphore.acquire()
                log_free_ram()
                logger.debug("Acquired VAE decode semaphore")
                self._send_inference_memory_report()

            self.send_heartbeat_message(
                heartbeat_type=HordeHeartbeatType.PIPELINE_STATE_CHANGE,
                current_step=saturated_current_step,
                total_steps=saturated_total_steps,
                nonadvancing_step_repeats=self._nonadvancing_progress_repeats,
            )
            return

        if progress_report.comfyui_progress is not None and progress_report.comfyui_progress.current_step == (
            progress_report.comfyui_progress.total_steps
        ):
            self.send_heartbeat_message(
                heartbeat_type=HordeHeartbeatType.PIPELINE_STATE_CHANGE,
                current_step=saturated_current_step,
                total_steps=saturated_total_steps,
                nonadvancing_step_repeats=self._nonadvancing_progress_repeats,
            )
            self._current_job_inference_steps_complete = True
            self._send_inference_memory_report()
            logger.debug("Current job inference steps complete")
        elif progress_report.comfyui_progress is not None and progress_report.comfyui_progress.current_step > 0:
            warning = None

            if progress_report.comfyui_progress.rate_unit == ComfyUIProgressUnit.SECONDS_PER_ITERATION and (
                progress_report.comfyui_progress.rate > 2.5 and progress_report.comfyui_progress.current_step > 1
            ):
                warning = (
                    f"{progress_report.comfyui_progress.rate} seconds *per iteration* for step "
                    f"{progress_report.comfyui_progress.current_step}/{progress_report.comfyui_progress.total_steps} "
                    f"for model {self._active_model_name}. "
                    "These are the typical expected speeds: "
                    "SD15: >4 it/s, SDXL >2 it/s, Flux >0.5 it/s. "
                    "If you see this message for most jobs, consider using fewer threads, adjusting the batch size, "
                    "removing the model type triggering this message or turning off other features."
                )

            self._last_job_inference_rate = (
                f"{progress_report.comfyui_progress.rate:.2f} "
                f"{progress_report.comfyui_progress.rate_unit.name.lower().replace('_', ' ')}"
            )

            # Normalize the rate to iterations/second regardless of how it was reported
            # (-1.0 means not yet known and is passed through).
            rate = progress_report.comfyui_progress.rate
            if progress_report.comfyui_progress.rate_unit == ComfyUIProgressUnit.SECONDS_PER_ITERATION:
                rate = 1.0 / rate if rate > 0 else -1.0

            self.send_heartbeat_message(
                heartbeat_type=HordeHeartbeatType.INFERENCE_STEP,
                process_warning=warning,
                percent_complete=progress_report.comfyui_progress.percent,
                current_step=progress_report.comfyui_progress.current_step,
                total_steps=progress_report.comfyui_progress.total_steps,
                iterations_per_second=rate,
                nonadvancing_step_repeats=self._nonadvancing_progress_repeats,
            )
            if not self._first_step_report_sent:
                self._first_step_report_sent = True
                # The report runs on the sampler thread between the first and second steps. Its device reads
                # do not synchronise the stream, and the private-RAM read is a kernel counter, but a fallback
                # walk of the process's pages grows with the checkpoints mapped into it. The cost lands in the
                # second step's rate sample, so it is timed here.
                report_started_at = time.perf_counter()
                self._send_inference_memory_report()
                logger.debug(
                    f"First-step memory report took {(time.perf_counter() - report_started_at) * 1000:.1f} ms "
                    "on the sampler thread",
                )
        else:
            self.send_heartbeat_message(
                heartbeat_type=HordeHeartbeatType.PIPELINE_STATE_CHANGE,
                nonadvancing_step_repeats=self._nonadvancing_progress_repeats,
            )

    def _emit_sample_stage_progress(self, progress_report: ProgressReport) -> None:
        """Translate a disaggregated sample stage's progress into step heartbeats, nothing more.

        A pinned sampler never performs the VAE decode itself (the VAE lane does), and it does not
        hold the inference or VAE-decode semaphores the monolithic ``progress_callback`` manages, so
        this emitter deliberately touches none of that handoff state. It only forwards the sampler's
        per-step progress: an ``INFERENCE_STEP`` heartbeat per advancing step (which flips the
        process ``INFERENCE_PRIMED`` -> ``INFERENCE_STARTING`` on the parent side so the dashboard's
        progress gate opens) and a terminal ``PIPELINE_STATE_CHANGE`` on the final step, which carries the
        step counts too so the parent's view lands on the true final position. The non-advancing-repeat
        counter is maintained so the parent's hang watchdog still sees a wedged sampler that loops on one
        step.
        """
        from hordelib.api import ComfyUIProgressUnit

        comfyui_progress = progress_report.comfyui_progress
        reported_step = comfyui_progress.current_step if comfyui_progress is not None else None
        if reported_step is not None and reported_step > 0:
            self._note_sampling_step()
        if reported_step is not None:
            if reported_step == self._last_progress_step_seen:
                self._nonadvancing_progress_repeats += 1
            else:
                self._nonadvancing_progress_repeats = 0
                self._last_progress_step_seen = reported_step

        is_advancing_step = (
            comfyui_progress is not None
            and comfyui_progress.current_step > 0
            and comfyui_progress.current_step != comfyui_progress.total_steps
        )
        if comfyui_progress is None or not is_advancing_step:
            saturated_current_step, saturated_total_steps = reportable_step_counts(comfyui_progress)
            self.send_heartbeat_message(
                heartbeat_type=HordeHeartbeatType.PIPELINE_STATE_CHANGE,
                current_step=saturated_current_step,
                total_steps=saturated_total_steps,
                nonadvancing_step_repeats=self._nonadvancing_progress_repeats,
            )
            return

        # Normalize the rate to iterations/second regardless of how it was reported (-1.0 means not
        # yet known and is passed through), mirroring the monolithic path's display.
        rate = comfyui_progress.rate
        if comfyui_progress.rate_unit == ComfyUIProgressUnit.SECONDS_PER_ITERATION:
            rate = 1.0 / rate if rate > 0 else -1.0

        self.send_heartbeat_message(
            heartbeat_type=HordeHeartbeatType.INFERENCE_STEP,
            percent_complete=comfyui_progress.percent,
            current_step=comfyui_progress.current_step,
            total_steps=comfyui_progress.total_steps,
            iterations_per_second=rate,
            nonadvancing_step_repeats=self._nonadvancing_progress_repeats,
        )

    def _send_job_metrics_message(self, job_id: str, *, is_alchemy: bool = False) -> None:
        """Snapshot hordelib's per-job metrics and forward them to the main process.

        Sent even in dry-run mode (with an empty snapshot) so the message flow is
        identical with and without real inference.
        """
        try:
            from hordelib.api import get_metrics_collector

            self.process_message_queue.put(
                HordeJobMetricsMessage(
                    process_id=self.process_id,
                    process_launch_identifier=self.process_launch_identifier,
                    info=f"Job metrics for {job_id}",
                    job_id=job_id,
                    is_alchemy=is_alchemy,
                    phase_metrics=get_metrics_collector().snapshot_and_reset_job(),
                    sampling_window=self._sampling_window_with_lease_wait(),
                ),
            )
        except Exception as e:
            # Metrics must never take down a job that otherwise succeeded.
            logger.warning(f"Failed to send job metrics: {type(e).__name__} {e}")

    def _send_download_metrics_if_any(self) -> None:
        """Forward any ad-hoc download events hordelib observed since the last drain."""
        try:
            from hordelib.api import get_metrics_collector

            events = get_metrics_collector().drain_download_events()
            if not events:
                return

            self.process_message_queue.put(
                HordeDownloadMetricsMessage(
                    process_id=self.process_id,
                    process_launch_identifier=self.process_launch_identifier,
                    info=f"{len(events)} download event(s)",
                    events=events,
                ),
            )
        except Exception as e:
            logger.warning(f"Failed to send download metrics: {type(e).__name__} {e}")

    def start_inference(
        self,
        job_info: ImageGenerateJobPopResponse,
        *,
        keep_model_resident: bool = False,
        premade_control_map_bytes: bytes | None = None,
        device_free_truth_mb: float | None = None,
    ) -> list[ResultingImageReturn] | None:
        """Start an inference job in the HordeLib instance.

        Args:
            job_info (ImageGenerateJobPopResponse): The job to start inference on.
            keep_model_resident (bool, optional): Keep the model resident in VRAM after this job
                instead of evicting it, so a following same-model job skips the RAM->VRAM reload. The
                scheduler sets this only when it has confirmed the next job reuses the model and the
                VRAM budget allows it. Defaults to False.
            premade_control_map_bytes (bytes | None, optional): A ControlNet control map the
                image-utilities lane annotated ahead of dispatch, injected into the job's controlnet
                parameters so hordelib runs the ``none`` preprocessor over it. None for a job with no
                pre-annotated control map. Defaults to None.
            device_free_truth_mb (float | None, optional): The parent's device-level free VRAM (MB) at
                dispatch, which clamps the free view this process's shortfall-based freeing is computed
                against; the process-local view overstates the card under WDDM, so an unclamped shortfall
                under-frees and the card's real free figure craters. Under the clearance lease the clamp is
                rebased at the grant on the figure the parent admitted the grant against, since the dispatch
                reading predates the previous sampler's exit. None leaves the executor on its own view.
                Defaults to None.

        Returns:
            list[Image] | None: The generated images, or None if inference failed.
        """
        # Reset the clearance grant for this job before the pipeline runs: one grant covers a whole job (a
        # multi-sample workflow passes through after the first), and the next job must wait for its own grant.
        self._clearance_boundary_job_id = str(job_info.id_) if job_info.id_ is not None else None
        if self._gpu_sampling_lease is not None:
            self._gpu_sampling_lease.begin_job()

        logger.info("Checking if too many inference jobs are already running...")
        self._inference_semaphore.acquire()
        logger.info("Acquired inference semaphore.")
        self._is_busy = True
        self._current_job_inference_steps_complete = False
        self._sampling_window = None
        self._first_step_report_sent = False
        self._inference_slot_released = False
        self._vae_lock_was_acquired = False
        self._current_job_kept_model_resident = keep_model_resident
        self._retained_weights_evicted = False
        self._last_job_inference_rate = None
        self._last_inference_error = None
        self._last_inference_cuda_context_fault = False
        self._last_inference_host_commit_refused = False
        self._last_progress_step_seen = None
        self._nonadvancing_progress_repeats = 0

        try:
            self.send_heartbeat_message(heartbeat_type=HordeHeartbeatType.PIPELINE_STATE_CHANGE)
            logger.info(f"Starting inference for job(s) {job_info.ids}")
            esi_count = len(job_info.extra_source_images) if job_info.extra_source_images is not None else 0
            logger.debug(
                f"has source_image: {job_info.source_image is not None}, "
                f"has source_mask: {job_info.source_mask is not None}, "
                f"extra_source_images: {esi_count}",
            )
            logger.debug(f"{job_info.payload.model_dump(exclude={'prompt'})}")

            with logger.catch(reraise=True):
                self._start_inference_time = time.time()
                if self._dry_run_skip_inference:
                    time.sleep(self._dry_run_inference_delay)
                    results = self._make_dummy_inference_result(job_info)
                else:
                    from horde_worker_regen.telemetry_spans import span_inference

                    with span_inference(
                        model=job_info.model or "unknown",
                        steps=job_info.payload.ddim_steps,
                        width=job_info.payload.width,
                        height=job_info.payload.height,
                    ):
                        results = self._run_typed_inference(
                            job_info,
                            keep_model_resident=keep_model_resident,
                            premade_control_map_bytes=premade_control_map_bytes,
                            device_free_truth_mb=device_free_truth_mb,
                        )
                        if any(result.retained_weights_evicted for result in results):
                            # The grant bought nothing: the engine found the device empty at the end of
                            # the run. Correct the residency this job reports before the result message
                            # carries it, so the parent's model map is never told the weights are in VRAM.
                            self._retained_weights_evicted = True
                            self._current_job_kept_model_resident = False
        except Exception as e:
            # Keep a reason for the faulted result: the main process logs it and classifies a
            # resource/OOM failure (which earns a degraded retry) from this text. The full message is
            # preserved so torch's "CUDA out of memory" wording reaches the failure classifier intact.
            self._last_inference_error = f"{type(e).__name__}: {e}"
            self._last_inference_cuda_context_fault = _is_cuda_context_fault(e)
            self._last_inference_host_commit_refused = _is_host_commit_error(e)
            logger.critical(f"Inference failed: {self._last_inference_error}")
            return None
        finally:
            self._is_busy = False
            self._current_job_inference_steps_complete = False
            self._last_progress_step_seen = None
            self._nonadvancing_progress_repeats = 0

            self._send_job_metrics_message(str(job_info.id_))
            self._send_download_metrics_if_any()

            # Idempotent: a no-op if sampling completed and the slot was already freed early;
            # the real release for jobs that errored before reaching the VAE boundary.
            self._release_inference_slot()
            # Only release the VAE lock if this job actually acquired it (a job that faulted
            # mid-sampling never did), so the semaphore is never over-released.
            if self._vae_lock_was_acquired:
                with contextlib.suppress(Exception):
                    self._vae_decode_semaphore.release()
            self._vae_lock_was_acquired = False
        return results

    def _run_typed_inference(
        self,
        job_info: ImageGenerateJobPopResponse,
        *,
        keep_model_resident: bool,
        premade_control_map_bytes: bytes | None = None,
        device_free_truth_mb: float | None = None,
    ) -> list[ResultingImageReturn]:
        """Run a job through hordelib's typed generation path.

        The AI-Horde job is translated to backend-agnostic generation parameters by the SDK
        (hordelib itself has no knowledge of the AI-Horde API models) and inference runs via
        `HordeLib.generate` with automatic pipeline selection. Any post-processing the job
        requested is not run here: the raw images are returned and the main process routes them
        to the dedicated post-processing lane.

        When ``premade_control_map_bytes`` is set, the image-utilities lane already annotated this job's
        ControlNet control map, so it is injected into the converted parameters before generation and the
        in-graph preprocessor runs ``none`` over it rather than re-deriving the annotation here.

        ``device_free_truth_mb`` is the parent's device-level free reading, passed on so the executor's
        shortfall arithmetic is clamped by it: this process sees only its own allocations, so its free view
        runs ahead of the card and an unclamped shortfall frees less than the load actually needs.
        """
        from horde_sdk.worker.dispatch.ai_horde.image.convert import (
            convert_image_job_pop_response_to_parameters,
        )

        from horde_worker_regen.reference_helper import ensure_offline_reference_manager

        conversion_result = convert_image_job_pop_response_to_parameters(
            api_response=job_info,
            model_reference_manager=ensure_offline_reference_manager(),
        )

        if premade_control_map_bytes is not None and not inject_premade_control_map(
            conversion_result.generation_parameters,
            premade_control_map_bytes,
        ):
            logger.warning(
                f"Job {job_info.id_} included a pre-annotated control map but does not have controlnet parameters. "
                "Falling back to in-graph preprocessing.",
            )

        from hordelib.api import AUTO_PIPELINE

        results = self._horde.generate(
            conversion_result.generation_parameters,
            pipeline=AUTO_PIPELINE,
            progress_callback=self.progress_callback,
            defer_vram_unload=keep_model_resident,
            device_free_truth_mb=device_free_truth_mb,
        )

        for single_result in results:
            single_result.faults = conversion_result.faults + single_result.faults
        return results

    def _run_sample_stage(self, message: HordeSampleControlMessage) -> None:
        """Run the disaggregated sample stage for each slice, returning a LATENT per job.

        A sampler process loads only the UNet (via HordeLib.sample_stage's subset-flagged loader) and
        consumes each slice's injected CONDITIONING (and optional source LATENT for img2img), producing
        a LATENT the image lane decodes. Each slice is faulted independently; a slice failure never
        drops its siblings in the batch.
        """
        import time

        from horde_sdk.worker.dispatch.ai_horde.image.convert import (
            convert_image_job_pop_response_to_parameters,
        )

        from horde_worker_regen.reference_helper import ensure_offline_reference_manager

        # Reset the clearance grant before the stage runs, exactly as the monolithic path does at job start.
        # The proxy's per-job flag latches on the first acquire and only this call clears it, so without it a
        # sampler blocks for its first disaggregated stage and every later stage passes straight through: the
        # parent's grant would stop bracketing the denoise loops it is meant to price. One grant covers the
        # whole control message, so a multi-slice batch never waits twice. The encode ran on another lane, so the
        # boundary report of a sample stage is not tied to a job.
        self._clearance_boundary_job_id = None
        if self._gpu_sampling_lease is not None:
            self._gpu_sampling_lease.begin_job()

        # Primed for the sample stage: the pinned sampler advances to INFERENCE_STARTING on its first step.
        self.send_process_state_change_message(HordeProcessState.INFERENCE_PRIMED, info="Priming")
        start_time = time.time()
        reference_manager = ensure_offline_reference_manager()
        results: list[SampleSliceResult] = []
        self._retained_weights_evicted = False

        for job_slice in message.slices:
            self._sampling_window = None
            # Reset the step-tracking state per slice so every slice in a batch emits its own step
            # progress from step one (the first step of a slice always differs from the prior slice's
            # final step, so the non-advancing watchdog counter also starts clean).
            self._last_progress_step_seen = None
            self._nonadvancing_progress_repeats = 0
            try:
                truncation: SamplerTruncationRecord | None = None
                if self._dry_run_skip_inference:
                    latent_bytes = self._make_dummy_latent_bytes()
                else:
                    conversion = convert_image_job_pop_response_to_parameters(
                        api_response=job_slice.sdk_api_job_info,
                        model_reference_manager=reference_manager,
                    )
                    sample_result = self._horde.sample_stage(
                        conversion.generation_parameters,
                        positive_conditioning_bytes=job_slice.positive_conditioning_bytes,
                        negative_conditioning_bytes=job_slice.negative_conditioning_bytes,
                        source_latent_bytes=job_slice.source_latent_bytes,
                        progress_callback=self._emit_sample_stage_progress,
                        defer_vram_unload=message.keep_model_resident_after,
                        device_free_truth_mb=message.device_free_mb,
                    )
                    latent_bytes = sample_result.latent_bytes
                    truncation = read_sampler_truncation(sample_result)
                    if sample_result.retained_weights_evicted:
                        # One slice losing the UNet is enough: the grant covers the whole control
                        # message, and what the parent holds after it is the same either way.
                        self._retained_weights_evicted = True
                results.append(
                    SampleSliceResult(
                        job_id=job_slice.job_id,
                        latent_bytes=latent_bytes,
                        state=GENERATION_STATE.ok,
                        # The disclosure is attached by the parent after decode, so the record it needs
                        # travels with the LATENT rather than being composed in this process.
                        sampler_truncation=sampler_truncation_report(truncation),
                    ),
                )
            except Exception as sample_error:  # noqa: BLE001 - one slice's fault must not drop the batch
                logger.error(f"Sample stage faulted for job {job_slice.job_id}: {sample_error}")
                results.append(
                    SampleSliceResult(job_id=job_slice.job_id, latent_bytes=None, state=GENERATION_STATE.faulted),
                )
            # Drained per slice (success or fault) so the slice that triggered a UNet load owns the
            # load events; same-model siblings in the batch then correctly report none.
            self.send_stage_job_metrics_message(
                str(job_slice.job_id),
                stage=PipelineStageTag.SAMPLE,
                sampling_window=self._sampling_window_with_lease_wait(),
            )

        self.process_message_queue.put(
            HordeSampleResultMessage(
                process_id=self.process_id,
                process_launch_identifier=self.process_launch_identifier,
                info="",
                time_elapsed=time.time() - start_time,
                results=results,
            ),
        )
        # After the result, for the same reason the monolithic path reports it there: the orchestrator
        # settles this sampler's grant off the result, and the correction has to land on top of it.
        self.report_retained_weights_evicted()
        self.send_process_state_change_message(HordeProcessState.WAITING_FOR_JOB, info="Waiting for job")

    def _make_dummy_latent_bytes(self) -> bytes:
        """A minimal serialized LATENT for dry-run mode (no backend), shaped like an SDXL 1MP latent."""
        import torch
        from hordelib.execution.stage_payloads import serialize_latent

        return serialize_latent({"samples": torch.zeros([1, 4, 128, 128])})

    @staticmethod
    def _make_dummy_inference_result(
        job_info: ImageGenerateJobPopResponse,
    ) -> list[ResultingImageReturn]:
        """Create minimal 1x1 PNG results for dry-run mode.

        The returned objects duck-type the parts of hordelib's ``ResultingImageReturn``
        that ``send_inference_result_message`` consumes (``rawpng`` and ``faults``).
        """
        import io

        from horde_worker_regen.process_management.simulation._dummy_images import make_dummy_png_bytes

        png_bytes = make_dummy_png_bytes()

        n_iter = job_info.payload.n_iter if job_info.payload.n_iter else 1
        results = []
        for _ in range(n_iter):
            results.append(_DryRunResultingImage(rawpng=io.BytesIO(png_bytes)))
        return results  # type: ignore[return-value]

    @staticmethod
    def clear_gc_and_torch_cache() -> None:
        """Clear the garbage collector and the active backend's device cache."""
        gc.collect()
        from hordelib.api import clear_accelerator_cache

        clear_accelerator_cache()

    @logger.catch(reraise=True)
    def unload_models_from_vram(self) -> None:
        """Unload all models from VRAM and report the residency the device was left with, not the one asked for.

        The free is a request the backend answers by dropping what it can: a model a live reference still pins
        is skipped and stays on the card. Reporting host-RAM residency on the strength of having issued the
        command would hand the parent room the card does not have, and every admission decision after it is
        made against that room. So the report follows what the backend says it still holds, and a refusal is
        named as one so the parent stops asking the same slot the same question every tick.
        """
        unload_refused = False
        if not self._dry_run_skip_inference:
            result = self._horde.backend.free_vram()
            unload_refused = not result.complete
            if unload_refused:
                logger.warning(
                    f"The VRAM unload left {result.remaining_loaded_models} model(s) loaded on this device "
                    f"after freeing ~{result.freed_mb:.0f}MB; reporting the weights as still resident.",
                )

            self.clear_gc_and_torch_cache()

        # Emit a fresh VRAM report now that the cache has been emptied: the allocator's reservation just fell,
        # so the parent's committed-VRAM ledger must see the release promptly rather than at the next periodic
        # report up to a report interval later, keeping committed tracking device truth after an unload.
        self.send_memory_report_message(include_vram=True)

        if self._active_model_name is not None:
            self.on_horde_model_state_change(
                # A refused unload is not an unload: reporting the state that names one would let the
                # parent's own unload reconciliation clear a residency the device still has.
                process_state=(
                    HordeProcessState.WAITING_FOR_JOB if unload_refused else HordeProcessState.UNLOADED_MODEL_FROM_VRAM
                ),
                horde_model_name=self._active_model_name,
                horde_model_state=(ModelLoadState.LOADED_IN_VRAM if unload_refused else ModelLoadState.LOADED_IN_RAM),
                vram_unload_refused=unload_refused,
            )

            self.send_process_state_change_message(
                process_state=HordeProcessState.WAITING_FOR_JOB,
                info=("Models remain in VRAM after an unload" if unload_refused else "Unloaded models from VRAM"),
                vram_unload_served=True,
            )
        else:
            self.send_process_state_change_message(
                process_state=HordeProcessState.WAITING_FOR_JOB,
                info="No models to unload from VRAM",
                vram_unload_served=True,
            )

    def report_retained_weights_evicted(self) -> None:
        """Tell the parent the device no longer holds weights its retention grant was recorded against.

        The parent predicts residency at dispatch and has no way to observe the backend freeing a
        granted checkpoint mid-run, so the correction has to come from here. Reported through the same
        state change and fresh memory report a parent-commanded VRAM unload sends, because the outcome is
        the same one: the weights are in host RAM and the slot's retained-resident record must be dropped
        rather than charged, waited on, or routed to for the rest of the session.

        Sent after the job's result, so the retention settle the result drives has already run and this
        clears what it recorded rather than being overwritten by it.
        """
        if not self._retained_weights_evicted:
            return
        self._retained_weights_evicted = False
        logger.warning(
            "The backend evicted this process's retained weights during the job; reporting them out of VRAM "
            "so the parent stops counting on them.",
        )
        self.send_memory_report_message(include_vram=True)
        if self._active_model_name is None:
            return
        self.on_horde_model_state_change(
            process_state=HordeProcessState.UNLOADED_MODEL_FROM_VRAM,
            horde_model_name=self._active_model_name,
            horde_model_state=ModelLoadState.LOADED_IN_RAM,
        )
        self.send_process_state_change_message(
            process_state=HordeProcessState.WAITING_FOR_JOB,
            info="Retained weights were evicted by the backend",
        )

    @logger.catch(reraise=True)
    def release_allocator_cache(self) -> None:
        """Release the torch allocator's cached free blocks without unloading models, then report memory.

        Empties the caching allocator's reserved-but-unused device blocks so the reservation returns to
        the card while the resident model stays loaded, then sends a fresh memory report so the parent's
        per-process ``process_reserved_mb`` reflects the release promptly. Deliberately emits no model
        state change: nothing was unloaded.

        On an idle lane whose model is in host RAM it first moves every cached component's device weights to
        host RAM, keeping the cache entries. hordelib caches a split graph's text encoder and VAE across jobs,
        retained or not, and a component weight still on the device beside an unloaded model is live
        allocation the cache release alone cannot return. ComfyUI's full unload detaches every component it
        tracks, so this normally finds nothing. It keeps the device consistent with the lane's reported host-RAM
        state whatever ComfyUI still lists. A lane serving a job or holding its weights on the device keeps them.
        """
        logger.debug("Releasing allocator cache (resident models stay loaded)")
        if not self._dry_run_skip_inference:
            if self._idles_with_model_in_host_ram():
                self._release_component_device_weights()
            self.clear_gc_and_torch_cache()
        self.send_memory_report_message(include_vram=True)

    def _idles_with_model_in_host_ram(self) -> bool:
        """Whether this lane waits for a job with its active model reported in host RAM."""
        return (
            not self._is_busy
            and self._active_model_name is not None
            and self._active_model_load_state is ModelLoadState.LOADED_IN_RAM
        )

    def _release_component_device_weights(self) -> None:
        """Move the cached components' device weights to host RAM, keeping the entries, and log how many moved."""
        if not self._reports_held_components:
            return
        from hordelib.execution.component_cache import release_component_device_weights

        released = release_component_device_weights()
        if released:
            logger.info(
                f"Moved the device weights of {released} cached component(s) held beside an unloaded model to "
                "host RAM",
            )

    @logger.catch(reraise=True)
    def unload_models_from_ram(self) -> None:
        """Unload all models from RAM."""
        if not self._dry_run_skip_inference:
            self._horde.backend.free_ram()

            self.clear_gc_and_torch_cache()

        self.send_memory_report_message(include_vram=True)
        if self._active_model_name is not None:
            self.on_horde_model_state_change(
                process_state=HordeProcessState.UNLOADED_MODEL_FROM_RAM,
                horde_model_name=self._active_model_name,
                horde_model_state=ModelLoadState.ON_DISK,
            )

            self.send_process_state_change_message(
                process_state=HordeProcessState.WAITING_FOR_JOB,
                info="Unloaded models from RAM",
                vram_unload_served=True,
            )
        else:
            self.send_process_state_change_message(
                process_state=HordeProcessState.UNLOADED_MODEL_FROM_RAM,
                info="No models to unload from RAM",
            )

            self.send_process_state_change_message(
                process_state=HordeProcessState.WAITING_FOR_JOB,
                info="Waiting for job",
                vram_unload_served=True,
            )
        logger.info("Unloaded all models from RAM")
        self._active_model_name = None

    def reload_model_database(self) -> None:
        """Reload the model managers' references from disk (no download).

        Triggered by the parent after it refreshes the on-disk reference, or after the download
        process reports new LoRa/TI availability. Reloading the adhoc (LoRa/TI) managers picks up
        records other processes wrote, which is how newly downloaded auxiliary models become visible
        here without a restart.
        """
        if self._dry_run_skip_inference or self._shared_model_manager is None:
            return
        try:
            self._shared_model_manager.manager.reload_database()
            logger.info("Reloaded model database from disk")
        except Exception as e:  # noqa: BLE001 - a reload failure must not crash the inference process
            logger.error(f"Failed to reload model database: {type(e).__name__}: {e}")

    @logger.catch(reraise=True)
    @override
    def cleanup_for_exit(self) -> None:
        """Cleanup the process pending a shutdown."""
        self.unload_models_from_ram()
        self.send_process_state_change_message(
            process_state=HordeProcessState.PROCESS_ENDED,
            info="Process ended",
        )

    def send_inference_result_message(
        self,
        process_state: HordeProcessState,
        job_info: ImageGenerateJobPopResponse,
        results: list[ResultingImageReturn] | None,
        time_elapsed: float,
        *,
        report_model_state: bool = True,
    ) -> None:
        """Send an inference result message to the main process.

        Args:
            process_state (HordeProcessState): The state of the process.
            job_info (ImageGenerateJobPopResponse): The job that was inferred.
            results (list[ResultingImageReturn] | None): The generated images, or None if inference failed.
            time_elapsed (float): The time elapsed during the last operation.
            report_model_state (bool): Whether to follow the result with the active model's residency and an idle
                report. False when the job never reached a loaded model, so no residency is restated for a model
                the parent was told is gone.
        """
        all_image_results = []

        if results is not None:
            for result in results:
                if result.rawpng is None:
                    logger.critical("Result or result image is None")
                    continue

                all_image_results.append(
                    HordeImageResult(
                        image_bytes=result.rawpng.getvalue(),
                        generation_faults=result.faults
                        + sampler_truncation_disclosure(read_sampler_truncation(result)),
                    ),
                )

        is_faulted = results is None or len(results) == 0
        # A faulted result's info doubles as the diagnostic + the resource-failure classification signal,
        # so prefer the captured exception summary over the (empty, for a fault) inference-rate string.
        if is_faulted and self._last_inference_error is not None:
            info = self._last_inference_error
        else:
            info = self._last_job_inference_rate if self._last_job_inference_rate is not None else ""

        message = HordeInferenceResultMessage(
            process_id=self.process_id,
            process_launch_identifier=self.process_launch_identifier,
            info=info,
            state=GENERATION_STATE.faulted if is_faulted else GENERATION_STATE.ok,
            time_elapsed=time_elapsed,
            job_image_results=all_image_results,
            sdk_api_job_info=job_info,
            cuda_context_fault=is_faulted and self._last_inference_cuda_context_fault,
            host_commit_refused=is_faulted and self._last_inference_host_commit_refused,
        )
        self.process_message_queue.put(message)

        if not report_model_state:
            return

        if self._active_model_name is None:
            logger.critical("No active model name, cannot update model state")
            return

        self.on_horde_model_state_change(
            process_state=process_state,
            horde_model_name=self._active_model_name,
            # Report where the weights actually are: hordelib evicts them from VRAM after the job
            # unless the dispatch deferred it, and the parent's retention gate enforces its
            # one-resident-per-card rule from this map entry.
            horde_model_state=(
                ModelLoadState.LOADED_IN_VRAM
                if self._current_job_kept_model_resident
                else ModelLoadState.LOADED_IN_RAM
            ),
        )

        self.send_process_state_change_message(
            HordeProcessState.WAITING_FOR_JOB,
            info="Waiting for job",
        )

    def _fault_job_for_unresolved_aux(self, job_info: ImageGenerateJobPopResponse) -> None:
        """Report a job faulted because its auxiliary files could not be resolved on disk, then go idle.

        Routes through the ordinary faulted-result path (so the parent's retry/backoff brain owns the
        outcome), tagging the result's ``info`` with :data:`AUX_RESOLVE_FAILED_INFO` so the parent can
        classify it as a retryable presence miss rather than a generation failure. The process is kept
        alive with its model resident and returned to ``WAITING_FOR_JOB``.
        """
        self._last_inference_error = AUX_RESOLVE_FAILED_INFO
        self.send_inference_result_message(
            process_state=HordeProcessState.INFERENCE_FAILED,
            job_info=job_info,
            results=None,
            time_elapsed=0.0,
        )
        self._last_inference_error = None
        self.send_process_state_change_message(
            HordeProcessState.WAITING_FOR_JOB,
            info="Waiting for job",
        )

    def _fault_job_for_failed_dispatch_preload(
        self,
        job_info: ImageGenerateJobPopResponse,
        error_message: str,
    ) -> None:
        """Report a job faulted because the preload its dispatch needed left another model active, then go idle.

        The pipeline would otherwise load the checkpoint itself, outside the mapping guard, and under a host
        refusal that load can end the process natively. The result carries ``host_commit_refused`` when the
        preload failed on a host refusal, so the parent requeues the job against host memory without spending an
        attempt. The preload already reported the model's failure, so no residency follows the result.

        Args:
            job_info (ImageGenerateJobPopResponse): The job whose model did not load.
            error_message (str): The diagnostic carried as the faulted result's ``info``.
        """
        self._last_inference_error = error_message
        self._last_inference_host_commit_refused = self._last_preload_host_commit_refused
        self.send_inference_result_message(
            process_state=HordeProcessState.INFERENCE_FAILED,
            job_info=job_info,
            results=None,
            time_elapsed=0.0,
            report_model_state=False,
        )
        self._last_inference_error = None
        self._last_inference_host_commit_refused = False
        self.send_process_state_change_message(
            HordeProcessState.WAITING_FOR_JOB,
            info="Waiting for job",
        )

    @override
    @logger.catch(reraise=True)
    def _receive_and_handle_control_message(self, message: HordeControlMessage) -> None:
        """Dispatch one control message to the appropriate handler (preload/inference/alchemy/lifecycle)."""
        logger.debug(f"Received ({type(message)}): {message.control_flag}")

        if isinstance(message, HordeEvictComponentsControlMessage):
            self.evict_held_components(message.identities)
            return

        if isinstance(message, HordeRestoreComponentsControlMessage):
            # Releasing the allocator cache is what makes the restore visible: the freed weights sit in
            # torch's reserved-but-unused pool until it is emptied, so the card's free memory (and the
            # parent's reserved figure) would otherwise be unchanged. That call also reports memory.
            if self.restore_held_components(message.identities):
                self.release_allocator_cache()
            return

        if isinstance(message, HordePreloadInferenceModelMessage):
            self.preload_model(
                horde_model_name=message.horde_model_name,
                will_load_loras=message.will_load_loras,
                seamless_tiling_enabled=message.seamless_tiling_enabled,
                job_info=message.sdk_api_job_info,
                diffusion_model_only=message.diffusion_model_only,
            )
        elif isinstance(message, HordeWarmInferenceModelMessage):
            self.warm_model(message.horde_model_name)
        elif isinstance(message, HordeSampleControlMessage):
            self._run_sample_stage(message)
        elif isinstance(message, HordeInferenceControlMessage):
            if message.control_flag == HordeControlFlag.START_INFERENCE:
                # The download process reported this job's LoRAs/TIs present, under its eviction pins, before
                # the job became dispatchable, so here the child only confirms them read-only (no network). An
                # unresolved file means an eviction between that report and this read, or a reference record the
                # ad-hoc cache lost. The job is faulted retryably and the child goes idle with the model
                # resident, and the parent's prefetch reconcile sweep queries the download process again.
                if not self._resolve_aux_models(message.sdk_api_job_info, message.skipped_aux_models):
                    self._fault_job_for_unresolved_aux(message.sdk_api_job_info)
                    return

                if self._active_model_name is None or message.horde_model_name != self._active_model_name:
                    if message.horde_model_name != self._active_model_name:
                        logger.warning(
                            f"Received START_INFERENCE control message for model {message.horde_model_name} "
                            f"but currently active model is {self._active_model_name}",
                        )

                    self.preload_model(
                        horde_model_name=message.horde_model_name,
                        will_load_loras=message.sdk_api_job_info.payload.loras is not None
                        and len(
                            message.sdk_api_job_info.payload.loras,
                        )
                        > 0,
                        seamless_tiling_enabled=message.sdk_api_job_info.payload.tiling,
                        job_info=message.sdk_api_job_info,
                    )

                if message.horde_model_name != self._active_model_name:
                    error_message = f"Received START_INFERENCE control message for model {message.horde_model_name} "
                    error_message += f"but currently active model is {self._active_model_name}"
                    logger.error(error_message)

                    self.send_process_state_change_message(
                        process_state=HordeProcessState.INFERENCE_FAILED,
                        info=error_message,
                    )
                    self._fault_job_for_failed_dispatch_preload(message.sdk_api_job_info, error_message)
                    return

                # Primed, not yet sampling: the model is IN_USE and the slot owns the job, but the denoise
                # loop is entered inside start_inference() below (after acquiring the inference slot and the
                # GPU sampling lease). The parent advances this slot to INFERENCE_STARTING on the first step.
                self.on_horde_model_state_change(
                    horde_model_name=message.horde_model_name,
                    process_state=HordeProcessState.INFERENCE_PRIMED,
                    horde_model_state=ModelLoadState.IN_USE,
                )

                time_start = time.time()

                results = self.start_inference(
                    message.sdk_api_job_info,
                    keep_model_resident=message.keep_model_resident_after,
                    premade_control_map_bytes=message.premade_control_map_bytes,
                    device_free_truth_mb=message.device_free_mb,
                )

                if results is None or len(results) == 0:
                    self.send_memory_report_message(include_vram=True)
                    self.send_inference_result_message(
                        process_state=HordeProcessState.INFERENCE_FAILED,
                        job_info=message.sdk_api_job_info,
                        results=None,
                        time_elapsed=time.time() - time_start,
                    )

                    # The backend may be in an indeterminate state after a failed run, so the weights are dropped.
                    # The model is not loaded back, because the parent's preload admission prices every checkpoint
                    # load and a reload here would map the checkpoint again unadmitted, including on a host that
                    # has just refused the mapping.
                    logger.debug("Unloading models from RAM")
                    self.unload_models_from_ram()
                    logger.debug("Unloaded models from RAM")
                    self.send_memory_report_message(include_vram=True)

                    self.send_process_state_change_message(
                        process_state=HordeProcessState.WAITING_FOR_JOB,
                        info="Waiting for job",
                    )
                    return

                process_state = HordeProcessState.INFERENCE_COMPLETE if results else HordeProcessState.INFERENCE_FAILED
                logger.debug(f"Finished inference with process state {process_state}")
                # The parent makes its next dispatch decision on receipt of the result, and hordelib's end-of-run
                # unload has just released the weights; reporting first lets that decision read this lane's
                # reservation after the unload instead of the sampling-time figure from the last stage report.
                self.send_memory_report_message(include_vram=True)
                self.send_inference_result_message(
                    process_state=process_state,
                    job_info=message.sdk_api_job_info,
                    results=results,
                    time_elapsed=time.time() - time_start,
                )
                self.report_retained_weights_evicted()
            else:
                logger.critical(f"Received unexpected message: {message}")
                return
        elif message.control_flag == HordeControlFlag.END_PROCESS:
            self.send_process_state_change_message(
                process_state=HordeProcessState.PROCESS_ENDING,
                info="Process stopping",
            )

            self._end_process = True
            return

        if isinstance(message, HordeControlModelMessage) and message.control_flag == HordeControlFlag.DOWNLOAD_MODEL:
            self.download_model(horde_model_name=message.horde_model_name)

        if isinstance(message, HordeControlMessage):
            if message.control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                self.unload_models_from_vram()
            elif message.control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM:
                self.unload_models_from_ram()
            elif message.control_flag == HordeControlFlag.RELEASE_ALLOCATOR_CACHE:
                self.release_allocator_cache()
            elif message.control_flag == HordeControlFlag.RELOAD_MODEL_DATABASE:
                self.reload_model_database()
