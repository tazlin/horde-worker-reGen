"""Coordinate background model downloads and startup gates."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection

from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from loguru import logger

from horde_worker_regen.bridge_data.data_model import reGenBridgeData
from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.messages import HordeDownloadAvailabilityMessage
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    DownloadPlanSummary,
    WorkerEventKind,
    WorkerEventSink,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_lifecycle import ProcessLifecycleManager
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.desired_state import DesiredState
from horde_worker_regen.process_management.models.model_availability import ModelAvailability, PostProcessorPresence
from horde_worker_regen.reporting.status_reporter import StatusReporter


class ModelDownloadCoordinator:
    """Coordinate model availability, download requests, and lazy process startup."""

    DOWNLOAD_STARTUP_GRACE_SECONDS = 90.0
    """Seconds to wait for the first availability report before starting worker processes anyway."""

    DOWNLOAD_PLAN_REFRESH_SECONDS = 2.0
    """Seconds to cache the disk-plan summary before recomputing it."""

    def __init__(
        self,
        *,
        state: WorkerState,
        process_map: ProcessMap,
        process_lifecycle: ProcessLifecycleManager,
        model_availability: ModelAvailability,
        desired_state: DesiredState,
        bridge_data_provider: Callable[[], reGenBridgeData],
        stable_diffusion_reference_provider: Callable[[], dict[str, ImageGenerationModelRecord] | None],
        enable_background_downloads: bool,
        configured_models_provider: Callable[[], list[str]] | None = None,
        pool_pending_models_provider: Callable[[], Collection[str]] = frozenset,
        clock: Callable[[], float] = time.time,
        monotonic_clock: Callable[[], float] = time.monotonic,
        on_event: WorkerEventSink | None = None,
    ) -> None:
        """Initialize the download coordinator.

        Args:
            state: Mutable worker state shared with other orchestration collaborators.
            process_map: Live process map used for process-count checks.
            process_lifecycle: Process lifecycle facade used to start processes and send download commands.
            model_availability: Authoritative model availability reported by the download process.
            desired_state: Operator/config desired-model state.
            bridge_data_provider: Return the current live bridge data.
            stable_diffusion_reference_provider: Return the loaded image-model reference, if available.
            enable_background_downloads: Whether the background download process is enabled.
            configured_models_provider: Current driven-card inventory. Defaults to the standalone global list.
            pool_pending_models_provider: Return the fixed-pool models a seat is waiting to download, unioned
                into every authoritative desired-model set sent to the download process so a config reconcile
                does not prune a pool-initiated download. Defaults to an empty set (pool disabled or absent).
            clock: Wall-clock provider for startup-grace decisions.
            monotonic_clock: Monotonic clock provider for download-plan cache expiry.
            on_event: Where a model newly on disk is recorded on the worker event ring; None records
                nothing. The download process reports the whole available set rather than per-model
                completions, and this coordinator is its one reader, so the difference is taken here.
        """
        self._state = state
        self._process_map = process_map
        self._process_lifecycle = process_lifecycle
        self._model_availability = model_availability
        self._desired_state = desired_state
        self._bridge_data_provider = bridge_data_provider
        self._stable_diffusion_reference_provider = stable_diffusion_reference_provider
        self._enable_background_downloads = enable_background_downloads
        self._configured_models = configured_models_provider or (lambda: self.bridge_data.image_models_to_load)
        self._pool_pending_models_provider = pool_pending_models_provider
        self._clock = clock
        self._monotonic_clock = monotonic_clock
        self._on_event = on_event
        self._models_present_at_last_report: frozenset[str] | None = None
        """The on-disk model set the previous availability report carried, or None before the first one.

        The first report is the baseline and produces no events: everything already on disk arrived before
        this session, and announcing a worker's whole model set as freshly downloaded would bury the one
        download that actually finished."""

        self.inference_processes_started = False
        self.safety_processes_started = False
        self.initial_download_requested = False
        self.download_wait_started = 0.0
        self.download_plan_summary: DownloadPlanSummary | None = None
        self.download_plan_refreshed_at = 0.0

    @property
    def bridge_data(self) -> reGenBridgeData:
        """Return the current live bridge data."""
        return self._bridge_data_provider()

    def on_download_availability(self, message: HordeDownloadAvailabilityMessage) -> None:
        """Record an on-disk availability snapshot from the download process."""
        self._note_newly_present_models(frozenset(message.available_model_names))
        self._model_availability.update(
            present=set(message.available_model_names),
            currently_downloading=message.currently_downloading,
            pending=tuple(message.pending_downloads),
            failed=tuple(message.failed_downloads),
            status=message.status,
            scan_complete=message.scan_complete,
            safety_present=message.safety_models_present,
            safety_attempted=message.safety_models_attempted,
            controlnet_present=message.controlnet_present,
            sdxl_controlnet_present=message.sdxl_controlnet_present,
            post_processing_present=message.post_processing_present,
            post_processor_presence=PostProcessorPresence(
                lane_bound=(
                    frozenset(message.post_processors_present) if message.post_processors_present is not None else None
                ),
                strip_background=message.strip_background_present,
                caption=message.caption_model_present,
            ),
            controlnet_failed=message.controlnet_failed,
        )

        if message.reference_changed:
            self._process_lifecycle.broadcast_reload_model_database()

        if message.scan_complete and not self.initial_download_requested:
            self.initial_download_requested = True
            plan = self.get_download_plan_summary()
            if plan is not None:
                StatusReporter.log_startup_download_plan(plan)
            self.reconcile_downloads(run_aux_if_incomplete=True)

        self.maybe_start_safety_processes()
        self.maybe_start_inference_processes()

    def _note_newly_present_models(self, present: frozenset[str]) -> None:
        """Record one event per model that has appeared on disk since the previous availability report.

        The download process reports its whole available set each time and never says "this one finished",
        so a completed download is the difference between two reports. A model that disappears is not an
        event of its own here: that is a file removed or a scan that could not read it, which the download
        subsystem's own status reports.
        """
        previous = self._models_present_at_last_report
        self._models_present_at_last_report = present
        if previous is None or self._on_event is None:
            return
        for model_name in sorted(present - previous):
            self._on_event(WorkerEventKind.DOWNLOAD_FINISHED, model=model_name)

    def reconcile_downloads(
        self,
        *,
        run_aux_if_incomplete: bool = False,
        force_aux: bool = False,
        previously_configured: set[str] | None = None,
    ) -> None:
        """Drive the download process toward the desired on-disk model set."""
        if not self._enable_background_downloads:
            return
        present = self._model_availability.present
        if present is None or not self._model_availability.scan_complete:
            # Until the download process reports its scan, the on-disk set is unknown, not empty: the early
            # reports have an empty set, and reconciling against it reads every configured model as missing
            # and plans a fetch of the whole list. The scan-complete report drives the first reconcile.
            return
        in_flight = set(self._model_availability.pending)
        if self._model_availability.currently_downloading is not None:
            in_flight.add(self._model_availability.currently_downloading)
        plan = self._desired_state.reconcile(
            configured=self._configured_models(),
            present=set(present) | self.bridge_data.custom_model_ready_names,
            in_flight=in_flight,
        )
        removed = (previously_configured or set()) - plan.desired
        download_aux = force_aux or (run_aux_if_incomplete and len(plan.to_fetch) > 0)
        if not plan.has_work and not removed and not download_aux:
            return
        if removed:
            logger.info(f"Config removed {len(removed)} image model(s); stopping their downloads: {sorted(removed)}")
        if plan.to_fetch:
            desired_present = len(plan.desired) - len(plan.to_fetch)
            logger.info(
                f"Worker has {desired_present} of {len(plan.desired)} desired models on disk; "
                f"background-downloading {len(plan.to_fetch)} missing: {list(plan.to_fetch)}",
            )
        desired_image_models = set(plan.desired)
        desired_image_models.update(self._pool_pending_models_provider())
        self._process_lifecycle.request_downloads(
            list(plan.to_fetch),
            download_aux=download_aux,
            desired_image_models=sorted(desired_image_models),
        )

    def request_pool_model_download(self, model_name: str) -> None:
        """Fetch one fixed-pool model now, keeping the pool's other pending downloads out of the pruning set.

        The authoritative desired set on this send is the configured image models unioned with every model a
        pool seat is currently waiting on (including this one), so the download process does not treat this
        targeted request as a signal to prune the pool's other in-flight fetches. A no-op when background
        downloads are disabled.
        """
        if not self._enable_background_downloads:
            return
        self._process_lifecycle.start_download_process()
        desired_image_models = set(self._configured_models())
        desired_image_models.update(self._pool_pending_models_provider())
        desired_image_models.add(model_name)
        self._process_lifecycle.request_downloads(
            [model_name],
            desired_image_models=sorted(desired_image_models),
        )

    def download_process_flags(self) -> tuple[object, ...]:
        """Return download-gating bridge-data fields for change detection."""
        bridge_data = self.bridge_data
        return (
            bridge_data.nsfw,
            bridge_data.allow_lora,
            bridge_data.allow_controlnet,
            bridge_data.allow_sdxl_controlnet,
            bridge_data.auxiliary_fetch_needs,
            bridge_data.purge_loras_on_download,
        )

    def forward_download_gating_if_changed(self, previous_flags: tuple[object, ...]) -> None:
        """Apply changed download-gating flags to the download process live."""
        if not self._enable_background_downloads:
            return
        if self.download_process_flags() == previous_flags:
            return
        bridge_data = self.bridge_data
        logger.info("Download-affecting config changed on reload; applying the new gating live.")
        self._process_lifecycle.set_download_gating(
            nsfw=bridge_data.nsfw,
            allow_lora=bridge_data.allow_lora,
            allow_controlnet=bridge_data.allow_controlnet,
            allow_sdxl_controlnet=bridge_data.allow_sdxl_controlnet,
            fetch_needs=bridge_data.auxiliary_fetch_needs,
            purge_loras=bridge_data.purge_loras_on_download,
        )

    def enter_downloads_only_hold(self) -> None:
        """Enter the download-only posture."""
        if not self._enable_background_downloads:
            logger.warning("Download-only hold requested but background downloads are disabled; ignoring.")
            return
        if self._state.downloads_only_hold:
            return
        self._state.downloads_only_hold = True
        self._process_lifecycle.start_download_process()
        logger.info("Entered download-only mode: pre-fetching models; inference and job popping are held.")

    def leave_downloads_only_hold(self) -> None:
        """Leave the download-only posture and bring the worker fully up."""
        if not self._state.downloads_only_hold:
            return
        self._state.downloads_only_hold = False
        logger.info("Leaving download-only mode (GO_LIVE): starting inference/safety and resuming job popping.")
        if self.inference_processes_started and self._process_map.num_inference_processes() == 0:
            self.inference_processes_started = False
        self.maybe_start_safety_processes()
        self.maybe_start_inference_processes()

    def download_models_on_demand(self, model_names: list[str], *, include_aux: bool) -> None:
        """Add operator-chosen models to the desired set and fetch them now."""
        if not self._enable_background_downloads:
            logger.warning("On-demand download requested but background downloads are disabled; ignoring.")
            return
        if not model_names and not include_aux:
            return
        self._process_lifecycle.start_download_process()
        if model_names:
            self._desired_state.add_picker_models(model_names)
            logger.info(f"Picker added {len(model_names)} model(s) to the desired set: {sorted(model_names)}")
        self.reconcile_downloads(force_aux=include_aux)

    def maybe_start_safety_processes(self) -> None:
        """Start safety processes once the required safety models are on disk."""
        if self.safety_processes_started or not self._enable_background_downloads:
            return
        if not self._process_lifecycle.process_type_wanted(HordeProcessType.SAFETY):
            return
        if self._state.downloads_only_hold or self._state.recovery_parked:
            return

        availability = self._model_availability
        if availability.safety_present:
            logger.info("Required safety models are present on disk; starting safety processes")
            self._process_lifecycle.start_safety_processes()
            self.safety_processes_started = True
            return

        if availability.safety_attempted:
            logger.warning(
                "Download process finished without providing the safety models; starting the safety "
                "process to fetch them directly (it will surface any download error)",
            )
            self._process_lifecycle.start_safety_processes()
            self.safety_processes_started = True
            return

        if not availability.is_known and (self._clock() - self.download_wait_started) > (
            self.DOWNLOAD_STARTUP_GRACE_SECONDS
        ):
            logger.warning(
                "No model availability report after "
                f"{self.DOWNLOAD_STARTUP_GRACE_SECONDS:.0f}s; starting safety processes anyway",
            )
            self._process_lifecycle.start_safety_processes()
            self.safety_processes_started = True

    def maybe_start_inference_processes(self) -> None:
        """Start the job-serving processes once what they need is on disk.

        With image generation served that is one configured image model; the lanes come up with the pool.
        Without it no inference process is wanted, so the lanes start as soon as the on-disk scan is done:
        waiting for an image model would never end.
        """
        if self.inference_processes_started or not self._enable_background_downloads:
            return
        if self._state.downloads_only_hold or self._state.recovery_parked:
            return

        lifecycle = self._process_lifecycle
        availability = self._model_availability

        if not lifecycle.process_type_wanted(HordeProcessType.INFERENCE):
            # No download process runs for a worker that wants none of these types, so no scan ever
            # completes there and nothing below may be waited on.
            if not lifecycle.process_type_wanted(HordeProcessType.DOWNLOAD):
                return
            if availability.scan_complete:
                logger.info("Image generation is not served; starting the auxiliary lanes without an inference pool")
                lifecycle.start_auxiliary_lanes()
                self.inference_processes_started = True
            return

        # An empty configured set never sees a model land, and the lanes alchemy runs on come up with the
        # pool, so an alchemist serving images with no model list starts once the scan is done.
        configured = self._configured_models()
        if not configured and self.bridge_data.alchemist and availability.scan_complete:
            logger.info("No image models configured; starting inference processes for the alchemy lanes")
            lifecycle.start_inference_processes()
            self.inference_processes_started = True
            return

        # Models left on disk by an earlier configuration do not count: the pool exists to serve the
        # configured set.
        configured_present = (set(availability.present or ()) | self.bridge_data.custom_model_ready_names) & set(
            configured
        )
        if availability.scan_complete and configured_present:
            logger.info("At least one configured model is present on disk; starting inference processes")
            lifecycle.start_inference_processes()
            self.inference_processes_started = True
            return

        if availability.is_known and not availability.scan_complete:
            self.download_wait_started = self._clock()
            return

        if not availability.is_known and (self._clock() - self.download_wait_started) > (
            self.DOWNLOAD_STARTUP_GRACE_SECONDS
        ):
            logger.warning(
                "No model availability report after "
                f"{self.DOWNLOAD_STARTUP_GRACE_SECONDS:.0f}s; starting inference processes anyway",
            )
            self._process_lifecycle.start_inference_processes()
            self.inference_processes_started = True

    def get_download_plan_summary(self) -> DownloadPlanSummary | None:
        """Compute the config's disk-implications summary on a short cache."""
        now = self._monotonic_clock()
        fresh = (now - self.download_plan_refreshed_at) < self.DOWNLOAD_PLAN_REFRESH_SECONDS
        if self.download_plan_summary is not None and fresh:
            return self.download_plan_summary

        reference = self._stable_diffusion_reference_provider()
        if reference is None:
            return self.download_plan_summary

        from horde_worker_regen import model_download_plan

        plan = model_download_plan.compute_download_plan(
            [name for name in self._configured_models() if name not in self.bridge_data.custom_model_ready_names],
            reference,
            extra_model_directories=self.bridge_data.extra_model_directories,
        )
        self.download_plan_summary = DownloadPlanSummary(
            present_bytes=plan.present_bytes,
            to_download_bytes=plan.to_download_bytes,
            total_bytes=plan.total_bytes,
            free_disk_bytes=plan.free_disk_bytes,
            fits=plan.fits,
            shortfall_bytes=plan.shortfall_bytes,
            num_present=plan.num_present,
            num_to_download=plan.num_to_download,
            sizes_complete=plan.sizes_complete,
        )
        self.download_plan_refreshed_at = now
        return self.download_plan_summary
