"""Parent-side coordination of the ad-hoc auxiliary (LoRA/TI) prefetch pipeline.

At job pop the parent asks the dedicated download process to place a job's LoRAs and textual inversions on
disk while the job stays pending, so the files are on disk at dispatch and the inference path skips its own
download. Only the download process checks whether a file is on disk. It holds the files, runs every
evictor, and reports an entry already present as an immediate success after applying the eviction pins the
same request carries. The parent does not track presence itself, so every reference of a popped job that is
not skipped or cooling is sent. This coordinator handles the three parts of that flow that live outside the download
process:

- the pop-time trigger, which sends the job's references (plus the eviction-pin set of every file any tracked
  job still references) in one prefetch request;
- the completion/failure wiring, which records each file the download process reports present for its
  requesting jobs, clears a job's dispatch gate once its full auxiliary set is present, requeues a job for a
  re-fetch on a retryable failure, and salvage-dispatches it without a reference the fetch terminally cannot
  satisfy; and
- a per-job deadline (derived from the configured download timeout, capped against the job's ttl and,
  while the worker winds down, against a short grace window) that bounds how long a job waits on its
  prefetch: at expiry the job is served without its outstanding references, whether they never started or
  their in-flight transfer stalled (the inference child performs its own ad-hoc fetch, and a degraded
  delivery always beats a dropped job), so aux prefetch never faults a job and never leaves one pending
  forever; and
- a periodic reconcile-and-pin-refresh step that re-requests any aux-bearing pending job left without an
  in-flight request (a retryable requeue, a lost result message, a restarted downloader) and sends a
  pins-only update whenever the set of still-referenced files changes, coalesced so an unchanged set is never
  re-sent.

It is torch-free and reads only job state and worker state, so it is unit-testable without a live worker.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from horde_sdk.ai_horde_api.fields import GenerationID
from loguru import logger

from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.ipc.messages import (
    AuxModelKind,
    AuxModelRef,
    AuxPrefetchEntry,
    AuxPrefetchFailureKind,
    AuxPrefetchOutcome,
    HordeAuxPrefetchResultMessage,
)
from horde_worker_regen.process_management.jobs.job_tracker import JobStage, JobTracker
from horde_worker_regen.process_management.models.aux_download_backoff import STRIKE_DECAY_SECONDS

_PIN_STAGES = (JobStage.PENDING_INFERENCE, JobStage.INFERENCE_IN_PROGRESS, JobStage.PENDING_ANNOTATION)
"""Stages whose jobs still need their auxiliary files, so those files are pinned against eviction."""

_MAX_DEADLINE_DEFERRALS = 2
"""How many extra download-timeout budgets a job's deadline may be extended by while its files are still in
flight, so a genuinely-progressing (or unmeasurable) download is not faulted at the first deadline yet a
stalled one cannot defer forever. Two extensions cap total patience at three budgets (the original plus two)."""

_AUX_REFETCH_COOLDOWN_SECONDS = 15.0
"""Quiet gap after a failed prefetch of one reference before that same reference may be re-requested.

Contract: a transient failure that requeues a job with retries remaining must not immediately re-request the
same reference into the still-failing download path. Without this gap a sub-second failure is re-requested at
once, fails again while the class incident is still active (so the second failure is classified terminal), and
the two failures burn both of a job's inference attempts inside a second. The effective cooldown is
``min(_AUX_REFETCH_COOLDOWN_SECONDS, remaining class-backoff window)``: capped at this constant so a legitimate
retry is not delayed longer than needed, and never longer than the class's own suppression window (once that
window lapses the reference is fetchable again, so cooling it further would be pointless). While a job's only
outstanding references are cooling it holds a live per-job deadline, so it stays bounded exactly as any unresolved
prefetch does and still counts as aux-held against deadlock detection."""

_DISK_REFUSAL_SKIP_SECONDS = 60.0
"""How long a reference refused for a full cache volume stays skipped before a later job requests it again.

The download process checks the volume afresh on every request, and each request costs a metadata lookup before
the refusal. A short skip spares that lookup for the jobs popped right behind the refused one, and a volume that
recovers serves the file again within the window."""

_AUX_SALVAGE_TTL_FRACTION = 0.35
"""Fraction of a job's horde ttl by which its auxiliary prefetch must land or be salvaged (dispatched without).

The download-timeout-derived deadline can outlast the whole job ttl (its SLA), so a file that never starts
downloading would only be salvaged after the horde has already given up on the job. Capping the deadline at
``time_popped + _AUX_SALVAGE_TTL_FRACTION * ttl`` keeps salvage inside a winnable window: the job dispatches
without the missing file while its result can still be submitted in time. Sized well below the post-inference
tail budget so the freed remainder of the ttl still covers the job's own inference and submission."""


_AUX_SHUTDOWN_GRACE_SECONDS = 10.0
"""How long an auxiliary hold may outlive the shutdown request before the job is dispatched without its files.

The ordinary hold budget is sized for a worker that has other work to run: an inference lane idle on one job's
LoRA is still earning on the rest of the queue, so waiting out a large fraction of the job's ttl costs nothing.
Once the worker is winding down the popper has stopped, so the held job is the only work left and every second
of the hold is a fully idle card and a shutdown the operator is waiting on. This window keeps the trade the
right way round: a transfer within seconds of landing still lands (the job renders with its files), while a
cold or slow one no longer holds the exit open for the rest of the ordinary budget."""

_AUX_HOLD_ANNOUNCE_SECONDS = 5.0
"""How long a job may wait on its auxiliary files before the hold is named once in the log.

An aux-held job holds no lane and leaves every process reporting WAITING_FOR_JOB, so a reader of the status
dump sees an idle worker with a pending queue and no stated cause. Below this threshold the wait is ordinary
scheduling noise not worth a line; above it the hold is the reason the worker looks idle and is stated. The
line is emitted once per job, not per scan, so a long hold does not repeat."""


def _no_in_flight() -> dict[str, tuple[int, int]]:
    """Default in-flight provider: report nothing downloading (a coordinator wired without downloader status)."""
    return {}


class AuxPrefetchCoordinator:
    """Drives the pop-time prefetch request and the parent-side completion/failure/deadline wiring."""

    def __init__(
        self,
        *,
        job_tracker: JobTracker,
        state: WorkerState,
        prefetch_sender: Callable[[list[AuxPrefetchEntry], list[AuxModelRef]], None],
        download_timeout_provider: Callable[[], float],
        pin_sender: Callable[[list[AuxModelRef]], None] | None = None,
        in_flight_provider: Callable[[], dict[str, tuple[int, int]]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Initialize the coordinator.

        Args:
            job_tracker: The job tracker whose pending jobs drive prefetch and whose caches record readiness.
            state: Worker state, for the per-class auxiliary-download backoffs a failed prefetch feeds.
            prefetch_sender: Sends a prefetch control message ``(entries, pins)`` to the download process.
            download_timeout_provider: Returns the configured download timeout (seconds) for the per-job deadline.
            pin_sender: Sends a pins-only update (empty entries) to the download process, for the edge-triggered
                refresh that keeps the eviction-pin set current as jobs complete between pops. A no-op default
                keeps a coordinator wired without it inert on the pin-refresh path.
            in_flight_provider: Returns the ad-hoc-prefetch downloads the downloader shows in flight right now,
                as ``name -> (downloaded_bytes, total_bytes)``. Read at deadline expiry so a job whose file is
                still being placed on disk defers its fault rather than losing an alive-but-slow download. A
                default reporting nothing keeps a coordinator wired without downloader status faulting on time.
            clock: Wall-clock provider (injectable for tests).
        """
        self._job_tracker = job_tracker
        self._state = state
        self._prefetch_sender = prefetch_sender
        self._download_timeout_provider = download_timeout_provider
        self._pin_sender = pin_sender if pin_sender is not None else (lambda _pins: None)
        self._in_flight_provider = in_flight_provider if in_flight_provider is not None else _no_in_flight
        self._clock = clock
        # Per-job prefetch deadlines: a job whose auxiliary files have not all landed by its deadline is
        # salvage-dispatched without them rather than left pending forever. Cleared when the job is prepared
        # or gone.
        self._deadlines: dict[GenerationID, float] = {}
        # How many extra budgets each job's deadline has already been extended by while its files stayed in
        # flight, capped at ``_MAX_DEADLINE_DEFERRALS`` so a stalled download cannot defer a fault forever.
        self._deferrals: dict[GenerationID, int] = {}
        # Jobs that have already logged their first deferral, so subsequent deferrals of the same job stay
        # silent (the reason is edge-triggered, not repeated every scan).
        self._deferral_logged: set[GenerationID] = set()
        # Per-reference re-fetch cooldown expiries: a reference whose prefetch just failed is not re-requested
        # until its wall-clock entry here has passed, so a requeued job cannot re-enter the failing download
        # path within a second and burn both attempts. Expired entries are pruned as they are read.
        self._reference_cooldowns: dict[tuple[AuxModelKind, str, bool], float] = {}
        # Jobs whose live deadline is a bounding-only hold (every outstanding reference is cooling, no reference is in
        # flight for them). Reconcile must revisit these once their cooldowns lapse, unlike a job holding a
        # genuine in-flight deadline, which it leaves alone.
        self._cooling_deadline_jobs: set[GenerationID] = set()
        # Jobs whose in-flight request left out a reference that was cooling. The reconcile pass leaves a job with
        # an in-flight deadline alone, so without this marker the cooled reference would not be requested again
        # and the job would wait out its deadline with no download running for that reference.
        self._partly_cooling_jobs: set[GenerationID] = set()
        # Last observed downloaded-byte count per in-flight file name, so a repeat expiry can tell a download
        # that is advancing (or cannot report bytes at all) from one whose reported bytes have not moved.
        self._last_inflight_bytes: dict[str, int] = {}
        # Jobs whose auxiliary hold has already been named in the log, so a long hold states its cause once
        # rather than on every scan. Cleared with the rest of a job's per-attempt bookkeeping when its
        # deadline is dropped or superseded, so a genuinely new hold explains itself again.
        self._hold_announced: set[GenerationID] = set()
        # Canonical identity of the pin set last sent to the download process, so an unchanged set is never
        # re-sent (the eviction-pin update is edge-triggered). Starts empty, which matches a fresh download
        # process's own empty pins, so a worker with no aux-bearing jobs never emits a spurious pin message.
        self._last_sent_pins_key: frozenset[tuple[AuxModelKind, str, bool]] = frozenset()

    def on_job_popped(self, job: ImageGenerateJobPopResponse) -> None:
        """Trigger prefetch for a freshly popped job carrying LoRAs and/or textual inversions.

        A job with none is ignored. Otherwise every reference not under a skip verdict or a re-fetch cooldown is
        sent with the current eviction-pin set, and a per-job deadline is armed. A reference already on disk is
        handled by the download process without a fetch. Never blocks on anything network-bound.
        """
        self._request_prefetch_for_job(job)

    def _request_prefetch_for_job(self, job: ImageGenerateJobPopResponse) -> None:
        """Build and issue one job's prefetch request (or clear its gate when nothing needs fetching).

        Shared by the pop-time trigger and the periodic reconcile sweep so both build the request the same
        way: the job's outstanding references (see :meth:`_outstanding_entries`) plus the current eviction pins,
        arming a fresh per-job deadline. A reference within its post-failure re-fetch cooldown is held back rather
        than re-requested. A job whose whole outstanding set is currently cooling does not issue a request but keeps a
        live bounding deadline so it stays bounded. A job with no outstanding reference (every reference reported
        present for it by an earlier report, or skipped) is marked prepared with no request. A job with no
        auxiliary files or no id is ignored.
        """
        job_id = job.id_
        if job_id is None:
            return
        loras = job.payload.loras or []
        tis = job.payload.tis or []
        if not loras and not tis:
            return

        now = self._clock()
        entries: list[AuxPrefetchEntry] = []
        cooling = False  # at least one still-needed reference is within its post-failure re-fetch cooldown
        for kind, name, is_version in self._outstanding_entries(job):
            if self._reference_is_cooling((kind, name, is_version), now):
                cooling = True
                continue
            entries.append(
                AuxPrefetchEntry(kind=kind, name=name, is_version=is_version, requesting_job_id=job_id),
            )

        if entries:
            base_deadline = self._deadline_anchor(job_id, now=now) + max(0.0, self._download_timeout_provider())
            deadline = self._bounded_deadline(job, base_deadline, now=now)
            if deadline <= now and self._job_tracker.was_aux_resolve_requeued(job_id):
                self._salvage_after_aux_resolve(job, now=now)
                return
            if job_id in self._partly_cooling_jobs and job_id in self._deadlines:
                # The request that follows a lapsed cooldown belongs to the hold already running for the job's
                # other references. It keeps that hold's deadline, its spent deferrals and its announcements,
                # so the retry cannot buy the job a longer wait than one hold allows.
                deadline = min(deadline, self._deadlines[job_id])
                self._partly_cooling_jobs.discard(job_id)
            else:
                # A fresh request is a fresh attempt: forget any deferral/cooling bookkeeping a prior attempt left.
                self._forget_deferral_state(job_id)
            self._deadlines[job_id] = deadline
            if cooling:
                self._partly_cooling_jobs.add(job_id)
            pins = self._current_pins()
            self._prefetch_sender(entries, pins)
            self._remember_sent_pins(pins)
            logger.debug(
                f"Requested aux prefetch for job {str(job_id)[:8]}: "
                f"{len(entries)} entr{'y' if len(entries) == 1 else 'ies'} for the download process to resolve.",
            )
            return

        if cooling:
            # Every still-needed reference is within its post-failure cooldown: do not re-enter the failing
            # download path yet, but hold a live deadline so the job stays bounded (and counts as aux-held) and
            # scan_deadlines still faults it if the cooldown-plus-refetch cycle never resolves it. The deadline
            # is armed once and not pushed forward on later reconcile passes, so the bound is real.
            base_deadline = now + max(0.0, self._download_timeout_provider())
            self._deadlines.setdefault(job_id, self._bounded_deadline(job, base_deadline, now=now))
            self._cooling_deadline_jobs.add(job_id)
            return

        # The download process already reported every remaining reference present for this job (or it is
        # skipped), so its dispatch gate clears without another request.
        self._cooling_deadline_jobs.discard(job_id)
        self._salvage_via_skip(job_id)

    def _deadline_anchor(self, job_id: GenerationID, *, now: float) -> float:
        """Return when a job's prefetch budget starts: its pop after an aux-resolve requeue, else ``now``.

        An inference child returns a job whose files it cannot resolve without charging an inference attempt. The
        download process may keep reporting such a file present (an ad-hoc reference whose record the child's copy
        lacks), so re-requesting with a fresh budget each time would cycle the job forever. Measuring the budget
        from the pop bounds every later hold of that job by the one it had at the pop.
        """
        if not self._job_tracker.was_aux_resolve_requeued(job_id):
            return now
        tracked = self._job_tracker.get_tracked_job(job_id)
        if tracked is None or tracked.time_popped is None:
            return now
        return tracked.time_popped

    def _salvage_after_aux_resolve(self, job: ImageGenerateJobPopResponse, *, now: float) -> None:
        """Serve a job returned for unresolved files whose prefetch budget has run out, without those files.

        Only a job with an aux-resolve requeue reaches here. Each outstanding reference is recorded skipped
        incident-scoped, exactly as a deadline expiry records it, and no request is sent. The child skips those
        references, so the job cannot return again for them.
        """
        job_id = job.id_
        if job_id is None:
            return
        outstanding = self._outstanding_entries(job)
        for kind, name, is_version in outstanding:
            self._job_tracker.mark_aux_skipped(
                name,
                is_version=is_version,
                is_ti=kind is AuxModelKind.TI,
                expires_at=now + STRIKE_DECAY_SECONDS,
            )
        self._cooling_deadline_jobs.discard(job_id)
        if self._salvage_via_skip(job_id):
            logger.info(
                f"Aux prefetch budget for job {str(job_id)[:8]} ran out after its inference process could not "
                f"resolve its files; dispatching without {len(outstanding)} reference(s).",
            )

    def _bounded_deadline(
        self,
        job: ImageGenerateJobPopResponse,
        base_deadline: float,
        *,
        now: float,
    ) -> float:
        """Return the prefetch deadline capped so salvage stays inside a winnable, non-blocking window.

        Two caps apply, whichever binds first:

        - The download-timeout-derived ``base_deadline`` can outlast the job's whole horde ttl (its SLA), so an
          auxiliary file that never starts downloading would only be salvaged after the horde has already given
          up and the result is worthless. Anchoring at ``time_popped + _AUX_SALVAGE_TTL_FRACTION * ttl``
          guarantees a job whose aux cannot land in time dispatches without the missing file while its result
          can still be submitted. A job the horde gave no ttl (or one not yet tracked) has no ttl cap.
        - Once the worker is winding down, ``_AUX_SHUTDOWN_GRACE_SECONDS`` past the shutdown request, because
          the ordinary budget assumes other work is running behind the hold and there no longer is any.
        """
        capped = base_deadline
        ttl = job.ttl
        if ttl is not None and ttl > 0:
            tracked = self._job_tracker.get_tracked_job(job.id_) if job.id_ is not None else None
            time_popped = tracked.time_popped if tracked is not None and tracked.time_popped is not None else now
            capped = min(capped, time_popped + _AUX_SALVAGE_TTL_FRACTION * float(ttl))
        shutdown_cap = self._shutdown_deadline_cap()
        if shutdown_cap is not None:
            capped = min(capped, shutdown_cap)
        return capped

    def _shutdown_deadline_cap(self) -> float | None:
        """The latest a hold may run to while the worker winds down, or None when it is not shutting down."""
        if not self._state.shutting_down:
            return None
        return self._state.shutting_down_time + _AUX_SHUTDOWN_GRACE_SECONDS

    def _apply_shutdown_grace_cap(self) -> None:
        """Clamp deadlines armed before the shutdown request down to the wind-down grace window.

        :meth:`_bounded_deadline` applies the cap to deadlines armed or extended after shutdown begins; a job
        whose hold was already running when the request arrived would otherwise keep its full pre-shutdown
        budget and idle the card for the remainder of it.
        """
        cap = self._shutdown_deadline_cap()
        if cap is None:
            return
        for job_id, deadline in list(self._deadlines.items()):
            if deadline > cap:
                self._deadlines[job_id] = cap

    def on_prefetch_result(self, message: HordeAuxPrefetchResultMessage) -> None:
        """Consume per-entry prefetch outcomes: record present files, prepare ready jobs, requeue or salvage failures.

        A success is recorded for the jobs it lists only. It is the download process's response to their request,
        sent after it applied the pins that keep the file on disk while those jobs are tracked.
        """
        now = self._clock()
        for outcome in message.outcomes:
            if outcome.ok:
                for job_id in outcome.requesting_job_ids:
                    self._job_tracker.record_aux_present(
                        job_id,
                        outcome.name,
                        is_version=outcome.is_version,
                        is_ti=outcome.kind is AuxModelKind.TI,
                    )
                    if self._job_tracker.mark_job_aux_prepared_if_ready(job_id):
                        self._deadlines.pop(job_id, None)
                        self._forget_deferral_state(job_id)
                        logger.debug(f"Aux prefetch complete for job {str(job_id)[:8]}; it may now dispatch.")
                continue
            if outcome.rejection_reason is not None:
                self._skip_rejected_aux(outcome)
                continue
            if outcome.failure_kind is AuxPrefetchFailureKind.DISK_FULL:
                self._skip_disk_refused_aux(outcome, now=now)
                continue
            self._fault_failed_outcome(outcome, now=now)

    def scan_deadlines(self, now: float | None = None) -> None:
        """Resolve any job whose prefetch has not landed by its deadline (run from the periodic loop).

        A deadline bounds how long a job waits on the prefetch lane, not the job's fate: the inference child
        performs its own ad-hoc fetch independent of that lane, so a job dispatched without a prefetched file
        still gets an independent resolution attempt at inference. Two outcomes follow at expiry:

        - A job whose outstanding references have no in-flight download (a starved lane, a cooling reference, a
          dead download process) is served without them. The prefetch lane's own unavailability must never
          convert into a fault the inference path would not have produced, so the job is dispatched with the
          missing references recorded skipped, exactly as the rejection and terminal-plain-failure paths serve a
          job the fetch could not satisfy.
        - A job whose reference is present in the downloader's in-flight set defers while that transfer advances
          (bounded at ``_MAX_DEADLINE_DEFERRALS`` extra download-timeout budgets and by the caps
          :meth:`_bounded_deadline` applies). Once the transfer's reported bytes stop advancing or the budget
          is spent, the job is served
          without the stuck reference (recorded skipped incident-scoped) while the class backoff arms; the
          transfer itself continues for future jobs. Aux prefetch therefore never faults a job at a deadline.
        """
        reference = self._clock() if now is None else now
        in_flight = self._in_flight_provider()
        self._prune_inflight_memory()
        self._apply_shutdown_grace_cap()
        expired = [job_id for job_id, deadline in self._deadlines.items() if reference >= deadline]
        for job_id in expired:
            tracked = self._job_tracker.get_tracked_job(job_id)
            if tracked is None or tracked.stage != JobStage.PENDING_INFERENCE or tracked.aux_models_prepared:
                self._deadlines.pop(job_id, None)
                self._forget_deferral_state(job_id)
                continue
            if self._defer_deadline_if_in_flight(tracked.sdk_api_job_info, in_flight=in_flight, now=reference):
                continue
            # A reference this job waited on may have been memoized skipped by a reported terminal failure since
            # its deadline was armed. Honor that here so the backstop dispatches the job without the file rather
            # than faulting it for a reference the incident already resolved.
            if self._salvage_via_skip(job_id):
                continue
            # A job whose outstanding references never entered an in-flight download is served without them: the
            # prefetch lane's unavailability is not evidence the references are bad, and the inference path would
            # have run without them, so a fault here would drop otherwise-servable work.
            if self._salvage_never_started(tracked.sdk_api_job_info, in_flight=in_flight, now=reference):
                continue
            # Only a stalled in-flight transfer reaches here. The stall is real evidence of a sick download
            # path, so the class backoff still arms (protecting the CDN from hammering), but the JOB is served
            # without the stuck reference rather than faulted: with bounded deadlines the expiry lands
            # while most of the job's completion budget remains, and a degraded delivery always beats a
            # dropped job. The transfer itself continues in the downloader for future jobs.
            #
            # A wind-down expiry is exempt: the grace window ends the hold on the operator's schedule, not on
            # evidence the download is sick, so a healthy transfer that simply had not finished must not leave
            # a backoff strike (and its warning) behind it.
            if not self._state.shutting_down:
                payload = tracked.sdk_api_job_info.payload
                if payload.loras:
                    self._arm_lora_backoff(now=reference)
                if payload.tis:
                    self._arm_ti_backoff(now=reference)
            self._salvage_stalled_in_flight(tracked.sdk_api_job_info, now=reference)

    def _defer_deadline_if_in_flight(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        in_flight: dict[str, tuple[int, int]],
        now: float,
    ) -> bool:
        """Extend a job's deadline when its outstanding files are still downloading; return whether it did.

        Defers only while at least one of the job's outstanding files is present in the downloader's in-flight
        set and (a) reports no byte progress it could stall on, or (b) reports bytes that advanced since the last
        expiry. A file whose reported bytes have not moved since the previous expiry is treated as stalled and no
        longer defers. The deferral is capped per job so a download that neither completes nor reports movement
        cannot postpone the fault indefinitely.

        A deferral the caps swallow is declined rather than performed. Once the TTL or wind-down cap binds, the
        extended deadline clamps to a time already past, so consuming a deferral would spend budget on no extra
        waiting and announce a hold the very next scan ends anyway. Declining leaves the salvage paths to run in
        the same scan, which is what the capped deadline is asking for.
        """
        job_id = job.id_
        if job_id is None:
            return False
        matched = [name for name in self._outstanding_entry_names(job) if name in in_flight]
        if not matched:
            return False
        if self._deferrals.get(job_id, 0) >= _MAX_DEADLINE_DEFERRALS:
            return False
        if not any(self._file_still_progressing(name, in_flight) for name in matched):
            return False
        base_deadline = now + max(0.0, self._download_timeout_provider())
        deferred_deadline = self._bounded_deadline(job, base_deadline, now=now)
        if deferred_deadline <= now:
            return False
        self._deferrals[job_id] = self._deferrals.get(job_id, 0) + 1
        self._deadlines[job_id] = deferred_deadline
        for name in matched:
            self._last_inflight_bytes[name] = in_flight[name][0]
        if job_id not in self._deferral_logged:
            self._deferral_logged.add(job_id)
            logger.info(
                f"Deferring aux prefetch deadline for job {str(job_id)[:8]}: "
                f"{len(matched)} file(s) still downloading.",
            )
        return True

    def _prune_inflight_memory(self) -> None:
        """Drop remembered byte counts for files no job with a live deadline still awaits.

        The stall check compares a file's reported byte count across the consecutive expiries of the job(s)
        waiting on it, so that remembered count must survive any intervening tick on which the in-flight
        provider reports nothing (a provider flicker, or a downloader that briefly stops reporting). Memory is
        therefore retained by which files a still-deadlined job references, never by what happens to be
        downloading on any single tick: an empty or absent in-flight observation between two expiries can no
        longer wipe a file's remembered bytes and reset it to "progressing by default". It cannot grow without
        bound because a prepared, faulted, or departed job drops out of the deadline set, taking its files with
        it once no other deadlined job references them.
        """
        awaited: set[str] = set()
        for job_id in self._deadlines:
            tracked = self._job_tracker.get_tracked_job(job_id)
            if tracked is not None:
                awaited |= self._outstanding_entry_names(tracked.sdk_api_job_info)
        self._last_inflight_bytes = {
            name: observed for name, observed in self._last_inflight_bytes.items() if name in awaited
        }

    def on_downloader_reset(self) -> None:
        """Forget every in-flight prefetch deadline so pending jobs are re-requested against a fresh downloader.

        Invoked when the background download process is replaced (its unexpected death, then restart): the
        deadlines and deferral bookkeeping were tracked against a process that no longer exists, and the
        stashed in-flight byte counts describe transfers that can never resume. Clearing them lets the periodic
        reconcile re-request each still-pending aux-bearing job exactly as a fresh pop would, arming one fresh
        download-timeout budget against the new downloader. A job therefore survives the downloader's death and
        is re-fetched within a single budget rather than waiting out the deferral cap against a corpse.
        """
        self._deadlines.clear()
        self._deferrals.clear()
        self._deferral_logged.clear()
        self._hold_announced.clear()
        self._last_inflight_bytes.clear()
        # The cooldowns protect against re-entering the *same* failing download path; a replacement downloader
        # is a fresh path, so a pending reference deserves an immediate attempt against it rather than waiting
        # out a cooldown against the corpse.
        self._reference_cooldowns.clear()
        self._cooling_deadline_jobs.clear()
        self._partly_cooling_jobs.clear()

    def _file_still_progressing(self, name: str, in_flight: dict[str, tuple[int, int]]) -> bool:
        """Whether an in-flight file counts as progressing (so its job's deadline may defer again).

        A file reporting zero bytes cannot express progress, so it is given the benefit of the doubt (the
        per-job cap still bounds how long that lasts). A file reporting bytes counts as progressing only while
        those bytes exceed the count observed at the previous expiry; the first byte-carrying observation has no
        prior to compare against and so is progressing by default.
        """
        downloaded, _total = in_flight[name]
        if downloaded <= 0:
            return True
        previous = self._last_inflight_bytes.get(name)
        if previous is None:
            return True
        return downloaded > previous

    def _outstanding_entry_names(self, job: ImageGenerateJobPopResponse) -> set[str]:
        """The names of the job's outstanding auxiliary references (see :meth:`_outstanding_entries`)."""
        return {name for _kind, name, _is_version in self._outstanding_entries(job)}

    def _forget_deferral_state(self, job_id: GenerationID) -> None:
        """Clear a job's deferral count, one-shot log flag, and cooling-hold marker.

        Called wherever a job's deadline is dropped or superseded (prepare, fault, a fresh in-flight request,
        or departure): the deferral bookkeeping, the bounding-hold marker, and the announce marker all belong
        to the attempt that just ended, so a later attempt starts clean and explains itself afresh.
        """
        self._deferrals.pop(job_id, None)
        self._deferral_logged.discard(job_id)
        self._cooling_deadline_jobs.discard(job_id)
        self._partly_cooling_jobs.discard(job_id)
        self._hold_announced.discard(job_id)

    @staticmethod
    def _outcome_key(outcome: AuxPrefetchOutcome) -> tuple[AuxModelKind, str, bool]:
        """The cooldown/pin identity of one outcome's reference (TIs do not have versions)."""
        is_version = outcome.kind is AuxModelKind.LORA and bool(outcome.is_version)
        return (outcome.kind, outcome.name, is_version)

    def _reference_is_cooling(self, key: tuple[AuxModelKind, str, bool], now: float) -> bool:
        """Whether a reference is still within its post-failure re-fetch cooldown (pruning it once lapsed)."""
        expiry = self._reference_cooldowns.get(key)
        if expiry is None:
            return False
        if now < expiry:
            return True
        del self._reference_cooldowns[key]
        return False

    def _arm_reference_cooldown(self, outcome: AuxPrefetchOutcome, *, now: float) -> None:
        """Hold a just-failed reference against re-request for ``min(cap, remaining class-backoff window)``.

        Capping at the class window means the cooldown never outlives the suppression a strike just armed:
        once that window lapses the reference is fetchable again, so cooling it further would only delay a
        legitimate retry. A failure always arms the class backoff first, so in practice the remaining window
        dominates the cap and the effective cooldown is :data:`_AUX_REFETCH_COOLDOWN_SECONDS`.
        """
        backoff = (
            self._state.lora_download_backoff if outcome.kind is AuxModelKind.LORA else self._state.ti_download_backoff
        )
        cooldown = min(_AUX_REFETCH_COOLDOWN_SECONDS, backoff.remaining_seconds(now))
        if cooldown <= 0.0:
            return
        self._reference_cooldowns[self._outcome_key(outcome)] = now + cooldown

    def reconcile_and_refresh_pins(self) -> None:
        """Heal lost/stale prefetch state and keep the eviction-pin set current (run from the periodic loop).

        Two edge-triggered steps that together make the pipeline self-correcting between pops:

        - Reconcile: any tracked job awaiting inference that carries LoRAs or TIs, is not yet prepared, and has
          no in-flight request (no deadline entry) is re-requested exactly as a fresh pop would. This heals a
          retryable prefetch-failure requeue (the job re-enters the queue with no deadline), a lost result
          message, and a download-process restart that dropped its in-flight map. A job that already holds a
          live deadline is left alone, so its single deadline remains the authoritative one-shot backstop; the
          tracker's retry policy bounds total attempts, so a permanently failing job cannot loop forever.
        - Pin refresh: recompute the pin set and send a pins-only update only when it differs from the last
          set sent, so a job's completed files stop being pinned without waiting for the next pop, and an
          unchanged set never produces a repeated message.
        """
        self._reconcile_pending_jobs()
        self._refresh_pins()

    def _reconcile_pending_jobs(self) -> None:
        """Re-request prefetch for any aux-bearing pending job left without an in-flight request.

        A job holding a genuine in-flight deadline is left alone (its single deadline is the authoritative
        backstop). A job whose deadline is only a bounding hold because its references are cooling is revisited
        so that, once a cooldown lapses, the reference is re-requested; while the cooldown still holds the
        revisit is a no-op that preserves the existing bounding deadline. A job whose in-flight request left a
        cooling reference out is revisited once none of its outstanding references is cooling, and that request
        keeps the deadline of the hold already running.
        """
        now = self._clock()
        for tracked in self._job_tracker.tracked_jobs():
            if tracked.stage != JobStage.PENDING_INFERENCE or tracked.aux_models_prepared:
                continue
            job = tracked.sdk_api_job_info
            if job.id_ is None:
                continue
            if not (job.payload.loras or job.payload.tis):
                continue
            if job.id_ in self._deadlines and job.id_ not in self._cooling_deadline_jobs:
                if job.id_ not in self._partly_cooling_jobs:
                    continue
                if any(self._reference_is_cooling(key, now) for key in self._outstanding_entries(job)):
                    continue
            self._request_prefetch_for_job(job)

    def _refresh_pins(self) -> None:
        """Send a pins-only update when the current pin set differs from the last one sent (coalesced)."""
        pins = self._current_pins()
        if self._pins_key(pins) == self._last_sent_pins_key:
            return
        self._pin_sender(pins)
        self._remember_sent_pins(pins)

    def has_live_deadline(self, job_id: GenerationID, now: float | None = None) -> bool:
        """Whether a prefetch request for ``job_id`` is in flight (its deadline exists and has not expired).

        Read by the recovery coordinator so save-our-ship give-up defers to a head-of-queue job whose
        auxiliary prefetch is still progressing, bounded by that deadline: once it expires the entry is gone
        (or scan_deadlines salvages the job) and this reports False, so a stalled prefetch cannot defer give-up
        forever.
        """
        deadline = self._deadlines.get(job_id)
        if deadline is None:
            return False
        reference = self._clock() if now is None else now
        return reference < deadline

    def job_ids_with_live_deadlines(self, now: float | None = None) -> set[GenerationID]:
        """Return the ids of jobs whose auxiliary prefetch is still in flight (deadline present, unexpired).

        Read by the deadlock detector so a pending-inference job that is intentionally holding no lane while
        its LoRA/TI prefetch runs in the background download process does not fuel a queue- or general-deadlock
        verdict: "pending plus every process idle" is the aux-prefetch gate working as designed, not a wedge.
        The hold is intrinsically bounded by these deadlines: once a job's deadline expires the entry is gone
        (or ``scan_deadlines`` salvages the job) and it drops out of this set, so a stalled prefetch cannot shield
        the queue from deadlock detection forever.
        """
        reference = self._clock() if now is None else now
        return {job_id for job_id, deadline in self._deadlines.items() if reference < deadline}

    def _outstanding_reference_count(self, job: ImageGenerateJobPopResponse) -> int:
        """How many of a job's auxiliary references are still outstanding (see :meth:`_outstanding_entries`).

        The request builder reads the same set, so the count an operator reads is the set the prefetch is working
        through. A reference inside its post-failure cooldown counts as outstanding, since the job is still
        waiting on it.
        """
        return len(self._outstanding_entries(job))

    def _live_holds(self, now: float) -> list[tuple[GenerationID, float, int]]:
        """Every job currently held on its auxiliary prefetch, as ``(job_id, held_seconds, outstanding)``.

        Held time is measured from the job's pop, which is when its prefetch was requested, so the figure is
        the whole time the job has been unable to dispatch rather than the age of the latest re-request. A job
        whose tracking has gone (submitted, faulted) contributes nothing. The age is floored at zero: it is a
        reported figure, and a clock that disagrees with the tracker's stamp should read as "just now" rather
        than emit a negative duration.
        """
        holds: list[tuple[GenerationID, float, int]] = []
        for job_id in self.job_ids_with_live_deadlines(now):
            tracked = self._job_tracker.get_tracked_job(job_id)
            if tracked is None or tracked.stage != JobStage.PENDING_INFERENCE:
                continue
            held = max(0.0, now - tracked.time_popped) if tracked.time_popped is not None else 0.0
            holds.append((job_id, held, self._outstanding_reference_count(tracked.sdk_api_job_info)))
        return holds

    def announce_slow_holds(self, now: float | None = None) -> None:
        """Name, once per job, any auxiliary hold that has outlasted ``_AUX_HOLD_ANNOUNCE_SECONDS``.

        An aux-held job leaves every inference process idle and the queue non-empty, which reads as a stalled
        worker. Stating the cause turns that into an explained wait. Run from the same periodic step as
        ``scan_deadlines``.
        """
        reference = self._clock() if now is None else now
        for job_id, held, outstanding in self._live_holds(reference):
            if held < _AUX_HOLD_ANNOUNCE_SECONDS or job_id in self._hold_announced:
                continue
            self._hold_announced.add(job_id)
            logger.info(
                f"Job {str(job_id)[:8]} is waiting on {outstanding} auxiliary file(s) (LoRA/TI) to download "
                f"before it can dispatch; held {held:.0f}s so far. Inference processes stay idle by design "
                "while this runs, and the job is dispatched without the missing file(s) if they do not land.",
            )

    def hold_summary(self, now: float | None = None) -> str | None:
        """A one-line census of the current auxiliary holds for the status dump, or None when nothing is held.

        Reported alongside the pending-stage census so a non-empty queue with idle processes carries its
        reason in the same block a reader is already looking at.
        """
        reference = self._clock() if now is None else now
        holds = self._live_holds(reference)
        if not holds:
            return None
        outstanding = sum(count for _job_id, _held, count in holds)
        oldest = max(held for _job_id, held, _count in holds)
        return (
            f"Aux prefetch: {len(holds)} job(s) held on {outstanding} pending LoRA/TI file(s) "
            f"(oldest {oldest:.0f}s); these jobs cannot dispatch until their files land."
        )

    @staticmethod
    def _pins_key(pins: list[AuxModelRef]) -> frozenset[tuple[AuxModelKind, str, bool]]:
        """Order-independent identity of a pin set, for coalescing repeated identical updates."""
        return frozenset((pin.kind, pin.name, bool(pin.is_version)) for pin in pins)

    def _remember_sent_pins(self, pins: list[AuxModelRef]) -> None:
        """Record the pin set just sent (on any request), so the next refresh coalesces against it."""
        self._last_sent_pins_key = self._pins_key(pins)

    def _skip_rejected_aux(self, outcome: AuxPrefetchOutcome) -> None:
        """Let every job waiting on a terminally-rejected auxiliary file proceed without it, not faulting them.

        An auxiliary file the fetch API permanently refuses (a LoRA that is invalid, too large, or NSFW on an
        SFW-only worker; a textual inversion the API rejects) will never be on disk, so waiting or retrying is
        futile and faulting the job needlessly drops otherwise-servable work. The file is recorded as skipped
        so a job's aux set counts as ready without it, and each waiting job is re-evaluated for dispatch. No
        download backoff strike is armed: a rejection is a property of that one file, not a sick download path,
        so it must not withhold unrelated jobs of the same class. The skip is recorded even when no job is still
        waiting, so a later job referencing the same file is not re-requested.
        """
        is_ti = outcome.kind is AuxModelKind.TI
        self._job_tracker.mark_aux_skipped(outcome.name, is_version=outcome.is_version, is_ti=is_ti)
        logger.info(
            f"Aux ({'TI' if is_ti else 'LoRA'}) prefetch rejected for {outcome.name!r} "
            f"({outcome.rejection_reason}); dispatching its job(s) without it.",
        )
        for job_id in outcome.requesting_job_ids:
            if self._job_tracker.mark_job_aux_prepared_if_ready(job_id):
                self._deadlines.pop(job_id, None)
                self._forget_deferral_state(job_id)

    def _skip_disk_refused_aux(self, outcome: AuxPrefetchOutcome, *, now: float) -> None:
        """Let every job waiting on a file the full cache volume refused proceed without it or arming a backoff.

        The download process refuses a file when the volume cannot hold it above the free-space floor with every
        unpinned ad-hoc entry evicted. That is a local disk condition, so it neither arms nor advances the
        CDN download backoff, and the waiting jobs dispatch without the file and do not spend an inference attempt. The
        LoRA offer under that condition is controlled by the disk guard. ``ProcessManager``'s exhaustion verdict
        sets ``WorkerState.lora_disk_exhausted``, which the job popper reads to withhold ``allow_lora``. This path
        does not withhold the offer. The reference is skipped for :data:`_DISK_REFUSAL_SKIP_SECONDS`, recorded
        even when no job is still waiting so a job popped right behind does not repeat the refused request.
        """
        is_ti = outcome.kind is AuxModelKind.TI
        self._job_tracker.mark_aux_skipped(
            outcome.name,
            is_version=outcome.is_version,
            is_ti=is_ti,
            expires_at=now + _DISK_REFUSAL_SKIP_SECONDS,
        )
        self._reference_cooldowns.pop(self._outcome_key(outcome), None)
        salvaged = [
            job_id
            for job_id in outcome.requesting_job_ids
            if self._is_pending(job_id) and self._salvage_via_skip(job_id)
        ]
        served = (
            f"Dispatching job(s) {', '.join(str(job_id)[:8] for job_id in salvaged)} without it."
            if salvaged
            else "No job is still waiting on it."
        )
        logger.info(
            f"Aux ({'TI' if is_ti else 'LoRA'}) prefetch for {outcome.name!r} refused because the cache volume is "
            f"full. {served} The download backoff is not armed.",
        )

    def _fault_failed_outcome(self, outcome: AuxPrefetchOutcome, *, now: float) -> None:
        """Resolve the still-pending jobs waiting on one failed prefetch outcome, arming its class backoff once.

        The download process reports one deduplicated outcome per file, so a single failed download can name
        several jobs. The escalating backoff for that file's class (LoRA or textual inversion) is armed once for
        that download (not once per waiting job), and every named job gets the same retryability verdict, so a
        shared failure neither over-counts backoff strikes nor treats co-waiting jobs inconsistently. A failure
        feeds the same class backoff the inference-side aux-download fault does; once an incident is active a
        fresh failure is terminal, so its jobs are served without the file rather than requeued into the same
        failing download path.

        A terminal (non-retryable) failure memoizes the reference as skipped and dispatches every waiting job
        without it, exactly as a surfaced rejection and the inference path do. A prefetch that cannot obtain a
        reference must not change a job's outcome versus reaching inference (which serves the job without the
        missing file), so no waiting job is faulted no matter how many shared the deduplicated download: the fault
        count does not scale with queue depth, and a job that also obtained valid files is served with them. A
        subsequent failure for an already-memoized reference takes the same skip path. A retryable failure instead
        requeues each waiter for the download path's own retry (after the reference's cooldown) without charging
        an inference attempt or faulting the job: a download the fetch lane cannot satisfy is not a generation
        verdict, and the job would reach inference and run without the file anyway, so an auxiliary failure never
        consumes the generation retry budget. If the reference stays unfetchable the next failure is terminal and
        salvages the job, so a low retry budget can no longer turn a broken download into a dropped job.
        """
        live = [job_id for job_id in outcome.requesting_job_ids if self._is_pending(job_id)]
        if not live:
            # Every job that requested this file has already moved on (dispatched, prepared by a sibling
            # entry, or faulted). A late failure for work nobody is waiting on disturbs nothing and must not
            # manufacture a spurious backoff strike.
            return
        is_ti = outcome.kind is AuxModelKind.TI
        if self._job_tracker.is_aux_skipped(outcome.name, is_version=outcome.is_version, is_ti=is_ti):
            # A prior terminal failure already memoized this reference: let its still-pending jobs dispatch
            # without it rather than arming the backoff again or faulting work a skip has already salvaged.
            for job_id in live:
                self._salvage_via_skip(job_id)
            return
        detail = outcome.detail or "aux prefetch failed"
        if outcome.kind is AuxModelKind.LORA:
            retryable = outcome.retryable and self._arm_lora_backoff(now=now, reference=outcome.name)
        else:
            retryable = outcome.retryable and self._arm_ti_backoff(now=now, reference=outcome.name)
        if not retryable:
            # Terminal: the download will not resolve by retrying, so memoize the reference as skipped and
            # dispatch every waiting job without it, faulting none. Unlike a surfaced rejection (a permanent
            # property of the file), a plain failure is an incident verdict: the skip lapses with the incident's
            # decay window so a fetchable-again reference is retried later rather than silently omitted forever.
            self._job_tracker.mark_aux_skipped(
                outcome.name,
                is_version=outcome.is_version,
                is_ti=is_ti,
                expires_at=now + STRIKE_DECAY_SECONDS,
            )
            # The skip supersedes any re-fetch cooldown (a skipped reference is never re-requested anyway).
            self._reference_cooldowns.pop(self._outcome_key(outcome), None)
            salvaged = [job_id for job_id in live if self._salvage_via_skip(job_id)]
            if salvaged:
                job_list = ", ".join(str(job_id)[:8] for job_id in salvaged)
                logger.info(
                    f"Aux ({'TI' if is_ti else 'LoRA'}) prefetch failed terminally for {outcome.name!r} "
                    f"({detail}); dispatching job(s) {job_list} without it "
                    "(a download failure is not a generation fault).",
                )
            return
        # Retryable (a transient outage the download path may still recover from): hold the reference in a
        # cooldown so the reconcile/pop path re-requests it after a quiet gap instead of re-entering the failing
        # path at once, and keep each waiting job pending for that retry. A download failure is not a generation
        # verdict, so it never charges an inference attempt or faults the job here; if the reference stays
        # unfetchable the next failure is terminal (the incident is now active) and salvages the job without it.
        self._arm_reference_cooldown(outcome, now=now)
        for job_id in live:
            self._requeue_for_aux_refetch(job_id)

    def _salvage_never_started(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        in_flight: dict[str, tuple[int, int]],
        now: float,
    ) -> bool:
        """Serve a job whose outstanding references have no in-flight download; return whether it dispatched.

        The inference child performs its own ad-hoc fetch independent of the parent's prefetch lane, so a job
        dispatched without a prefetched file still gets an independent resolution attempt at inference. The
        prefetch deadline therefore must never convert the prefetch lane's own unavailability (a starved lane, a
        reference cooling after a transient failure, a dead download process) into a fault the inference path
        would not have produced. When none of the job's outstanding references is in the downloader's in-flight
        set, each is recorded skipped and the job is prepared for dispatch. The skip is incident-scoped (mirroring
        a terminal plain failure) so an immediately-following job wanting the same reference dispatches through the
        memoized skip rather than rotting a fresh full deadline window, and so a reference that becomes fetchable
        again is prefetched later rather than omitted forever. A job with any outstanding reference still in flight
        is left to the stalled-in-flight backstop, the one remaining deadline fault. No download backoff strike is
        armed: the lane's unavailability is not evidence of a sick download path for the reference's whole class.
        """
        job_id = job.id_
        if job_id is None:
            return False
        outstanding = self._outstanding_entries(job)
        if not outstanding or any(name in in_flight for _kind, name, _is_version in outstanding):
            return False
        for kind, name, is_version in outstanding:
            self._job_tracker.mark_aux_skipped(
                name,
                is_version=is_version,
                is_ti=kind is AuxModelKind.TI,
                expires_at=now + STRIKE_DECAY_SECONDS,
            )
        if not self._salvage_via_skip(job_id):
            return False
        logger.info(
            f"Aux prefetch deadline reached for job {str(job_id)[:8]} with "
            f"{len(outstanding)} reference(s) never in flight; dispatching without them.",
        )
        return True

    def _salvage_stalled_in_flight(self, job: ImageGenerateJobPopResponse, *, now: float) -> bool:
        """Serve a job whose deadline expired on a stalled in-flight transfer; return whether it dispatched.

        The counterpart of :meth:`_salvage_never_started` for the one case that used to fault: a reference
        whose download is in flight but no longer advancing (or whose deferral budget is spent) at the job's
        deadline. Each outstanding reference is recorded skipped incident-scoped, exactly as a terminal plain
        failure records it, so co-waiting and immediately-following jobs dispatch through the memoized skip
        while the sick transfer recovers or dies on its own; the reference is prefetched again once the skip
        expires. The job dispatches without the files (the inference child still makes its own ad-hoc attempt),
        so aux prefetch can no longer fault a job on any path.
        """
        job_id = job.id_
        if job_id is None:
            return False
        outstanding = self._outstanding_entries(job)
        for kind, name, is_version in outstanding:
            self._job_tracker.mark_aux_skipped(
                name,
                is_version=is_version,
                is_ti=kind is AuxModelKind.TI,
                expires_at=now + STRIKE_DECAY_SECONDS,
            )
        if not self._salvage_via_skip(job_id):
            return False
        logger.info(
            f"Aux prefetch deadline reached for job {str(job_id)[:8]} with {len(outstanding)} stalled "
            "in-flight reference(s); dispatching without them (the transfer continues for future jobs).",
        )
        return True

    def _outstanding_entries(self, job: ImageGenerateJobPopResponse) -> list[tuple[AuxModelKind, str, bool]]:
        """The job's outstanding auxiliary references as ``(kind, name, is_version)`` identity tuples.

        A reference is outstanding until the download process reports it present for this job or it falls under
        a live skip verdict. A report for another job does not count, because the parent does not track
        what is on disk and the file may have been evicted since that report.
        """
        entries: list[tuple[AuxModelKind, str, bool]] = []
        for lora in job.payload.loras or []:
            if self._job_tracker.is_lora_present_for_job(job, lora) or self._job_tracker.is_lora_skipped(lora):
                continue
            entries.append((AuxModelKind.LORA, lora.name, bool(lora.is_version)))
        for ti in job.payload.tis or []:
            if self._job_tracker.is_ti_present_for_job(job, ti.name) or self._job_tracker.is_ti_skipped(ti.name):
                continue
            entries.append((AuxModelKind.TI, ti.name, False))
        return entries

    def _salvage_via_skip(self, job_id: GenerationID) -> bool:
        """Dispatch a job without a now-skipped reference, dropping its deadline; return whether it dispatched.

        Once the reference a job is waiting on is recorded skipped, the job can dispatch without the file: it is
        prepared and its deadline and deferral bookkeeping are cleared. A job still missing some other auxiliary
        file is not prepared by this and keeps waiting on that file, so salvaging one reference never dispatches a
        job whose remaining set is incomplete. Returns True only when the job was prepared and so needs no fault.
        """
        if self._job_tracker.mark_job_aux_prepared_if_ready(job_id):
            self._deadlines.pop(job_id, None)
            self._forget_deferral_state(job_id)
            return True
        return False

    def _requeue_for_aux_refetch(self, job_id: GenerationID) -> None:
        """Keep a still-pending job waiting for an auxiliary re-fetch, dropping the failed attempt's deadline.

        A retryable download failure is a property of the download path, not of the job's generation, so it must
        neither consume the job's inference retry budget nor fault it. The job is already ``PENDING_INFERENCE``
        (auxiliary preparation runs while it is pending), so requeuing is simply clearing the failed attempt's
        deadline and deferral bookkeeping; the reconcile/pop path re-requests the reference once its cooldown
        lapses. A job that has moved on keeps the same clearing, since it no longer holds a live deadline anyway.
        """
        self._deadlines.pop(job_id, None)
        self._forget_deferral_state(job_id)

    def _is_pending(self, job_id: GenerationID) -> bool:
        """Whether the job is still tracked and awaiting inference (so a fault would actually affect it)."""
        tracked = self._job_tracker.get_tracked_job(job_id)
        return tracked is not None and tracked.stage == JobStage.PENDING_INFERENCE

    def _arm_lora_backoff(self, *, now: float, reference: str | None = None) -> bool:
        """Register one LoRA-download timeout strike and return whether a retry is still worthwhile.

        Retryability is read *before* the strike lands: while an incident is already active a fresh failure is
        terminal (requeuing would only re-enter the same failing download path), otherwise it is retryable.
        A strike is taken at most once per open window. A failure while the window is open leaves the ladder
        where it is, so a burst of references failing together counts as one incident, and the ladder advances
        only when a failure follows the window's expiry. ``reference`` is the offending file shown in the warning
        when the strike traces to one specific reference (a reported failure). It is None for the deadline path,
        whose job may carry several references.
        """
        backoff = self._state.lora_download_backoff
        retryable = not backoff.is_escalation_active(now)
        named = f" for {reference!r}" if reference is not None else ""
        if backoff.pops_suppressed(now):
            logger.info(
                f"Aux (LoRA) prefetch failed{named} while LoRA job pops are already withheld for "
                f"{backoff.remaining_seconds(now):.0f}s more. The backoff stays at strike {backoff.strikes}.",
            )
            return retryable
        window = backoff.register_timeout(now)
        logger.warning(
            f"Aux (LoRA) prefetch failed{named}; withholding LoRA job pops for {window:.0f}s "
            f"(strike {self._state.lora_download_backoff.strikes}).",
        )
        return retryable

    def _arm_ti_backoff(self, *, now: float, reference: str | None = None) -> bool:
        """Register one textual-inversion download timeout strike and return whether a retry is worthwhile.

        Mirrors :meth:`_arm_lora_backoff` against the textual-inversion backoff: retryability is read *before*
        the strike lands, so while an incident is already active a fresh failure is terminal (requeuing would
        only re-enter the same failing download path), otherwise it is retryable. Unlike the LoRA backoff this
        window cannot suppress pop traffic: the pop request has no per-request textual-inversion capability flag
        (there is no textual-inversion analogue to ``allow_lora``), so the window influences fault classification
        only. As for LoRA, a strike is taken at most once per open window. ``reference`` is the offending file shown
        in the warning when the strike traces to one reference.
        """
        backoff = self._state.ti_download_backoff
        retryable = not backoff.is_escalation_active(now)
        named = f" for {reference!r}" if reference is not None else ""
        if backoff.pops_suppressed(now):
            logger.info(
                f"Aux (TI) prefetch failed{named} while the textual-inversion download backoff is already active "
                f"for {backoff.remaining_seconds(now):.0f}s more. The backoff stays at strike {backoff.strikes}.",
            )
            return retryable
        window = backoff.register_timeout(now)
        logger.warning(
            f"Aux (TI) prefetch failed{named}; textual-inversion download backoff active for {window:.0f}s "
            f"(strike {self._state.ti_download_backoff.strikes}).",
        )
        return retryable

    def _current_pins(self) -> list[AuxModelRef]:
        """The eviction-pin set: every auxiliary file any not-yet-terminal tracked job still references."""
        seen: set[tuple[AuxModelKind, str, bool]] = set()
        pins: list[AuxModelRef] = []
        for tracked in self._job_tracker.tracked_jobs():
            if tracked.stage not in _PIN_STAGES:
                continue
            payload = tracked.sdk_api_job_info.payload
            for lora in payload.loras or []:
                key = (AuxModelKind.LORA, lora.name, bool(lora.is_version))
                if key not in seen:
                    seen.add(key)
                    pins.append(AuxModelRef(kind=AuxModelKind.LORA, name=lora.name, is_version=bool(lora.is_version)))
            for ti in payload.tis or []:
                key = (AuxModelKind.TI, ti.name, False)
                if key not in seen:
                    seen.add(key)
                    pins.append(AuxModelRef(kind=AuxModelKind.TI, name=ti.name))
        return pins
