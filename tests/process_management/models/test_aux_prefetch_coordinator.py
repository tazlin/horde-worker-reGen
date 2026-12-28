"""Behavioural tests for the parent-side ad-hoc auxiliary (LoRA/TI) prefetch coordinator.

These exercise the three seams the coordinator owns without a live download process: the pop-time request
(correct entries and pin set), the completion path (a job's dispatch gate clears once its whole auxiliary set
is present, and two jobs sharing a file are both prepared), and the failure/deadline paths (a reported failure
faults or salvages its waiters and arms the LoRA-download backoff, a deadline serves a job whose reference never
went in flight and faults only a stalled in-flight transfer, and a late outcome for a moved-on job is a no-op).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse, LorasPayloadEntry, TIPayloadEntry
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
from horde_worker_regen.process_management.models.aux_prefetch_coordinator import AuxPrefetchCoordinator
from tests.process_management.conftest import make_job_pop_response, track_popped_job_async


class _Clock:
    """A hand-advanceable clock so deadline behaviour is deterministic."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class _SenderSpy:
    """Records the (entries, pins) of each prefetch request the coordinator would send."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[AuxPrefetchEntry], list[AuxModelRef]]] = []

    def __call__(self, entries: list[AuxPrefetchEntry], pins: list[AuxModelRef]) -> None:
        self.calls.append((entries, pins))


class _PinSenderSpy:
    """Records each pins-only update the coordinator would send."""

    def __init__(self) -> None:
        self.calls: list[list[AuxModelRef]] = []

    def __call__(self, pins: list[AuxModelRef]) -> None:
        self.calls.append(pins)


class _InFlightSpy:
    """A scriptable stand-in for the downloader's in-flight ad-hoc prefetch set (name -> (downloaded, total))."""

    def __init__(self) -> None:
        self.map: dict[str, tuple[int, int]] = {}

    def __call__(self) -> dict[str, tuple[int, int]]:
        return dict(self.map)


def _lora(name: str, *, is_version: bool = False) -> LorasPayloadEntry:
    return LorasPayloadEntry(name=name, model=1.0, clip=1.0, is_version=is_version)


def _job(
    *, loras: list[LorasPayloadEntry] | None = None, tis: list[TIPayloadEntry] | None = None
) -> ImageGenerateJobPopResponse:
    return make_job_pop_response("some-model", loras=loras, tis=tis)


def _make(
    tracker: JobTracker,
    *,
    clock: _Clock | None = None,
    timeout: float = 120.0,
    pin_sender: _PinSenderSpy | None = None,
    in_flight: _InFlightSpy | None = None,
) -> tuple[AuxPrefetchCoordinator, _SenderSpy, WorkerState, _Clock]:
    state = WorkerState()
    sender = _SenderSpy()
    the_clock = clock if clock is not None else _Clock()
    coordinator = AuxPrefetchCoordinator(
        job_tracker=tracker,
        state=state,
        prefetch_sender=sender,
        download_timeout_provider=lambda: timeout,
        pin_sender=pin_sender if pin_sender is not None else _PinSenderSpy(),
        in_flight_provider=in_flight if in_flight is not None else _InFlightSpy(),
        clock=the_clock,
    )
    return coordinator, sender, state, the_clock


@contextmanager
def _captured_info() -> Iterator[list[str]]:
    """Collect the INFO-and-above messages emitted inside the block, for assertions on operator-facing lines."""
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        yield messages
    finally:
        logger.remove(sink_id)


def _ok_message(job: ImageGenerateJobPopResponse, name: str) -> HordeAuxPrefetchResultMessage:
    """A success outcome message for one LoRA of one job."""
    assert job.id_ is not None
    return HordeAuxPrefetchResultMessage(
        process_id=9000,
        process_launch_identifier=1,
        info="r",
        outcomes=[AuxPrefetchOutcome(kind=AuxModelKind.LORA, name=name, ok=True, requesting_job_ids=[job.id_])],
    )


async def test_pop_with_loras_sends_one_request_with_entries_and_pins() -> None:
    """Popping a LoRA job issues exactly one request with its uncached entries and the tracked pin set."""
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA"), _lora("12345", is_version=True)])
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, _clock = _make(tracker)

    coordinator.on_job_popped(job)

    assert len(sender.calls) == 1
    entries, pins = sender.calls[0]
    assert {(e.kind, e.name, e.is_version) for e in entries} == {
        (AuxModelKind.LORA, "styleA", False),
        (AuxModelKind.LORA, "12345", True),
    }
    assert all(e.requesting_job_id == job.id_ for e in entries)
    # The pin set covers every auxiliary file the tracked job still references.
    assert {(p.kind, p.name, p.is_version) for p in pins} == {
        (AuxModelKind.LORA, "styleA", False),
        (AuxModelKind.LORA, "12345", True),
    }


async def test_pop_without_aux_sends_nothing() -> None:
    """A job with neither LoRAs nor TIs triggers no prefetch request."""
    tracker = JobTracker()
    job = _job()
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, _clock = _make(tracker)

    coordinator.on_job_popped(job)

    assert sender.calls == []


async def test_present_entry_is_requested_and_its_immediate_success_prepares_the_job() -> None:
    """A LoRA already on disk is still requested, and the download process's immediate success clears the gate."""
    tracker = JobTracker()
    job = _job(loras=[_lora("on-disk-style")])
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, _clock = _make(tracker)

    coordinator.on_job_popped(job)

    assert len(sender.calls) == 1
    assert [entry.name for entry in sender.calls[0][0]] == ["on-disk-style"]
    assert tracker.are_job_aux_models_prepared(job) is False
    # The download process reports an entry already present as a success, sent without a fetch.
    coordinator.on_prefetch_result(_ok_message(job, "on-disk-style"))
    assert tracker.are_job_aux_models_prepared(job) is True
    assert job.id_ not in coordinator.job_ids_with_live_deadlines()


async def test_skipped_and_cooling_references_are_not_requested() -> None:
    """Every reference of a popped job is requested except one under a skip verdict or a re-fetch cooldown."""
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    coordinator, sender, _state, _clock = _make(tracker, clock=clock)
    tracker.mark_aux_skipped("skipped", is_version=False, is_ti=False)
    earlier = _job(loras=[_lora("cooling")])
    await track_popped_job_async(tracker, earlier)
    coordinator.on_job_popped(earlier)
    assert earlier.id_ is not None
    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="cooling",
                    ok=False,
                    retryable=True,
                    detail="transient",
                    requesting_job_ids=[earlier.id_],
                ),
            ],
        ),
    )

    job = _job(loras=[_lora("skipped"), _lora("cooling"), _lora("fresh")])
    await track_popped_job_async(tracker, job)
    coordinator.on_job_popped(job)

    entries, _pins = sender.calls[-1]
    assert [entry.name for entry in entries] == ["fresh"]


async def test_reference_reported_present_for_the_job_is_not_asked_again_after_a_cooldown() -> None:
    """A re-request for a job leaves out a reference already reported present for that job.

    The report stays true while the job is tracked, because the pins that protect the file cover the job. Requesting
    again would arm a fresh in-flight deadline that hides the job from the reconcile sweep, so the cooling
    reference would never be re-requested.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    coordinator, sender, _state, _clock = _make(tracker, clock=clock)
    job = _job(loras=[_lora("landed"), _lora("flaky")])
    await track_popped_job_async(tracker, job)
    coordinator.on_job_popped(job)
    assert job.id_ is not None
    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(kind=AuxModelKind.LORA, name="landed", ok=True, requesting_job_ids=[job.id_]),
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="flaky",
                    ok=False,
                    retryable=True,
                    detail="transient",
                    requesting_job_ids=[job.id_],
                ),
            ],
        ),
    )
    requests_after_failure = len(sender.calls)

    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == requests_after_failure

    clock.now += 60.0
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == requests_after_failure + 1
    assert [entry.name for entry in sender.calls[-1][0]] == ["flaky"]
    coordinator.on_prefetch_result(_ok_message(job, "flaky"))
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_lora_reported_downloaded_earlier_is_requested_again_for_a_later_job() -> None:
    """A later job for a LoRA an earlier job downloaded queries the download process again before it dispatches.

    The download process evicts ad-hoc LoRAs (the free-disk floor guard and the over-budget evictor) and does not
    report an eviction to the parent. Only the download process can report whether the file is still on disk, so the
    second job's request lists the LoRA and the job stays gated until the response arrives.
    """
    tracker = JobTracker()
    first = _job(loras=[_lora("evictable")])
    await track_popped_job_async(tracker, first)
    coordinator, sender, _state, _clock = _make(tracker)
    coordinator.on_job_popped(first)
    coordinator.on_prefetch_result(_ok_message(first, "evictable"))
    assert tracker.are_job_aux_models_prepared(first) is True
    # The first job leaves the tracker, its pin lapses, and the download process evicts the file. The eviction
    # is not sent to the parent.
    tracker.handle_job_fault_now(first, retryable=False, fault_reason="finished")

    second = _job(loras=[_lora("evictable")])
    await track_popped_job_async(tracker, second)
    coordinator.on_job_popped(second)

    assert len(sender.calls) == 2
    entries, pins = sender.calls[-1]
    assert [(entry.kind, entry.name, entry.requesting_job_id) for entry in entries] == [
        (AuxModelKind.LORA, "evictable", second.id_),
    ]
    assert {(pin.kind, pin.name) for pin in pins} == {(AuxModelKind.LORA, "evictable")}
    assert tracker.are_job_aux_models_prepared(second) is False


async def test_completion_marks_prepared_and_clears_deadline() -> None:
    """A success outcome caches the file, prepares the job, and drops its deadline (no later fault)."""
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, _state, clock = _make(tracker, timeout=30.0)
    coordinator.on_job_popped(job)

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="styleA",
                    ok=True,
                    requesting_job_ids=[job.id_],
                ),
            ],
        ),
    )

    assert tracker.are_job_aux_models_prepared(job) is True
    # The deadline is cleared, so a later scan past it does not fault the (now prepared) job.
    clock.now += 10_000.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE


async def test_two_jobs_sharing_a_lora_both_prepared_by_one_outcome() -> None:
    """One shared-LoRA outcome carrying both job ids prepares both jobs."""
    tracker = JobTracker()
    job_a = _job(loras=[_lora("shared")])
    job_b = _job(loras=[_lora("shared")])
    await track_popped_job_async(tracker, job_a)
    await track_popped_job_async(tracker, job_b)
    coordinator, _sender, _state, _clock = _make(tracker)
    coordinator.on_job_popped(job_a)
    coordinator.on_job_popped(job_b)

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="shared",
                    ok=True,
                    requesting_job_ids=[job_a.id_, job_b.id_],
                ),
            ],
        ),
    )

    assert tracker.are_job_aux_models_prepared(job_a) is True
    assert tracker.are_job_aux_models_prepared(job_b) is True


async def test_partial_completion_does_not_prepare_multi_lora_job() -> None:
    """A job needing two LoRAs is prepared only once the second one lands, not the first."""
    tracker = JobTracker()
    job = _job(loras=[_lora("one"), _lora("two")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, _state, _clock = _make(tracker)
    coordinator.on_job_popped(job)

    def _ok(name: str) -> HordeAuxPrefetchResultMessage:
        return HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[AuxPrefetchOutcome(kind=AuxModelKind.LORA, name=name, ok=True, requesting_job_ids=[job.id_])],
        )

    coordinator.on_prefetch_result(_ok("one"))
    assert tracker.are_job_aux_models_prepared(job) is False
    coordinator.on_prefetch_result(_ok("two"))
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_retryable_failure_requeues_job_without_faulting_and_arms_backoff() -> None:
    """A retryable LoRA prefetch failure requeues the pending job and arms a backoff strike, faulting neither.

    A download failure is not a generation verdict, so it neither charges an inference attempt nor faults the
    job: the job stays pending for an aux re-fetch (even with a single-attempt retry budget) while the strike
    protects the download path.
    """
    tracker = JobTracker()
    tracker.set_retry_policy(1)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, state, _clock = _make(tracker)
    coordinator.on_job_popped(job)

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="styleA",
                    ok=False,
                    retryable=True,
                    detail="civitai down",
                    requesting_job_ids=[job.id_],
                ),
            ],
        ),
    )

    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is False
    tracked = tracker.get_tracked_job(job.id_)
    assert tracked is not None and tracked.inference_attempts == 0
    assert state.lora_download_backoff.strikes == 1


async def test_terminal_lora_rejection_dispatches_job_without_it() -> None:
    """A terminally-rejected LoRA lets its job dispatch (prepared, not faulted) and arms no backoff strike."""
    tracker = JobTracker()
    job = _job(loras=[_lora("badlora")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, state, _clock = _make(tracker)
    coordinator.on_job_popped(job)

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="badlora",
                    ok=False,
                    retryable=False,
                    rejection_reason="invalid",
                    requesting_job_ids=[job.id_],
                ),
            ],
        ),
    )

    # The job is prepared and stays pending inference (dispatchable), not faulted to PENDING_SUBMIT.
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    # A rejected file is a property of that one LoRA, not a sick download path, so no backoff is armed.
    assert state.lora_download_backoff.strikes == 0


async def test_shared_rejected_lora_dispatches_both_jobs_no_strike() -> None:
    """One rejection outcome naming two jobs sharing the LoRA prepares both and arms no backoff strike."""
    tracker = JobTracker()
    job_a = _job(loras=[_lora("badshared")])
    job_b = _job(loras=[_lora("badshared")])
    await track_popped_job_async(tracker, job_a)
    await track_popped_job_async(tracker, job_b)
    coordinator, _sender, state, _clock = _make(tracker)
    coordinator.on_job_popped(job_a)
    coordinator.on_job_popped(job_b)

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="badshared",
                    ok=False,
                    retryable=False,
                    rejection_reason="too_large",
                    requesting_job_ids=[job_a.id_, job_b.id_],
                ),
            ],
        ),
    )

    assert tracker.are_job_aux_models_prepared(job_a) is True
    assert tracker.are_job_aux_models_prepared(job_b) is True
    assert tracker.get_stage(job_a.id_) == JobStage.PENDING_INFERENCE
    assert tracker.get_stage(job_b.id_) == JobStage.PENDING_INFERENCE
    assert state.lora_download_backoff.strikes == 0


async def test_rejected_lora_not_re_requested_on_next_job() -> None:
    """After a rejection is recorded, a later job referencing the same LoRA prepares with no new request."""
    tracker = JobTracker()
    job_a = _job(loras=[_lora("badlora")])
    await track_popped_job_async(tracker, job_a)
    coordinator, sender, _state, _clock = _make(tracker)
    coordinator.on_job_popped(job_a)
    # The pop issued one request naming the LoRA.
    assert len(sender.calls) == 1

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="badlora",
                    ok=False,
                    retryable=False,
                    rejection_reason="nsfw",
                    requesting_job_ids=[job_a.id_],
                ),
            ],
        ),
    )

    # A new job referencing the same rejected LoRA is prepared immediately, and no new prefetch entry is sent.
    job_b = _job(loras=[_lora("badlora")])
    await track_popped_job_async(tracker, job_b)
    coordinator.on_job_popped(job_b)

    assert len(sender.calls) == 1
    assert tracker.are_job_aux_models_prepared(job_b) is True
    assert tracker.get_stage(job_b.id_) == JobStage.PENDING_INFERENCE


async def test_shared_lora_failure_arms_backoff_once_and_requeues_both_jobs() -> None:
    """One failed download shared by two jobs requeues both (faulting neither) and registers a single strike."""
    tracker = JobTracker()
    job_a = _job(loras=[_lora("shared")])
    job_b = _job(loras=[_lora("shared")])
    await track_popped_job_async(tracker, job_a)
    await track_popped_job_async(tracker, job_b)
    coordinator, _sender, state, _clock = _make(tracker)
    coordinator.on_job_popped(job_a)
    coordinator.on_job_popped(job_b)

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="shared",
                    ok=False,
                    retryable=True,
                    requesting_job_ids=[job_a.id_, job_b.id_],
                ),
            ],
        ),
    )

    assert tracker.get_stage(job_a.id_) == JobStage.PENDING_INFERENCE
    assert tracker.get_stage(job_b.id_) == JobStage.PENDING_INFERENCE
    # One download failed once, so exactly one strike is registered despite two waiting jobs.
    assert state.lora_download_backoff.strikes == 1


async def test_deadline_expiry_salvages_unresolved_job() -> None:
    """A job whose reference never enters an in-flight download is served without it once its deadline passes.

    The deadline bounds how long the job waits on the prefetch lane, not the job's fate: with nothing in flight
    the reference is recorded skipped and the job dispatches, since the inference child would fetch the file
    itself and the prefetch lane's own unavailability must not manufacture a fault. No download backoff strike is
    armed for a reference the lane simply never started.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, state, _clock = _make(tracker, clock=clock, timeout=60.0)
    coordinator.on_job_popped(job)

    # Before the deadline, the job is untouched.
    clock.now += 30.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is False

    # Past the deadline with nothing in flight, the job is dispatched without the reference, faulting none.
    clock.now += 40.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.is_lora_skipped(_lora("styleA")) is True
    assert state.lora_download_backoff.strikes == 0


async def test_short_ttl_caps_salvage_deadline_within_fraction() -> None:
    """A short-ttl job is salvage-dispatched by ``time_popped + fraction*ttl``, well before the download timeout.

    The download-timeout deadline would outlast the job's whole ttl (its SLA), so a never-in-flight reference
    would only be salvaged after the horde had already aborted the job. The ttl-coherent cap pulls salvage
    inside a winnable window.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")]).model_copy(update={"ttl": 100})
    # Align the tracked pop time with the coordinator's injected clock so the ttl cap is computed against it.
    await track_popped_job_async(tracker, job, time_popped=clock.now)
    coordinator, _sender, _state, _clock = _make(tracker, clock=clock, timeout=120.0)
    coordinator.on_job_popped(job)

    # The ttl cap is 1000 + 0.35*100 = 1035, far earlier than the 1000+120 = 1120 download-timeout deadline.
    clock.now += 30.0  # 1030: before the cap, the job still waits.
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is False

    clock.now += 10.0  # 1040: past the ttl cap (1035) but far under the raw timeout deadline (1120).
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.is_lora_skipped(_lora("styleA")) is True


async def test_no_ttl_keeps_download_timeout_deadline() -> None:
    """A job the horde gave no ttl keeps the download-timeout deadline (existing salvage timing preserved)."""
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])  # ttl is None
    await track_popped_job_async(tracker, job, time_popped=clock.now)
    coordinator, _sender, _state, _clock = _make(tracker, clock=clock, timeout=60.0)
    coordinator.on_job_popped(job)

    # Past where a 0.35*ttl cap would fire for a short ttl, but with no ttl the raw 1060 timeout still governs.
    clock.now += 40.0  # 1040: before the download-timeout deadline (1060).
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is False

    clock.now += 25.0  # 1065: past the download-timeout deadline.
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_wind_down_caps_a_hold_armed_before_the_shutdown_request() -> None:
    """A hold running when the operator asks the worker to stop ends within the wind-down grace window.

    The ordinary hold budget assumes other work is running behind the hold; once the popper has stopped the
    held job is the only work left, so the remainder of that budget is a fully idle card and a shutdown the
    operator is waiting on. The cap is applied to deadlines armed before the request as well, or a hold that
    predates it would keep its full pre-shutdown budget.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])  # no ttl: only the timeout and wind-down caps apply
    await track_popped_job_async(tracker, job, time_popped=clock.now)
    coordinator, _sender, state, _clock = _make(tracker, clock=clock, timeout=600.0)
    coordinator.on_job_popped(job)

    clock.now += 30.0  # 1030: deep inside the 1600 download-timeout deadline, still waiting.
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is False

    # The shutdown request lands. The coordinator reads wall-clock time, which the injected clock stands in for.
    state.shutting_down = True
    state.shutting_down_time = clock.now

    clock.now += 5.0  # 1035: inside the grace window, so a transfer about to land still gets to land.
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is False

    clock.now += 6.0  # 1041: past the grace window, far short of the raw 1600 deadline.
    coordinator.scan_deadlines()
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.is_lora_skipped(_lora("styleA")) is True
    assert coordinator.has_live_deadline(job.id_) is False


async def test_wind_down_expiry_of_a_live_transfer_leaves_no_backoff_strike() -> None:
    """A hold the wind-down cap ends does not record a download-path strike, and does not defer past the cap.

    The grace expiry fires on the operator's schedule, not on evidence that the download path is sick: the
    transfer here is advancing normally and would ordinarily defer. Serving the job without the file is still
    right (the card is otherwise idle), but arming the class backoff off that expiry would blame a healthy
    CDN and carry a spurious warning into the next session.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job, time_popped=clock.now)
    in_flight = _InFlightSpy()
    coordinator, _sender, state, _clock = _make(tracker, clock=clock, timeout=600.0, in_flight=in_flight)
    coordinator.on_job_popped(job)

    state.shutting_down = True
    state.shutting_down_time = clock.now

    in_flight.map = {"styleA": (2_000, 10_000)}
    clock.now += 11.0  # past the grace window; the transfer is live and advancing.
    coordinator.scan_deadlines()

    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.is_lora_skipped(_lora("styleA")) is True
    assert state.lora_download_backoff.strikes == 0


async def test_ti_job_gates_and_prepares_like_loras() -> None:
    """A textual-inversion job sends a TI entry and is prepared when it lands."""
    tracker = JobTracker()
    job = _job(tis=[TIPayloadEntry(name="emb-1")])
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, _clock = _make(tracker)
    coordinator.on_job_popped(job)

    assert len(sender.calls) == 1
    entries, _pins = sender.calls[0]
    assert [(e.kind, e.name) for e in entries] == [(AuxModelKind.TI, "emb-1")]

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[AuxPrefetchOutcome(kind=AuxModelKind.TI, name="emb-1", ok=True, requesting_job_ids=[job.id_])],
        ),
    )
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_outcome_for_gone_job_is_a_noop() -> None:
    """A success outcome for a job that already faulted/left the queue neither raises nor mutates it."""
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, _state, _clock = _make(tracker)
    coordinator.on_job_popped(job)

    # The job is faulted out of the pending queue before the outcome arrives.
    tracker.handle_job_fault_now(job, retryable=False, fault_reason="gone")
    assert tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(kind=AuxModelKind.LORA, name="styleA", ok=True, requesting_job_ids=[job.id_])
            ],
        ),
    )

    # The already-terminal job is not resurrected into a prepared/pending state.
    assert tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT
    assert tracker.are_job_aux_models_prepared(job) is False


async def test_failure_for_gone_job_does_not_double_fault() -> None:
    """A failure outcome for a job no longer pending is a no-op (no spurious extra strike/fault)."""
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, state, _clock = _make(tracker)
    coordinator.on_job_popped(job)
    tracker.handle_job_fault_now(job, retryable=False, fault_reason="gone")

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="styleA",
                    ok=False,
                    requesting_job_ids=[job.id_],
                ),
            ],
        ),
    )

    assert state.lora_download_backoff.strikes == 0


async def test_reconcile_re_requests_a_pending_job_with_no_in_flight_request_then_prepares_it() -> None:
    """A pending aux job left without a request (lost message, downloader restart, requeue) is healed.

    The sweep finds a PENDING_INFERENCE LoRA job that is not prepared and has no live deadline, re-requests
    it (arming a fresh deadline), and a later success outcome prepares it so it becomes dispatchable.
    """
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, _clock = _make(tracker, timeout=60.0)

    # No pop-time request was recorded for this job (its request message was lost, or the downloader restarted
    # and dropped its in-flight map), so it sits pending with no deadline. The sweep must re-request it.
    assert coordinator.has_live_deadline(job.id_) is False
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == 1
    assert coordinator.has_live_deadline(job.id_) is True

    # A second immediate sweep must not double-request it (it now has a live deadline).
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == 1

    # When the download succeeds the job is prepared and becomes dispatchable.
    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(kind=AuxModelKind.LORA, name="styleA", ok=True, requesting_job_ids=[job.id_]),
            ],
        ),
    )
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_reconcile_does_not_re_arm_a_job_with_a_live_deadline() -> None:
    """A job whose result never arrives is resolved at its deadline exactly once; the sweep never re-arms it.

    While its deadline is live the reconcile sweep must not issue a second request for the same job. Once the
    deadline resolves the job (served without its never-in-flight reference), it is prepared, so a follow-up
    sweep neither re-requests nor resurrects it: a prepared job is out of the sweep's scope.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, _clock = _make(tracker, clock=clock, timeout=60.0)
    coordinator.on_job_popped(job)
    assert len(sender.calls) == 1

    # While the deadline is live, repeated sweeps must not issue a second request for the same job.
    clock.now += 30.0
    coordinator.reconcile_and_refresh_pins()
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == 1

    # The result never arrives; the deadline serves the job without the reference exactly once.
    clock.now += 40.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is True
    # A follow-up sweep does not re-request the now-prepared job.
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == 1


async def test_reconcile_marks_prepared_when_everything_already_reported_present() -> None:
    """A pending aux job whose files were all reported present for it (no deadline) is prepared by the sweep."""
    tracker = JobTracker()
    job = _job(loras=[_lora("already")])
    await track_popped_job_async(tracker, job)
    assert job.id_ is not None
    tracker.record_aux_present(job.id_, "already", is_version=False, is_ti=False)
    coordinator, sender, _state, _clock = _make(tracker)

    coordinator.reconcile_and_refresh_pins()

    assert sender.calls == []
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_pins_only_update_sent_when_pin_set_shrinks_after_completion() -> None:
    """Pins shrink after a job completes: the next periodic step emits one pins-only update, then none."""
    tracker = JobTracker()
    job_a = _job(loras=[_lora("keep")])
    job_b = _job(loras=[_lora("drop")])
    await track_popped_job_async(tracker, job_a)
    await track_popped_job_async(tracker, job_b)
    pins = _PinSenderSpy()
    coordinator, _sender, _state, _clock = _make(tracker, pin_sender=pins)
    coordinator.on_job_popped(job_a)
    coordinator.on_job_popped(job_b)

    # The pin set is current (both jobs' files) after the pops, so a refresh sends nothing.
    coordinator.reconcile_and_refresh_pins()
    assert pins.calls == []

    # job_b completes and leaves the pinned stages, so its file is no longer pinned.
    tracker.handle_job_fault_now(job_b, retryable=False, fault_reason="done")
    coordinator.reconcile_and_refresh_pins()
    assert len(pins.calls) == 1
    assert {(p.kind, p.name) for p in pins.calls[0]} == {(AuxModelKind.LORA, "keep")}

    # An identical consecutive pin set produces no second message (coalesced on change only).
    coordinator.reconcile_and_refresh_pins()
    assert len(pins.calls) == 1


async def test_deadline_defers_while_file_in_flight_then_prepares_on_completion() -> None:
    """A deadline that expires while the file is still downloading defers the fault, then completes normally.

    The job is not faulted at the original deadline because the downloader still shows its file in flight; when
    the download finishes (after that original deadline) the result outcome prepares the job as usual.
    """
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    in_flight = _InFlightSpy()
    coordinator, _sender, state, clock = _make(tracker, timeout=60.0, in_flight=in_flight)
    coordinator.on_job_popped(job)

    # The file is still transferring (bytes present) when the deadline passes, so the fault is deferred.
    in_flight.map = {"styleA": (1_000, 10_000)}
    clock.now += 61.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert state.lora_download_backoff.strikes == 0
    assert coordinator.has_live_deadline(job.id_) is True

    # The download completes after the original deadline; the success outcome still prepares the job.
    in_flight.map = {}
    coordinator.on_prefetch_result(_ok_message(job, "styleA"))
    assert tracker.are_job_aux_models_prepared(job) is True


async def test_deadline_defers_to_cap_then_salvages_when_bytes_unreported() -> None:
    """A file in flight but reporting no bytes defers up to the cap (three budgets total), then salvages.

    Once the deferral budget is spent the job is served without the stalled reference (dispatched bare) rather
    than faulted, so a wedged transfer never drops the job; the class backoff still arms as real evidence of a
    sick download path.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    in_flight = _InFlightSpy()
    coordinator, _sender, state, _clock = _make(tracker, clock=clock, timeout=60.0, in_flight=in_flight)
    coordinator.on_job_popped(job)

    # The engine cannot report progress (zero bytes): the first two expiries defer, bounded by the cap.
    in_flight.map = {"styleA": (0, 0)}
    for _ in range(2):
        clock.now += 61.0
        coordinator.scan_deadlines()
        assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
        assert state.lora_download_backoff.strikes == 0

    # The third expiry is out of deferral budget: the job is salvaged (served without the reference), the
    # reference recorded skipped, the deadline cleared, and one strike armed. It is never faulted.
    clock.now += 61.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.is_lora_skipped(_lora("styleA")) is True
    assert coordinator.has_live_deadline(job.id_) is False
    assert state.lora_download_backoff.strikes == 1


async def test_deadline_defers_once_then_salvages_when_reported_bytes_stall() -> None:
    """A file reporting bytes that stop advancing defers exactly once, then salvages the job at the next expiry."""
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    in_flight = _InFlightSpy()
    coordinator, _sender, state, _clock = _make(tracker, clock=clock, timeout=60.0, in_flight=in_flight)
    coordinator.on_job_popped(job)

    # First expiry: bytes are reported but there is no prior observation to call it stalled, so it defers.
    in_flight.map = {"styleA": (2_000, 10_000)}
    clock.now += 61.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert state.lora_download_backoff.strikes == 0

    # Next expiry: the reported bytes have not advanced, so the stall is detected and the job is served without
    # the reference (salvaged, not faulted) while the strike records the sick download path.
    clock.now += 61.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is True
    assert tracker.is_lora_skipped(_lora("styleA")) is True
    assert state.lora_download_backoff.strikes == 1


async def test_deadline_salvages_when_no_matching_file_in_flight() -> None:
    """An expiry with no matching in-flight file serves the job without the reference rather than faulting it.

    Another file downloading does not defer this job's deadline (it is not the file this job needs), and with
    the job's own reference absent from the in-flight set the deadline serves the job without it. The stalled
    backstop fault is reserved for a reference that is itself in flight and not advancing, so a job with nothing
    of its own in flight is dispatched, not struck.
    """
    clock = _Clock()
    tracker = JobTracker(clock=clock)
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    in_flight = _InFlightSpy()
    coordinator, _sender, state, _clock = _make(tracker, clock=clock, timeout=60.0, in_flight=in_flight)
    coordinator.on_job_popped(job)

    # A different file is downloading, but not the one this job needs, so this job has nothing in flight.
    in_flight.map = {"other-file": (500, 1_000)}
    clock.now += 61.0
    coordinator.scan_deadlines()
    assert tracker.get_stage(job.id_) == JobStage.PENDING_INFERENCE
    assert tracker.are_job_aux_models_prepared(job) is True
    assert state.lora_download_backoff.strikes == 0


async def test_deferral_never_resurrects_a_job_that_moved_on() -> None:
    """A file in flight for a job that already left the pending queue neither defers nor resurrects it."""
    tracker = JobTracker()
    job = _job(loras=[_lora("styleA")])
    await track_popped_job_async(tracker, job)
    in_flight = _InFlightSpy()
    coordinator, _sender, state, clock = _make(tracker, timeout=60.0, in_flight=in_flight)
    coordinator.on_job_popped(job)

    # The job faults out of the pending queue while its file is still in flight (its deadline still tracked).
    tracker.handle_job_fault_now(job, retryable=False, fault_reason="gone")
    assert tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT

    in_flight.map = {"styleA": (1_000, 10_000)}
    clock.now += 61.0
    coordinator.scan_deadlines()

    # It is not deferred back to pending, not prepared, and no spurious backoff strike is manufactured.
    assert tracker.get_stage(job.id_) == JobStage.PENDING_SUBMIT
    assert tracker.are_job_aux_models_prepared(job) is False
    assert state.lora_download_backoff.strikes == 0
    assert coordinator.has_live_deadline(job.id_) is False


class TestAuxHoldReporting:
    """A job held on its auxiliary files states that fact, so an idle-looking worker is explained.

    An aux-held job holds no lane, so every inference process reports WAITING_FOR_JOB while the queue is
    non-empty. Without a stated cause that reads as a stall. These cover the census the status dump prints
    and the one-shot log line that names a hold once it has lasted long enough to be worth explaining.
    """

    @staticmethod
    def _held_setup(
        tracker: JobTracker,
        *,
        timeout: float = 600.0,
    ) -> tuple[AuxPrefetchCoordinator, _Clock]:
        """A coordinator whose clock is anchored to real time, so held ages match the tracker's pop stamps."""
        clock = _Clock()
        clock.now = time.time()
        coordinator, _sender, _state, _clock = _make(tracker, clock=clock, timeout=timeout)
        return coordinator, clock

    async def test_summary_reports_held_job_count_outstanding_files_and_age(self) -> None:
        """The census names how many jobs wait, how many files they wait on, and how long."""
        tracker = JobTracker()
        job = _job(loras=[_lora("styleA"), _lora("styleB")])
        await track_popped_job_async(tracker, job)
        coordinator, clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)

        clock.now += 45.0
        summary = coordinator.hold_summary()

        assert summary is not None
        assert "1 job(s)" in summary
        assert "2 pending LoRA/TI file(s)" in summary
        assert "oldest 45s" in summary

    async def test_summary_counts_only_files_still_outstanding(self) -> None:
        """A file that has landed stops being counted, so the census tracks remaining work, not the request."""
        tracker = JobTracker()
        job = _job(loras=[_lora("styleA"), _lora("styleB")])
        await track_popped_job_async(tracker, job)
        coordinator, _clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)

        coordinator.on_prefetch_result(_ok_message(job, "styleA"))
        summary = coordinator.hold_summary()

        assert summary is not None
        assert "1 pending LoRA/TI file(s)" in summary

    async def test_no_summary_when_nothing_is_held(self) -> None:
        """A worker with no auxiliary holds prints no line at all rather than an empty census."""
        tracker = JobTracker()
        job = _job()
        await track_popped_job_async(tracker, job)
        coordinator, _clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)

        assert coordinator.hold_summary() is None

    async def test_no_summary_once_the_job_is_prepared(self) -> None:
        """The hold ends when the files land, so the explanation stops with it."""
        tracker = JobTracker()
        job = _job(loras=[_lora("styleA")])
        await track_popped_job_async(tracker, job)
        coordinator, _clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)
        assert coordinator.hold_summary() is not None

        coordinator.on_prefetch_result(_ok_message(job, "styleA"))

        assert coordinator.hold_summary() is None

    async def test_slow_hold_is_named_once_not_every_scan(self) -> None:
        """A long hold explains itself once; repeated scans do not re-log the same job."""
        tracker = JobTracker()
        job = _job(loras=[_lora("styleA")])
        await track_popped_job_async(tracker, job)
        coordinator, clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)

        clock.now += 30.0
        with _captured_info() as messages:
            coordinator.announce_slow_holds()
            coordinator.announce_slow_holds()
            clock.now += 30.0
            coordinator.announce_slow_holds()

        holds_named = [message for message in messages if "waiting on 1 auxiliary file(s)" in message]
        assert len(holds_named) == 1
        assert str(job.id_)[:8] in holds_named[0]

    async def test_short_hold_is_not_named(self) -> None:
        """A brief wait is ordinary scheduling noise and stays out of the log."""
        tracker = JobTracker()
        job = _job(loras=[_lora("styleA")])
        await track_popped_job_async(tracker, job)
        coordinator, clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)

        clock.now += 1.0
        with _captured_info() as messages:
            coordinator.announce_slow_holds()

        assert not [message for message in messages if "auxiliary file(s)" in message]

    async def test_a_later_hold_of_the_same_job_is_named_again(self) -> None:
        """The one-shot marker belongs to a hold, not to a job, so a genuinely new hold explains itself too."""
        tracker = JobTracker()
        job = _job(loras=[_lora("styleA")])
        await track_popped_job_async(tracker, job)
        coordinator, clock = self._held_setup(tracker)
        coordinator.on_job_popped(job)
        clock.now += 30.0
        with _captured_info() as first:
            coordinator.announce_slow_holds()

        # The download process dies and restarts, so the still-uncached job is re-requested against the
        # fresh downloader: a new hold, which the operator has not been told about.
        coordinator.on_downloader_reset()
        coordinator.on_job_popped(job)
        clock.now += 30.0
        with _captured_info() as second:
            coordinator.announce_slow_holds()

        assert [message for message in first if "auxiliary file(s)" in message]
        assert [message for message in second if "auxiliary file(s)" in message]


def _failed_lora_message(
    job: ImageGenerateJobPopResponse,
    name: str,
    *,
    failure_kind: AuxPrefetchFailureKind,
    is_version: bool = False,
) -> HordeAuxPrefetchResultMessage:
    """A retryable failure outcome for one LoRA of one job, carrying the download process's failure kind."""
    assert job.id_ is not None
    return HordeAuxPrefetchResultMessage(
        process_id=9000,
        process_launch_identifier=1,
        info="r",
        outcomes=[
            AuxPrefetchOutcome(
                kind=AuxModelKind.LORA,
                name=name,
                is_version=is_version,
                ok=False,
                retryable=True,
                failure_kind=failure_kind,
                detail="download failed",
                requesting_job_ids=[job.id_],
            ),
        ],
    )


class TestBackoffStrikeAccounting:
    """The LoRA download backoff counts CDN incidents, never local disk refusals or repeats inside one window."""

    async def test_disk_full_refusals_never_arm_the_backoff(self) -> None:
        """Five references refused for a full volume inside one window serve their jobs without arming a strike.

        A full volume is a local condition handled by the disk guard. Each job dispatches without the refused file,
        does not spend an inference attempt, and LoRA pops are not withheld by the download backoff.
        """
        tracker = JobTracker()
        jobs = [_job(loras=[_lora(f"{100 + index}", is_version=True)]) for index in range(5)]
        for job in jobs:
            await track_popped_job_async(tracker, job)
        # Anchored to real time, since the tracker compares a skip verdict's expiry against the wall clock.
        real_clock = _Clock()
        real_clock.now = time.time()
        coordinator, _sender, state, clock = _make(tracker, clock=real_clock)
        for job in jobs:
            coordinator.on_job_popped(job)

        for index, job in enumerate(jobs):
            coordinator.on_prefetch_result(
                _failed_lora_message(
                    job,
                    f"{100 + index}",
                    failure_kind=AuxPrefetchFailureKind.DISK_FULL,
                    is_version=True,
                )
            )
            clock.now += 5.0

        assert state.lora_download_backoff.strikes == 0
        assert state.lora_download_backoff.pops_suppressed(clock.now) is False
        for job in jobs:
            assert job.id_ is not None
            assert tracker.are_job_aux_models_prepared(job) is True
            tracked = tracker.get_tracked_job(job.id_)
            assert tracked is not None and tracked.inference_attempts == 0

    async def test_failures_inside_one_open_window_take_one_strike(self) -> None:
        """Two plain failures inside one open window advance the ladder once, and one after it expires advances it."""
        tracker = JobTracker()
        first = _job(loras=[_lora("styleA")])
        second = _job(loras=[_lora("styleB")])
        third = _job(loras=[_lora("styleC")])
        for job in (first, second, third):
            await track_popped_job_async(tracker, job)
        coordinator, _sender, state, clock = _make(tracker)
        for job in (first, second, third):
            coordinator.on_job_popped(job)

        coordinator.on_prefetch_result(
            _failed_lora_message(first, "styleA", failure_kind=AuxPrefetchFailureKind.DOWNLOAD_FAILED)
        )
        assert state.lora_download_backoff.strikes == 1
        clock.now += 5.0
        coordinator.on_prefetch_result(
            _failed_lora_message(second, "styleB", failure_kind=AuxPrefetchFailureKind.DOWNLOAD_FAILED)
        )
        assert state.lora_download_backoff.strikes == 1

        # The first window is over, so the next failure continues the incident one rung up.
        clock.now += 60.0
        assert state.lora_download_backoff.pops_suppressed(clock.now) is False
        coordinator.on_prefetch_result(
            _failed_lora_message(third, "styleC", failure_kind=AuxPrefetchFailureKind.DOWNLOAD_FAILED)
        )
        assert state.lora_download_backoff.strikes == 2


async def test_a_cooled_reference_is_requested_again_while_a_sibling_reference_is_still_in_flight() -> None:
    """A job with one reference downloading and one cooling gets the cooled one requested after its cooldown.

    The request for the downloading reference arms an in-flight deadline, and a job with such a deadline is
    otherwise left alone by the reconcile pass. Without the revisit the cooled reference would not be requested
    again, and the job would wait out its whole deadline with no download running for it.
    """
    tracker = JobTracker()
    job = _job(loras=[_lora("failing"), _lora("slow")])
    await track_popped_job_async(tracker, job)
    coordinator, sender, _state, clock = _make(tracker)
    coordinator.on_job_popped(job)
    assert job.id_ is not None

    coordinator.on_prefetch_result(
        HordeAuxPrefetchResultMessage(
            process_id=9000,
            process_launch_identifier=1,
            info="r",
            outcomes=[
                AuxPrefetchOutcome(
                    kind=AuxModelKind.LORA,
                    name="failing",
                    ok=False,
                    retryable=True,
                    detail="download failed",
                    requesting_job_ids=[job.id_],
                ),
            ],
        ),
    )
    coordinator.reconcile_and_refresh_pins()
    assert [entry.name for entry in sender.calls[-1][0]] == ["slow"]
    deadline_after_first_request = coordinator._deadlines[job.id_]
    calls_while_cooling = len(sender.calls)

    clock.now += 5.0
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == calls_while_cooling, "nothing is sent again while the reference still cools"

    clock.now += 15.0
    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == calls_while_cooling + 1
    assert "failing" in [entry.name for entry in sender.calls[-1][0]]
    assert coordinator._deadlines[job.id_] <= deadline_after_first_request, "the retry does not extend the hold"

    coordinator.reconcile_and_refresh_pins()
    assert len(sender.calls) == calls_while_cooling + 1, "the retry is requested once"


async def test_the_retry_of_a_cooled_reference_keeps_the_deferrals_already_spent() -> None:
    """The request after a cooldown continues the running hold, so it does not restore spent deferrals."""
    tracker = JobTracker()
    job = _job(loras=[_lora("failing"), _lora("slow")])
    await track_popped_job_async(tracker, job)
    in_flight = _InFlightSpy()
    coordinator, sender, _state, clock = _make(tracker, timeout=10.0, in_flight=in_flight)
    coordinator.on_job_popped(job)
    assert job.id_ is not None
    coordinator.on_prefetch_result(
        _failed_lora_message(job, "failing", failure_kind=AuxPrefetchFailureKind.DOWNLOAD_FAILED)
    )
    coordinator.reconcile_and_refresh_pins()

    in_flight.map = {"slow": (10, 100)}
    clock.now += 10.0
    coordinator.scan_deadlines()
    assert coordinator._deferrals.get(job.id_) == 1

    in_flight.map = {"slow": (20, 100)}
    clock.now += 6.0
    calls_before_retry = len(sender.calls)
    coordinator.reconcile_and_refresh_pins()

    assert len(sender.calls) == calls_before_retry + 1
    assert coordinator._deferrals.get(job.id_) == 1


async def test_a_marked_job_whose_cooled_reference_was_skipped_is_prepared_and_its_hold_is_dropped() -> None:
    """A skip recorded for the cooled reference by another job leaves nothing outstanding once the other lands."""
    tracker = JobTracker()
    job = _job(loras=[_lora("failing"), _lora("slow")])
    await track_popped_job_async(tracker, job)
    coordinator, _sender, _state, clock = _make(tracker)
    coordinator.on_job_popped(job)
    assert job.id_ is not None
    coordinator.on_prefetch_result(
        _failed_lora_message(job, "failing", failure_kind=AuxPrefetchFailureKind.DOWNLOAD_FAILED)
    )
    coordinator.reconcile_and_refresh_pins()
    tracker.record_aux_present(job.id_, "slow", is_version=False, is_ti=False)
    tracker.mark_aux_skipped("failing", is_version=False, is_ti=False)

    clock.now += 16.0
    coordinator.reconcile_and_refresh_pins()

    assert tracker.are_job_aux_models_prepared(job) is True
    assert job.id_ not in coordinator._deadlines
    assert job.id_ not in coordinator._partly_cooling_jobs
