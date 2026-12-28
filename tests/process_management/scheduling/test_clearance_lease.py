"""Unit tests for the per-process GPU denoise clearance lease: proxy protocol and controller truth table."""

from __future__ import annotations

import math
import multiprocessing
import os
import pickle
import sys
import uuid
from collections.abc import Callable
from multiprocessing.context import set_spawning_popen
from multiprocessing.reduction import ForkingPickler
from multiprocessing.sharedctypes import Synchronized
from types import SimpleNamespace

import pytest
from hordelib.metrics import JobPhaseMetrics, ModelLoadEvent

from horde_worker_regen.process_management.ipc.messages import SamplingWindow
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessState
from horde_worker_regen.process_management.lifecycle.process_info import HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    ActiveSampler,
    ClearanceController,
    ClearanceInputs,
    ClearanceLeaseProxy,
    ClearancePlan,
    ClearanceWaiter,
    GrantState,
    TailOverlapDenialReason,
    decide_clearances,
    format_tail_overlap_tally,
)
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler
from horde_worker_regen.process_management.workers.inference_process import HordeInferenceProcess
from tests.process_management.conftest import make_mock_process_info, make_testable_process_manager

_MARGIN_MB = 3072.0
_PAD_SECONDS = 1.0
_LOAD_SECONDS = 4.0
"""The measured incoming weight-upload cost the tests size the handoff window from: with the pad, a sampler
with 5.0s or less left is inside the window and one with more is outside it."""


class _FakeSemaphore:
    """A counting semaphore mirroring the multiprocessing primitive's ``acquire(block, timeout)``/``release``.

    An optional ``bound`` reproduces the bounded clearance semaphore: a release past the bound raises
    ``ValueError``, exactly as the production ``BoundedSemaphore`` does, so the controller's double-clear
    absorption is exercised as it runs in the worker.
    """

    def __init__(self, value: int = 0, *, bound: int | None = None) -> None:
        self._value = value
        self._bound = bound

    def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
        if self._value > 0:
            self._value -= 1
            return True
        return False

    def release(self) -> None:
        if self._bound is not None and self._value >= self._bound:
            raise ValueError("released too many times")
        self._value += 1

    @property
    def value(self) -> int:
        return self._value


def _held_empty_clearance() -> _FakeSemaphore:
    """A bounded clearance semaphore the parent has already emptied (its single permit acquired)."""
    return _FakeSemaphore(0, bound=1)


class TestProxyProtocol:
    """The child-side proxy grants once per job, passes later samples through, and signals completion."""

    def test_acquire_consumes_grant_once_and_passes_through_same_job(self) -> None:
        """A granted first sample acquires; the second sample of the same job passes through without blocking."""
        clearance = _FakeSemaphore(1, bound=1)  # the parent has granted (permit present)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        proxy.begin_job()

        assert proxy.acquire(True, 5.0) is True
        assert clearance.value == 0  # the grant was consumed
        # Second sample of the same job: pass-through, no further permit needed.
        assert proxy.acquire(True, 5.0) is True
        assert clearance.value == 0

    def test_begin_job_resets_so_next_job_waits_for_its_own_grant(self) -> None:
        """After a job consumes its grant, a fresh job blocks again until the parent clears it."""
        clearance = _FakeSemaphore(1, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        proxy.begin_job()
        assert proxy.acquire(True, 5.0) is True  # first job consumes the grant

        proxy.begin_job()  # next job
        # No permit available now, so the next job's first acquire cannot pass through.
        assert proxy.acquire(True, 0.0) is False

    def test_timeout_returns_false_but_still_consumes_grant(self) -> None:
        """A timed-out acquire degrades to unpriced sampling; later samples of that job must not block again."""
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore())
        proxy.begin_job()
        assert proxy.acquire(True, 0.0) is False  # no grant: times out
        # The job now samples unpriced; its second sample passes through rather than paying the timeout again.
        assert proxy.acquire(True, 0.0) is True

    def test_release_signals_done_without_touching_clearance(self) -> None:
        """Release signals the parent through ``done`` and never returns a clearance permit to the child."""
        clearance = _held_empty_clearance()
        done = _FakeSemaphore()
        proxy = ClearanceLeaseProxy(clearance=clearance, done=done)
        proxy.release()
        assert done.value == 1
        assert clearance.value == 0  # release never grants a clearance permit


class _TimeoutRecordingSemaphore(_FakeSemaphore):
    """A fake clearance semaphore that also records the timeout each blocking acquire was given."""

    def __init__(self, value: int = 0, *, bound: int | None = None) -> None:
        super().__init__(value, bound=bound)
        self.blocking_timeouts: list[float | None] = []

    def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
        if block:
            self.blocking_timeouts.append(timeout)
        return super().acquire(block, timeout)


class TestProxyWaitEntryCallback:
    """The child's wait-entry callback runs once per job, on the first acquire of either permit, before the probe.

    hordelib releases the text encoder just before that acquire, so the child's report there is the job's
    encode boundary. The parent books a granted job's sampling charge against it, so the report has to arrive
    whether the acquire waits or a grant is ready.
    """

    def test_the_callback_runs_before_a_blocking_wait(self) -> None:
        """With no permit waiting, the callback runs and the acquire still waits for the grant."""
        clearance = _TimeoutRecordingSemaphore(0, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        calls: list[int] = []
        proxy.set_wait_entry_callback(lambda: calls.append(clearance.value))
        proxy.begin_job()

        assert proxy.acquire(True, 5.0) is False
        assert calls == [0]
        assert len(clearance.blocking_timeouts) == 1, "the acquire must still block after the callback"

    def test_a_waiting_grant_still_sends_the_report_and_returns_at_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A permit released before the acquire is taken at once, and the boundary report is sent before it.

        The report is sent while the permit is still available, so it goes out before the probe. Without it a
        child granted early would be booked as still encoding for the whole job.
        """
        import horde_worker_regen.process_management.scheduling.clearance_lease as clearance_lease_module

        now = [100.0]
        monkeypatch.setattr(clearance_lease_module.time, "monotonic", lambda: now[0])
        clearance = _ClockedSemaphore(now)
        clearance.release()
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        calls: list[int] = []
        proxy.set_wait_entry_callback(lambda: calls.append(clearance.value))
        proxy.begin_job()

        assert proxy.acquire(True, 5.0) is True
        assert calls == [1], "the report goes out before the waiting permit is taken"
        assert clearance.value == 0
        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == pytest.approx(0.0)
        assert lease_wait.timed_out is False

    def test_a_stage_then_sample_job_sends_one_report(self) -> None:
        """Under two-phase clearance the stage acquire sends the report, and the sample acquire does not resend it."""
        stage = _TimeoutRecordingSemaphore(1, bound=1)
        clearance = _TimeoutRecordingSemaphore(1, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore(), stage=stage)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        calls: list[str] = []
        proxy.set_wait_entry_callback(lambda: calls.append("boundary"))
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is True
        assert proxy.acquire(True, 5.0) is True
        assert proxy.acquire(True, 5.0) is True

        assert calls == ["boundary"]

    def test_a_second_job_on_the_same_lease_sends_a_new_report(self) -> None:
        """Each job sends a boundary report, whichever permit its first acquire takes."""
        stage = _TimeoutRecordingSemaphore(1, bound=1)
        clearance = _TimeoutRecordingSemaphore(1, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore(), stage=stage)
        calls: list[None] = []
        proxy.set_wait_entry_callback(lambda: calls.append(None))
        proxy.begin_job()
        assert proxy.acquire(True, 5.0) is True

        proxy.begin_job()
        clearance.release()
        assert proxy.acquire(True, 5.0) is True

        assert len(calls) == 2

    def test_a_timed_out_acquire_sends_the_report_and_marks_the_wait_timed_out(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A child that waits out the timeout still sends the boundary report first, and samples unpriced."""
        import horde_worker_regen.process_management.scheduling.clearance_lease as clearance_lease_module

        now = [100.0]
        monkeypatch.setattr(clearance_lease_module.time, "monotonic", lambda: now[0])
        proxy = ClearanceLeaseProxy(clearance=_ClockedSemaphore(now), done=_FakeSemaphore())
        calls: list[None] = []
        proxy.set_wait_entry_callback(lambda: calls.append(None))
        proxy.begin_job()

        assert proxy.acquire(True, 60.0) is False

        assert len(calls) == 1
        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == pytest.approx(60.0)
        assert lease_wait.timed_out is True

    def test_a_later_sample_of_the_same_job_runs_no_callback(self) -> None:
        """One report per job: the pass-through acquire of a second sample calls nothing."""
        proxy = ClearanceLeaseProxy(clearance=_TimeoutRecordingSemaphore(0, bound=1), done=_FakeSemaphore())
        calls: list[None] = []
        proxy.set_wait_entry_callback(lambda: calls.append(None))
        proxy.begin_job()

        proxy.acquire(True, 0.0)
        proxy.acquire(True, 0.0)

        assert len(calls) == 1
        proxy.begin_job()
        proxy.acquire(True, 0.0)
        assert len(calls) == 2, "the next job's wait reports again"

    def test_a_raising_callback_does_not_stop_the_acquire(self) -> None:
        """A failed report is logged; the child still takes its grant."""
        clearance = _TimeoutRecordingSemaphore(0, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())

        def grant_then_fail() -> None:
            clearance.release()  # the parent grants while the child reports
            raise RuntimeError("report failed")

        proxy.set_wait_entry_callback(grant_then_fail)
        proxy.begin_job()

        assert proxy.acquire(True, 5.0) is True
        assert clearance.value == 0

    def test_the_callback_does_not_extend_the_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Time the callback spends comes out of the wait, so the child's total wait is the timeout it was given."""
        import horde_worker_regen.process_management.scheduling.clearance_lease as clearance_lease_module

        now = [100.0]
        monkeypatch.setattr(clearance_lease_module.time, "monotonic", lambda: now[0])
        clearance = _TimeoutRecordingSemaphore(0, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())

        def slow_report() -> None:
            now[0] += 3.0

        proxy.set_wait_entry_callback(slow_report)
        proxy.begin_job()
        proxy.acquire(True, 5.0)

        assert clearance.blocking_timeouts == [pytest.approx(2.0)]

    def test_a_granted_wait_still_carries_the_cleared_figure(self) -> None:
        """The figure is read on the acquire that obtained the permit, with or without the callback."""
        clearance = _TimeoutRecordingSemaphore(0, bound=1)
        figure = _shared_figure()
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore(), cleared_device_free=figure)
        proxy.begin_job()
        proxy.set_wait_entry_callback(lambda: proxy._parent_grant(device_free_mb=6144.0))

        assert proxy.acquire(True, 5.0) is True
        assert proxy.take_cleared_device_free_mb() == 6144.0
        assert proxy.take_cleared_device_free_mb() is None

    def test_a_fresh_proxy_carries_no_callback_in_its_state(self) -> None:
        """The callback is child-local: a proxy as the parent builds and pickles it has none in its state."""
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore())

        assert "_wait_entry_callback" not in vars(proxy)
        assert proxy._wait_entry_callback is None

    def test_the_stage_acquire_runs_the_callback_before_a_blocking_wait(self) -> None:
        """Under two-phase clearance the child first waits on its stage, so the report is sent there.

        Left on the sample acquire alone, the parent prices the stage on a reading from before the child staged.
        """
        stage = _TimeoutRecordingSemaphore(0, bound=1)
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore(), stage=stage)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        calls: list[int] = []
        proxy.set_wait_entry_callback(lambda: calls.append(stage.value))
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is False
        assert calls == [0]
        assert len(stage.blocking_timeouts) == 1, "the stage acquire must still block after the callback"


class TestProxyStageReleaseCallback:
    """The child's stage-release callback runs when hordelib releases the stage lease after the weight upload.

    The parent nets a staged job's sample charge by the slot's last memory report. A report sent at the release
    shows the uploaded weights at once. Without it the parent charges the job for weights that the device-free
    reading already includes, until the periodic report arrives.
    """

    def test_the_stage_release_runs_the_callback(self) -> None:
        """A release after a granted stage acquire runs the callback once."""
        stage = _TimeoutRecordingSemaphore(1, bound=1)
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore(), stage=stage)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        calls: list[str] = []
        proxy.set_stage_release_callback(lambda: calls.append("uploaded"))
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is True
        assert calls == []
        stage_lease.release()

        assert calls == ["uploaded"]

    def test_a_later_sample_call_of_the_job_sends_no_second_report(self) -> None:
        """A second stage acquire of the job passes through with nothing uploaded, so its release does not report."""
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            stage=_TimeoutRecordingSemaphore(1, bound=1),
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        calls: list[str] = []
        proxy.set_stage_release_callback(lambda: calls.append("uploaded"))
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()
        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()

        assert calls == ["uploaded"]

    def test_the_next_job_reports_its_own_upload(self) -> None:
        """Each job with a granted stage acquire sends one report at its release."""
        stage = _TimeoutRecordingSemaphore(1, bound=1)
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore(), stage=stage)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        calls: list[str] = []
        proxy.set_stage_release_callback(lambda: calls.append("uploaded"))

        proxy.begin_job()
        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()
        stage.release()
        proxy.begin_job()
        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()

        assert calls == ["uploaded", "uploaded"]

    def test_a_release_after_a_timed_out_stage_acquire_sends_no_report(self) -> None:
        """A stage acquire that got no permit uploaded nothing, so a release after it does not report."""
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            stage=_TimeoutRecordingSemaphore(0, bound=1),
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        calls: list[str] = []
        proxy.set_stage_release_callback(lambda: calls.append("uploaded"))
        proxy.begin_job()

        assert stage_lease.acquire(True, 0.0) is False
        stage_lease.release()

        assert calls == []

    def test_the_stage_release_does_not_signal_the_sampling_window(self) -> None:
        """The release reports and does not release ``done``, which only a sampling window's end may do."""
        done = _FakeSemaphore()
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=done,
            stage=_TimeoutRecordingSemaphore(1, bound=1),
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.set_stage_release_callback(lambda: None)
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()

        assert done.value == 0

    def test_a_failing_callback_does_not_reach_the_release(self) -> None:
        """A report that raises is logged, and the release returns so the child goes on to its sample acquire."""
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            stage=_TimeoutRecordingSemaphore(1, bound=1),
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None

        def fail() -> None:
            raise RuntimeError("report failed")

        proxy.set_stage_release_callback(fail)
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()

    def test_a_release_without_a_callback_does_nothing(self) -> None:
        """A proxy with no callback registered releases the stage lease as before."""
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            stage=_TimeoutRecordingSemaphore(1, bound=1),
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()

        assert stage_lease.acquire(True, 5.0) is True
        stage_lease.release()

        assert "_stage_release_callback" not in vars(proxy)
        assert proxy._stage_release_callback is None


class TestHordelibReleasesTheEncoderBeforeTheBoundaryReport:
    """hordelib's sampling hook releases the text encoder before the first acquire on the worker's proxy.

    The parent books a granted job against the boundary report as a reading without the encoder, which holds only
    while the release comes first. The hook's helpers are replaced, so the order is read without ComfyUI.
    """

    @pytest.fixture
    def hook_events(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Replace the hook's device-touching helpers with ones that record the order they run in."""
        from hordelib.execution import sampling_lease as hordelib_sampling_lease

        events: list[str] = []
        monkeypatch.setattr(hordelib_sampling_lease, "_prefetch_sampling_model_weights", lambda _guider: None)
        monkeypatch.setattr(
            hordelib_sampling_lease,
            "_release_text_encoders_before_wait",
            lambda _guider: events.append("encoder released"),
        )
        monkeypatch.setattr(hordelib_sampling_lease, "_rebase_clamp_on_grant", lambda _lease: None)
        monkeypatch.setattr(hordelib_sampling_lease, "_take_sampling_reserve_on_grant", lambda _lease: None)
        monkeypatch.setattr(hordelib_sampling_lease, "_acquire_timeout_seconds", 0.0)
        return events

    @staticmethod
    def _run_hook(events: list[str]) -> None:
        from hordelib.execution import sampling_lease as hordelib_sampling_lease

        hordelib_sampling_lease._sample_under_lease(
            SimpleNamespace(),
            lambda _guider, *_args, **_kwargs: events.append("sampled"),
            (),
            {},
        )

    def test_the_encoder_release_precedes_the_boundary_report_on_the_sample_lease(
        self,
        hook_events: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With a grant already waiting, the release still runs before the report and the report before the sample."""
        from hordelib.execution import sampling_lease as hordelib_sampling_lease

        clearance = _FakeSemaphore(1, bound=1)
        proxy = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        proxy.set_wait_entry_callback(lambda: hook_events.append("boundary reported"))
        proxy.begin_job()
        monkeypatch.setattr(hordelib_sampling_lease, "_sampling_lease", proxy)
        monkeypatch.setattr(hordelib_sampling_lease, "_stage_lease", None)

        self._run_hook(hook_events)

        assert hook_events == ["encoder released", "boundary reported", "sampled"]

    def test_the_encoder_release_precedes_the_boundary_report_on_the_stage_lease(
        self,
        hook_events: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Under two-phase clearance the stage acquire comes first and sends the one report of the job."""
        from hordelib.execution import sampling_lease as hordelib_sampling_lease

        proxy = ClearanceLeaseProxy(
            clearance=_FakeSemaphore(1, bound=1),
            done=_FakeSemaphore(),
            stage=_FakeSemaphore(0, bound=1),
        )
        proxy.set_wait_entry_callback(lambda: hook_events.append("boundary reported"))
        proxy.begin_job()
        monkeypatch.setattr(hordelib_sampling_lease, "_sampling_lease", proxy)
        monkeypatch.setattr(hordelib_sampling_lease, "_stage_lease", proxy.stage_lease)

        self._run_hook(hook_events)

        assert hook_events == ["encoder released", "boundary reported", "sampled"]


class _ClockedSemaphore(_FakeSemaphore):
    """A fake permit whose blocking acquire advances a fake monotonic clock by the time the child waits.

    With ``grant_after`` set, the wait ends with a grant after that many seconds; otherwise the acquire waits its
    whole timeout and returns without a permit.
    """

    def __init__(self, clock: list[float], *, grant_after: float | None = None) -> None:
        super().__init__(0, bound=1)
        self._clock = clock
        self._grant_after = grant_after

    def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
        if not block or self.value > 0:
            return super().acquire(block, timeout)
        if self._grant_after is not None:
            self._clock[0] += self._grant_after
            return True
        self._clock[0] += timeout or 0.0
        return False


class TestProxyLeaseWait:
    """The proxy measures how long each job blocked on its permits, and whether it sampled without a grant.

    The assessment grades on this wait, so a job that waited out the clearance timeout is told apart from one
    whose first step came late for another reason, such as a cold model load.
    """

    @pytest.fixture
    def clock(self, monkeypatch: pytest.MonkeyPatch) -> list[float]:
        """Replace the lease module's monotonic clock with one the fake permits advance."""
        import horde_worker_regen.process_management.scheduling.clearance_lease as clearance_lease_module

        now = [100.0]
        monkeypatch.setattr(clearance_lease_module.time, "monotonic", lambda: now[0])
        return now

    @pytest.mark.parametrize("with_callback", [False, True])
    def test_a_granted_wait_reports_its_seconds(self, clock: list[float], with_callback: bool) -> None:
        """A child cleared after a 7 s wait reports 7 s and no timeout, with or without the wait-entry callback."""
        proxy = ClearanceLeaseProxy(clearance=_ClockedSemaphore(clock, grant_after=7.0), done=_FakeSemaphore())
        if with_callback:
            proxy.set_wait_entry_callback(lambda: None)
        proxy.begin_job()

        assert proxy.acquire(True, 60.0) is True
        assert proxy.acquire(True, 60.0) is True, "a later sample passes through"

        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == pytest.approx(7.0)
        assert lease_wait.timed_out is False

    def test_a_timed_out_wait_reports_the_timeout_and_the_flag(self, clock: list[float]) -> None:
        """A child that waits out the timeout samples without a grant, and the record says so."""
        proxy = ClearanceLeaseProxy(clearance=_ClockedSemaphore(clock), done=_FakeSemaphore())
        proxy.begin_job()

        assert proxy.acquire(True, 60.0) is False

        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == pytest.approx(60.0)
        assert lease_wait.timed_out is True

    def test_stage_and_sample_waits_add_up(self, clock: list[float]) -> None:
        """Under two-phase clearance a job waits on its stage permit and then its sample permit."""
        proxy = ClearanceLeaseProxy(
            clearance=_ClockedSemaphore(clock, grant_after=4.0),
            done=_FakeSemaphore(),
            stage=_ClockedSemaphore(clock, grant_after=3.0),
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()

        assert stage_lease.acquire(True, 60.0) is True
        assert proxy.acquire(True, 60.0) is True

        assert proxy.take_job_lease_wait().seconds == pytest.approx(7.0)

    def test_a_timed_out_stage_wait_sets_the_flag(self, clock: list[float]) -> None:
        """The stage permit's timeout lets the child load unpriced, so it counts as a timeout too."""
        proxy = ClearanceLeaseProxy(
            clearance=_ClockedSemaphore(clock, grant_after=1.0), done=_FakeSemaphore(), stage=_ClockedSemaphore(clock)
        )
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()

        assert stage_lease.acquire(True, 60.0) is False
        assert proxy.acquire(True, 60.0) is True

        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == pytest.approx(61.0)
        assert lease_wait.timed_out is True

    def test_a_waiting_grant_reports_no_wait(self, clock: list[float]) -> None:
        """A permit released before the acquire is taken at once."""
        proxy = ClearanceLeaseProxy(clearance=_FakeSemaphore(1, bound=1), done=_FakeSemaphore())
        proxy.begin_job()

        assert proxy.acquire(True, 60.0) is True

        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == 0.0
        assert lease_wait.timed_out is False

    def test_a_non_blocking_miss_is_not_a_timeout(self, clock: list[float]) -> None:
        """Only a blocking acquire that returns without a permit sampled unpriced."""
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore())
        proxy.begin_job()

        assert proxy.acquire(False) is False

        assert proxy.take_job_lease_wait().timed_out is False

    def test_take_and_job_start_reset_the_wait(self, clock: list[float]) -> None:
        """The wait is read once, and a job never inherits the previous job's wait."""
        proxy = ClearanceLeaseProxy(clearance=_ClockedSemaphore(clock), done=_FakeSemaphore())
        proxy.begin_job()
        proxy.acquire(True, 60.0)

        assert proxy.take_job_lease_wait().timed_out is True
        assert proxy.take_job_lease_wait().seconds == 0.0

        proxy.begin_job()
        proxy.acquire(True, 60.0)
        proxy.begin_job()

        lease_wait = proxy.take_job_lease_wait()
        assert lease_wait.seconds == 0.0
        assert lease_wait.timed_out is False


def _inputs(
    *,
    staged: tuple[ClearanceWaiter, ...] = (),
    active: tuple[ActiveSampler, ...] = (),
    device_free_mb: float | None = 20000.0,
    reserve_mb: float = 2048.0,
    paging: bool = False,
    load_seconds: float | None = _LOAD_SECONDS,
    device_wide: bool = True,
    measured_at: float | None = None,
) -> ClearanceInputs:
    return ClearanceInputs(
        staged_waiters=staged,
        active_grants=active,
        device_free_mb=device_free_mb,
        device_free_measured_at=measured_at,
        device_free_is_device_wide=device_wide,
        vram_reserve_mb=reserve_mb,
        paging_active=paging,
        incoming_load_seconds=load_seconds,
    )


def _tailing(
    *,
    job_id: str = "job-a",
    remaining: float | None = 2.0,
    progress: float = 0.9,
    process_id: int = 1,
) -> ActiveSampler:
    """An active sampler whose estimated remaining time places it inside the handoff window by default."""
    return ActiveSampler(
        process_id=process_id,
        job_id=job_id,
        progress_fraction=progress,
        remaining_sampling_seconds=remaining,
    )


def _decide(
    inputs: ClearanceInputs,
    *,
    slot_cap: int = 1,
    held: int | None = None,
    tail: bool = True,
    cleared: frozenset[str] = frozenset(),
) -> ClearancePlan:
    # The controller's authoritative held count is the number of active grants unless overridden (a cleared
    # child not yet sampling would raise it above len(active_grants), which some tests exercise explicitly).
    held_grant_count = len(inputs.active_grants) if held is None else held
    return decide_clearances(
        inputs,
        slot_cap=slot_cap,
        held_grant_count=held_grant_count,
        tail_overlap_enabled=tail,
        tail_overlap_pad_seconds=_PAD_SECONDS,
        tail_overlap_margin_mb=_MARGIN_MB,
        already_tail_cleared_job_ids=cleared,
    )


class TestDecideClearances:
    """The pure decision respects the slot cap, head-of-queue order, and the one-per-outgoing tail bonus."""

    def test_free_slot_clears_best_staged_waiter(self) -> None:
        """With a free steady slot and queued waiters, the head-priority waiter is chosen."""
        staged = (ClearanceWaiter(process_id=3, priority=2), ClearanceWaiter(process_id=2, priority=1))
        plan = _decide(_inputs(staged=staged), slot_cap=1)
        assert plan.clear_process_ids == (2,)

    def test_slot_cap_limits_concurrent_grants(self) -> None:
        """A full slot cap (all slots granted) clears no one until a grant retires."""
        active = (ActiveSampler(process_id=1, job_id="job-a", progress_fraction=0.2),)
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(_inputs(staged=staged, active=active), slot_cap=1, tail=False)
        assert plan.clear_process_ids == ()

    def test_higher_cap_fills_multiple_slots_in_priority_order(self) -> None:
        """A cap above one fills several slots, still head-first."""
        staged = (
            ClearanceWaiter(process_id=5, priority=3),
            ClearanceWaiter(process_id=4, priority=1),
            ClearanceWaiter(process_id=6, priority=2),
        )
        plan = _decide(_inputs(staged=staged), slot_cap=2, tail=False)
        assert plan.clear_process_ids == (4, 6)

    def test_tail_overlap_grants_one_extra_when_outgoing_is_tailing(self) -> None:
        """A full cap plus a tailing sampler and room clears exactly one extra waiter, bound to the outgoing job."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(_inputs(staged=staged, active=(_tailing(),)), slot_cap=1, tail=True)
        assert plan.clear_process_ids == (2,)
        assert plan.tail_cleared_for_job_id == "job-a"
        assert plan.tail_denial is None

    def test_tail_overlap_suppressed_for_already_cleared_outgoing_job(self) -> None:
        """A tail bonus fires once per outgoing sampler: a second tick for the same job clears no extra."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(
            _inputs(staged=staged, active=(_tailing(),)),
            slot_cap=1,
            tail=True,
            cleared=frozenset({"job-a"}),
        )
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.ALREADY_GRANTED

    def test_tail_overlap_disabled_never_grants_extra(self) -> None:
        """With tail overlap off, a full cap admits no handoff grant however advanced the sampler."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(_inputs(staged=staged, active=(_tailing(remaining=0.1),)), slot_cap=1, tail=False)
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is None  # the gate never applied, so nothing refused it

    def test_tail_overlap_held_under_paging(self) -> None:
        """Under WDDM paging the measured free is untrustworthy, so no early clear."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(_inputs(staged=staged, active=(_tailing(),), paging=True), slot_cap=1, tail=True)
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.PAGING_ACTIVE

    def test_tail_overlap_held_below_margin(self) -> None:
        """Measured free net of the reserve below the margin withholds the handoff grant."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        # reserve 2048 + margin 3072 = 5120 required; 5000 is short.
        plan = _decide(
            _inputs(staged=staged, active=(_tailing(),), device_free_mb=5000.0),
            slot_cap=1,
            tail=True,
        )
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.HEADROOM_SHORT
        assert plan.tail_denial.headroom_shortfall_mb == 120.0

    def test_tail_overlap_held_on_a_reading_that_is_not_device_wide(self) -> None:
        """Ample free from a process-local or host-memory reading grants no handoff, as a short one does not."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(
            _inputs(staged=staged, active=(_tailing(),), device_free_mb=20000.0, device_wide=False),
            slot_cap=1,
            tail=True,
        )
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.HEADROOM_SHORT

    def test_tail_overlap_denied_when_no_waiter_is_staged(self) -> None:
        """With nobody staged there is no handoff to make; the denial names the missing waiter."""
        plan = _decide(_inputs(active=(_tailing(),)), slot_cap=1, tail=True)
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.NO_STAGED_WAITER

    def test_tail_overlap_denied_when_the_bonus_slot_is_unused(self) -> None:
        """A steady slot already covers the only staged waiter, so the opened handoff slot goes unused."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        plan = _decide(_inputs(staged=staged, active=(_tailing(),)), slot_cap=2, tail=True)
        assert plan.clear_process_ids == (2,)
        assert plan.tail_cleared_for_job_id is None
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.BONUS_SLOT_UNUSED


class TestTailOverlapTimeTrigger:
    """The handoff fires on the outgoing sampler's remaining *time*, not on a fraction of its step count."""

    def test_fires_as_soon_as_remaining_time_fits_the_load_estimate(self) -> None:
        """A short-remaining sampler opens the window even at a modest progress fraction (a fast job)."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        # A 6-second job barely past halfway has under 5s left, so the incoming load fits inside its tail.
        active = (_tailing(remaining=4.9, progress=0.55),)
        plan = _decide(_inputs(staged=staged, active=active), slot_cap=1, tail=True)
        assert plan.clear_process_ids == (2,)
        assert plan.tail_cleared_for_job_id == "job-a"

    def test_slow_job_is_denied_until_its_tail(self) -> None:
        """A deep-but-slow sampler with more time left than the window is refused, and says by how much."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        active = (_tailing(remaining=20.0, progress=0.85),)
        plan = _decide(_inputs(staged=staged, active=active), slot_cap=1, tail=True)
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.REMAINING_ABOVE_WINDOW
        assert plan.tail_denial.remaining_seconds == 20.0
        assert plan.tail_denial.load_estimate_seconds == _LOAD_SECONDS

    def test_unknown_rate_never_fires_and_is_reported(self) -> None:
        """A sampler too early for a trusted rate is refused as progress-unknown however deep it reads."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        active = (_tailing(remaining=None, progress=0.95),)
        plan = _decide(_inputs(staged=staged, active=active), slot_cap=1, tail=True)
        assert plan.clear_process_ids == ()
        assert plan.tail_denial is not None
        assert plan.tail_denial.reason is TailOverlapDenialReason.PROGRESS_UNKNOWN
        assert plan.tail_denial.progress_fraction == 0.95

    def test_window_falls_back_to_the_default_load_estimate(self) -> None:
        """With no measured upload cost the window is sized from the conservative module default."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        # The default estimate is longer than the measured one used elsewhere here, so 6.5s now fits.
        active = (_tailing(remaining=6.5),)
        plan = _decide(_inputs(staged=staged, active=active, load_seconds=None), slot_cap=1, tail=True)
        assert plan.clear_process_ids == (2,)
        assert plan.tail_denial is None

    def test_soonest_finishing_sampler_owns_the_handoff(self) -> None:
        """With several samplers in flight the window is sized against the one about to free a slot."""
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        active = (
            _tailing(job_id="job-slow", remaining=30.0, progress=0.95, process_id=1),
            _tailing(job_id="job-fast", remaining=1.0, progress=0.4, process_id=3),
        )
        plan = _decide(_inputs(staged=staged, active=active), slot_cap=2, held=2, tail=True)
        assert plan.tail_cleared_for_job_id == "job-fast"


class _StubProxy(ClearanceLeaseProxy):
    """A proxy backed by fake semaphores, so the controller drives real grant/done edges under test."""

    def __init__(
        self,
        *,
        cleared_device_free: Synchronized[float] | None = None,
        with_stage: bool = False,
        staged_device_free: Synchronized[float] | None = None,
        cleared_device_free_at: Synchronized[float] | None = None,
        staged_device_free_at: Synchronized[float] | None = None,
    ) -> None:
        super().__init__(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            cleared_device_free=cleared_device_free,
            stage=_held_empty_clearance() if with_stage else None,
            staged_device_free=staged_device_free,
            cleared_device_free_at=cleared_device_free_at,
            staged_device_free_at=staged_device_free_at,
        )

    @property
    def clearance_value(self) -> int:
        return self._clearance.value  # type: ignore[attr-defined]

    @property
    def stage_value(self) -> int:
        return self._stage.value  # type: ignore[union-attr]

    def child_signal_done(self) -> None:
        self._done.release()  # type: ignore[attr-defined]


def _controller(
    *,
    slot_cap: int = 1,
    tail: bool = True,
    clock: Callable[[], float] | None = None,
) -> ClearanceController:
    return ClearanceController(
        device_index=0,
        slot_cap=slot_cap,
        tail_overlap=tail,
        tail_overlap_pad_seconds=_PAD_SECONDS,
        tail_overlap_margin_mb=_MARGIN_MB,
        clock=clock,
    )


def _always_admit(_process_id: int) -> bool:
    return True


def _never_admit(_process_id: int) -> bool:
    return False


class TestControllerClearing:
    """The controller grants clearance at the semaphore edge, guarding double clears and honouring admission."""

    def test_clear_releases_permit_and_marks_cleared(self) -> None:
        """A chosen, admitted waiter has its clearance permit released and its state advanced to CLEARED."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = (ClearanceWaiter(process_id=2, priority=1),)

        result = controller.step(_inputs(staged=staged), admit_fn=_always_admit)

        assert result.cleared_process_ids == (2,)
        assert controller.grant_state(2) is GrantState.CLEARED
        assert proxy.clearance_value == 1  # the child can now acquire its window
        assert controller.held_grant_count == 1

    def test_live_cap_below_the_slot_cap_limits_new_grants(self) -> None:
        """A lowered live concurrent-inference cap bounds new grants without a drained resize."""
        live_cap = [2]
        controller = ClearanceController(device_index=0, slot_cap=2, tail_overlap=False, live_cap=lambda: live_cap[0])
        for process_id in (2, 3):
            controller.register(process_id, _StubProxy())
        staged = (ClearanceWaiter(process_id=2, priority=1), ClearanceWaiter(process_id=3, priority=2))

        live_cap[0] = 1
        result = controller.step(_inputs(staged=staged), admit_fn=_always_admit)

        assert result.cleared_process_ids == (2,)
        assert controller.effective_slot_cap == 1
        live_cap[0] = 2
        assert controller.effective_slot_cap == 2

    def test_admission_denied_holds_the_waiter(self) -> None:
        """A waiter whose full-price admission does not fit is held, not cleared: its slot is a reported hold."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = (ClearanceWaiter(process_id=2, priority=1),)

        result = controller.step(_inputs(staged=staged), admit_fn=_never_admit)

        assert result.cleared_process_ids == ()
        assert result.held_process_ids == (2,)
        assert controller.grant_state(2) is GrantState.IDLE
        assert proxy.clearance_value == 0  # no grant issued

    def test_already_cleared_waiter_is_not_cleared_again(self) -> None:
        """A child already holding a grant is never double-cleared, even if it reappears as a staged waiter."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        controller.step(_inputs(staged=staged), admit_fn=_always_admit)  # first clear
        assert proxy.clearance_value == 1

        # A second tick with the same waiter still listed must not release a second permit.
        controller.step(_inputs(staged=staged), admit_fn=_always_admit)
        assert proxy.clearance_value == 1

    def test_sampling_onset_advances_cleared_to_sampling(self) -> None:
        """Once the cleared child reports denoise progress it is accounted as sampling (still one held slot)."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = (ClearanceWaiter(process_id=2, priority=1),)
        controller.step(_inputs(staged=staged), admit_fn=_always_admit)

        active = (ActiveSampler(process_id=2, job_id="job-x", progress_fraction=0.1),)
        controller.step(_inputs(active=active), admit_fn=_always_admit)
        assert controller.grant_state(2) is GrantState.SAMPLING
        assert controller.held_grant_count == 1

    def test_grant_retires_when_the_child_leaves_the_snapshot(self) -> None:
        """A child that finishes its job and leaves the staged/sampling snapshot frees its slot to idle.

        Retirement is job-correlated from the process snapshot, not from counting done permits: a done permit
        posted here is drained-and-discarded and never drives retirement.
        """
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=2, priority=1, job_id="job-x"),)),
            admit_fn=_always_admit,
        )
        assert controller.grant_state(2) is GrantState.CLEARED

        proxy.child_signal_done()  # a leftover done permit must not be what retires the grant
        controller.step(_inputs(), admit_fn=_always_admit)  # process 2 has left the snapshot
        assert controller.grant_state(2) is GrantState.IDLE
        assert controller.held_grant_count == 0

    def test_retiring_an_unconsumed_grant_takes_its_permit_back(self) -> None:
        """A job-1 permit never consumed is gone after its grant retires, and job 2 is granted afresh."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=2, priority=1, job_id="job-1"),)),
            admit_fn=_always_admit,
        )
        assert proxy.clearance_value == 1  # job 1 never reaches its sample call

        controller.step(_inputs(), admit_fn=_always_admit)  # job 1 finished: its grant retires
        assert controller.grant_state(2) is GrantState.IDLE
        assert proxy.clearance_value == 0, "the retired grant's permit must not wait for the next job"

        proxy.begin_job()  # job 2
        assert proxy.acquire(True, 0.0) is False, "job 2 must not sample on job 1's permit"

        result = controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=2, priority=1, job_id="job-2"),)),
            admit_fn=_always_admit,
        )
        assert result.cleared_process_ids == (2,), "job 2's grant releases a permit of its own"
        assert controller.grants_issued == 2
        proxy.begin_job()
        assert proxy.acquire(True, 0.0) is True

    def test_retiring_a_consumed_grant_takes_nothing(self) -> None:
        """A permit the child already took leaves retirement nothing to take, and job 2 is granted normally."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = (ClearanceWaiter(process_id=2, priority=1, job_id="job-1"),)
        proxy.begin_job()
        controller.step(_inputs(staged=staged), admit_fn=_always_admit)
        assert proxy.acquire(True, 0.0) is True  # job 1 consumed its grant

        controller.step(_inputs(), admit_fn=_always_admit)
        assert controller.grant_state(2) is GrantState.IDLE
        assert proxy.clearance_value == 0

        proxy.begin_job()  # job 2
        result = controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=2, priority=1, job_id="job-2"),)),
            admit_fn=_always_admit,
        )
        assert result.cleared_process_ids == (2,)
        assert proxy.acquire(True, 0.0) is True

    def test_note_child_replaced_discards_state(self) -> None:
        """A replaced child's grant state is dropped so its dead slot never holds a phantom grant."""
        controller = _controller()
        controller.register(2, _StubProxy())
        controller.step(_inputs(staged=(ClearanceWaiter(process_id=2, priority=1),)), admit_fn=_always_admit)
        assert controller.held_grant_count == 1

        controller.note_child_replaced(2)
        assert controller.grant_state(2) is GrantState.IDLE
        assert controller.held_grant_count == 0

    def test_unpriced_sampling_warning_is_edge_triggered(self) -> None:
        """A child sampling with no recorded grant (the timeout path) warns once, not every tick."""
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(lambda record: messages.append(record), level="WARNING")
        try:
            controller = _controller()
            controller.register(2, _StubProxy())
            active = (ActiveSampler(process_id=2, job_id="job-y", progress_fraction=0.3),)
            controller.step(_inputs(active=active), admit_fn=_always_admit)
            controller.step(_inputs(active=active), admit_fn=_always_admit)
        finally:
            logger.remove(sink_id)

        unpriced = [m for m in messages if "unpriced sampling" in m]
        assert len(unpriced) == 1
        assert controller.grant_state(2) is GrantState.SAMPLING


def _shared_figure() -> Synchronized[float]:
    """The shared float the spawn site creates beside a child's semaphores, unset."""
    return multiprocessing.get_context("spawn").Value("d", math.nan)


def _staged_child(proxy: ClearanceLeaseProxy, *, job_id: str) -> tuple[ClearanceWaiter, ...]:
    """Start a job on the child side and return the snapshot's view of it primed and waiting."""
    proxy.begin_job()
    return (ClearanceWaiter(process_id=2, priority=1, job_id=job_id),)


class TestGrantCarriesClearanceTruth:
    """A grant hands the child the device free its admission priced against, once, and never to another job."""

    def test_cleared_child_reads_the_device_free_it_was_admitted_against(self) -> None:
        """The first sample of a cleared job yields the controller's figure; the job's later samples yield none."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 13_500.0
        assert proxy.take_cleared_device_free_mb() is None, "the figure is handed over once per grant"
        assert proxy.acquire(True, 0.0) is True, "a later sample of the same job passes through"
        assert proxy.take_cleared_device_free_mb() is None, "a passed-through acquire carries no figure"

    def test_held_child_times_out_with_no_figure(self) -> None:
        """A child admission held never receives a permit, so its timed-out acquire yields no figure."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_never_admit)

        assert proxy.acquire(True, 0.0) is False
        assert proxy.take_cleared_device_free_mb() is None

    def test_timed_out_acquire_ignores_a_figure_written_without_its_permit(self) -> None:
        """Only an acquire that obtained the permit reads the shared figure, whatever the figure holds.

        A grant written just after the child's wait expired leaves the figure set with no permit taken; the
        job samples unpriced and has no admission to rebase on.
        """
        figure = _shared_figure()
        proxy = _StubProxy(cleared_device_free=figure)
        proxy.begin_job()
        figure.value = 9_000.0

        assert proxy.acquire(True, 0.0) is False
        assert proxy.take_cleared_device_free_mb() is None

    def test_uncleared_acquire_yields_no_figure(self) -> None:
        """A child the parent never cleared times out with nothing to rebase on."""
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        proxy.begin_job()

        assert proxy.acquire(True, 0.0) is False
        assert proxy.take_cleared_device_free_mb() is None

    def test_grant_without_a_reading_carries_no_figure(self) -> None:
        """A grant the parent issued with no device reading leaves the child's clamp as it was."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=None), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() is None

    def test_second_job_never_reads_the_previous_grants_figure(self) -> None:
        """The next job on the lane sees its own grant's figure, or none, never the one before it."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)
        assert proxy.acquire(True, 0.0) is True
        controller.step(_inputs(), admit_fn=_always_admit)  # job-a finished: its grant retires

        proxy.begin_job()
        assert proxy.acquire(True, 0.0) is False, "job-b was never cleared"
        assert proxy.take_cleared_device_free_mb() is None

        staged = _staged_child(proxy, job_id="job-c")
        controller.step(_inputs(staged=staged, device_free_mb=None), admit_fn=_always_admit)
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() is None, "a grant with no reading must not reuse job-a's"

    def test_late_permit_left_from_a_timed_out_job_carries_no_figure(self) -> None:
        """A permit released after its job sampled unpriced reaches the next job without the old figure.

        The figure describes the card before the timed-out job sampled, so the next job, which inherits the
        unconsumed permit, has nothing current to rebase on.
        """
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        proxy.begin_job()
        assert proxy.acquire(True, 0.0) is False  # job-a timed out and sampled unpriced
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=2, priority=1, job_id="job-a"),), device_free_mb=9_000.0),
            admit_fn=_always_admit,
        )  # a snapshot lagging the child clears job-a after the fact

        proxy.begin_job()  # job-b
        assert proxy.acquire(True, 0.0) is True, "the unconsumed permit is still there"
        assert proxy.take_cleared_device_free_mb() is None

    def test_an_unconsumed_grant_carries_the_latest_reading(self) -> None:
        """Each step before the child's sample call rewrites the grant's figure; the child reads the last one."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)

        for reading in (12_000.0, 15_000.0, 16_500.0):
            controller.step(_inputs(staged=staged, device_free_mb=reading), admit_fn=_always_admit)

        assert proxy.clearance_value == 1, "the refresh returns the permit it held"
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 16_500.0

    def test_a_step_without_a_reading_keeps_the_last_figure(self) -> None:
        """An unread step leaves the unconsumed grant's figure as the previous step wrote it."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)
        controller.step(_inputs(staged=staged, device_free_mb=15_000.0), admit_fn=_always_admit)

        controller.step(_inputs(staged=staged, device_free_mb=None), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 15_000.0

    def test_a_consumed_grant_is_not_rewritten(self) -> None:
        """Once the child took its permit, a later step's reading leaves the figure as the child read it."""
        controller = _controller()
        figure = _shared_figure()
        proxy = _StubProxy(cleared_device_free=figure)
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 13_500.0

        # The snapshot still shows the child staged on its granted job, as it does until its first step lands.
        controller.step(_inputs(staged=staged, device_free_mb=9_000.0), admit_fn=_always_admit)

        assert figure.value == 13_500.0
        assert proxy.clearance_value == 0, "the refresh must not hand a consumed grant a second permit"
        assert controller.grant_state(2) is GrantState.CLEARED

    def test_a_grant_issued_before_job_start_keeps_its_reserve(self) -> None:
        """The child's job start unsets the grant's figures; the next step rewrites the reserve beside device free.

        The parent clears a dispatched waiter before the child starts the job, so the child's acquire would
        otherwise read a fresh device free with no reserve and size the partial load to the whole figure.
        """
        controller = _controller()
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            cleared_device_free=_shared_figure(),
            cleared_sampling_reserve=_shared_figure(),
        )
        controller.register(2, proxy)
        staged = (
            ClearanceWaiter(process_id=2, priority=1, job_id="job-a", weights_mb=6_000.0, sampling_reserve_mb=1_500.0),
        )
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)

        proxy.begin_job()
        controller.step(_inputs(staged=staged, device_free_mb=15_000.0), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_sampling_reserve_mb() == 1_500.0
        assert proxy.take_cleared_device_free_mb() == 15_000.0

    def test_a_reserve_restored_after_job_start_is_counted_once(self) -> None:
        """Only the step that finds the reserve unset under the unconsumed permit counts a restore."""
        controller = _controller()
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            cleared_device_free=_shared_figure(),
            cleared_sampling_reserve=_shared_figure(),
        )
        controller.register(2, proxy)
        staged = (
            ClearanceWaiter(process_id=2, priority=1, job_id="job-a", weights_mb=6_000.0, sampling_reserve_mb=1_500.0),
        )
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)
        controller.step(_inputs(staged=staged, device_free_mb=14_000.0), admit_fn=_always_admit)
        assert controller.reserves_restored_after_job_start == 0

        proxy.begin_job()
        controller.step(_inputs(staged=staged, device_free_mb=15_000.0), admit_fn=_always_admit)
        controller.step(_inputs(staged=staged, device_free_mb=15_500.0), admit_fn=_always_admit)

        assert controller.reserves_restored_after_job_start == 1

    def test_a_stage_grant_issued_before_job_start_keeps_its_reserve(self) -> None:
        """An unconsumed stage grant's reserve is rewritten after the child's job start, as the sample grant's is."""
        controller = _controller(tail=False)
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            cleared_device_free=_shared_figure(),
            stage=_held_empty_clearance(),
            staged_device_free=_shared_figure(),
            cleared_sampling_reserve=_shared_figure(),
            staged_sampling_reserve=_shared_figure(),
        )
        controller.register(2, proxy)
        staged = (
            ClearanceWaiter(process_id=2, priority=1, job_id="job-a", weights_mb=6_000.0, sampling_reserve_mb=1_500.0),
        )
        controller.step(
            _inputs(staged=staged, device_free_mb=13_500.0),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )

        proxy.begin_job()
        controller.step(
            _inputs(staged=staged, device_free_mb=15_000.0),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )

        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        assert stage_lease.acquire(True, 0.0) is True
        assert stage_lease.take_cleared_sampling_reserve_mb() == 1_500.0
        assert stage_lease.take_cleared_device_free_mb() == 15_000.0
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_sampling_reserve_mb() == 1_500.0
        assert proxy.take_cleared_device_free_mb() == 15_000.0

    def test_proxy_without_a_shared_figure_carries_none(self) -> None:
        """A proxy built with no shared figure behaves as before: grants carry nothing."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() is None

    @pytest.mark.parametrize(
        ("first_weights_mb", "first_reserve_mb", "first_charge_mb"),
        [
            pytest.param(6_000.0, 1_500.0, 7_500.0, id="weights_and_reserve"),
            pytest.param(17_000.0, 2_000.0, 18_000.0, id="capped_at_the_figure"),
        ],
    )
    def test_children_cleared_in_one_step_get_figures_net_of_the_earlier_grants(
        self,
        first_weights_mb: float,
        first_reserve_mb: float,
        first_charge_mb: float,
    ) -> None:
        """The second child's figure is the reading less what the first takes: its weights plus its reserve.

        Each child sizes its load to the figure it is handed, so a figure shared between them hands both the room
        the first one fills.
        """
        controller = _controller(slot_cap=2)
        first = _StubProxy(cleared_device_free=_shared_figure())
        second = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, first)
        controller.register(3, second)
        first.begin_job()
        second.begin_job()
        staged = (
            ClearanceWaiter(
                process_id=2,
                priority=1,
                job_id="job-a",
                weights_mb=first_weights_mb,
                sampling_reserve_mb=first_reserve_mb,
            ),
            ClearanceWaiter(process_id=3, priority=2, job_id="job-b", weights_mb=4_000.0, sampling_reserve_mb=1_500.0),
        )

        result = controller.step(_inputs(staged=staged, device_free_mb=18_000.0), admit_fn=_always_admit)

        assert result.cleared_process_ids == (2, 3)
        assert first.acquire(True, 0.0) is True
        assert second.acquire(True, 0.0) is True
        first_figure = first.take_cleared_device_free_mb()
        second_figure = second.take_cleared_device_free_mb()
        assert first_figure == 18_000.0
        assert second_figure is not None
        assert first_figure - second_figure == pytest.approx(first_charge_mb)

    def test_a_held_child_takes_nothing_from_the_next_figure(self) -> None:
        """A child admission held is not granted, so the next child cleared in the step gets the whole reading."""
        controller = _controller(slot_cap=2)
        held = _StubProxy(cleared_device_free=_shared_figure())
        cleared = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, held)
        controller.register(3, cleared)
        cleared.begin_job()
        staged = (
            ClearanceWaiter(process_id=2, priority=1, job_id="job-a", weights_mb=6_000.0, sampling_reserve_mb=1_500.0),
            ClearanceWaiter(process_id=3, priority=2, job_id="job-b", weights_mb=4_000.0, sampling_reserve_mb=1_500.0),
        )

        result = controller.step(
            _inputs(staged=staged, device_free_mb=18_000.0),
            admit_fn=lambda process_id: process_id == 3,
        )

        assert result.cleared_process_ids == (3,)
        assert cleared.acquire(True, 0.0) is True
        assert cleared.take_cleared_device_free_mb() == 18_000.0


def _timed_proxy(*, with_stage: bool = False) -> _StubProxy:
    """A proxy carrying every figure the spawn site creates, the measurement times included."""
    return _StubProxy(
        cleared_device_free=_shared_figure(),
        cleared_device_free_at=_shared_figure(),
        with_stage=with_stage,
        staged_device_free=_shared_figure() if with_stage else None,
        staged_device_free_at=_shared_figure() if with_stage else None,
    )


class TestGrantCarriesMeasurementTime:
    """A grant's device-free figure travels with the monotonic time its reading was taken, read once like it."""

    def test_the_child_reads_the_reading_time_once(self) -> None:
        """The cleared child takes the time of the reading its figure came from, then None."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0, measured_at=1_234.5), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_measured_at() == 1_234.5
        assert proxy.take_cleared_device_free_measured_at() is None, "the time is handed over once per grant"
        assert proxy.take_cleared_device_free_mb() == 13_500.0, "taking the time leaves the figure to its own read"
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_measured_at() is None, "a passed-through acquire carries no time"

    def test_a_refresh_rewrites_the_time_with_the_figure(self) -> None:
        """Each step before the child's sample call rewrites both; the child reads the last reading's time."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0, measured_at=100.0), admit_fn=_always_admit)

        for reading, measured_at in ((12_000.0, 101.0), (16_500.0, 102.0)):
            controller.step(
                _inputs(staged=staged, device_free_mb=reading, measured_at=measured_at),
                admit_fn=_always_admit,
            )

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 16_500.0
        assert proxy.take_cleared_device_free_measured_at() == 102.0

    def test_the_child_can_read_the_time_of_a_standing_figure_without_taking_the_permit(self) -> None:
        """The peek follows each rewrite, leaves the grant for the acquire, and is None once the grant is consumed."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        assert proxy.peek_cleared_device_free_measured_at() is None, "no figure before the grant"

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0, measured_at=100.0), admit_fn=_always_admit)
        assert proxy.peek_cleared_device_free_measured_at() == 100.0
        controller.step(_inputs(staged=staged, device_free_mb=16_500.0, measured_at=101.0), admit_fn=_always_admit)
        assert proxy.peek_cleared_device_free_measured_at() == 101.0, "the peek left the permit for the rewrite"

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 16_500.0
        assert proxy.take_cleared_device_free_measured_at() == 101.0
        assert proxy.peek_cleared_device_free_measured_at() is None, "a consumed grant has no standing figure"

    def test_the_stage_lease_peeks_the_stage_figures_time(self) -> None:
        """The stage view reads the stage grant's time, apart from the sampling grant's, until the stage is taken."""
        proxy = _timed_proxy(with_stage=True)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()
        assert stage_lease.peek_cleared_device_free_measured_at() is None

        proxy._parent_grant_stage(device_free_mb=9_000.0, sampling_reserve_mb=None, device_free_measured_at=200.0)

        assert stage_lease.peek_cleared_device_free_measured_at() == 200.0
        assert proxy.peek_cleared_device_free_measured_at() is None, "the sampling grant has no figure yet"
        assert stage_lease.acquire(True, 0.0) is True
        assert stage_lease.take_cleared_device_free_measured_at() == 200.0
        assert stage_lease.peek_cleared_device_free_measured_at() is None

    def test_a_step_without_a_reading_keeps_the_last_time(self) -> None:
        """An unread step leaves the unconsumed grant's time beside the figure it kept."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")
        controller.step(_inputs(staged=staged, device_free_mb=13_500.0, measured_at=100.0), admit_fn=_always_admit)

        controller.step(_inputs(staged=staged, device_free_mb=None, measured_at=105.0), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 13_500.0
        assert proxy.take_cleared_device_free_measured_at() == 100.0

    @pytest.mark.parametrize("measured_at", [None, 50.0], ids=["no_time", "time_without_figure"])
    def test_a_grant_without_a_reading_carries_no_time(self, measured_at: float | None) -> None:
        """A grant with no device-free figure carries no measurement time, whatever the inputs hold."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=None, measured_at=measured_at), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_measured_at() is None

    def test_a_figure_with_no_time_carries_none(self) -> None:
        """A reading with no known time grants its figure and leaves the time unset."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 13_500.0
        assert proxy.take_cleared_device_free_measured_at() is None

    def test_a_late_permit_from_a_timed_out_job_carries_no_time(self) -> None:
        """Job start unsets the time with the figure, so an inherited permit carries neither."""
        controller = _controller()
        proxy = _timed_proxy()
        controller.register(2, proxy)
        proxy.begin_job()
        assert proxy.acquire(True, 0.0) is False
        controller.step(
            _inputs(
                staged=(ClearanceWaiter(process_id=2, priority=1, job_id="job-a"),),
                device_free_mb=9_000.0,
                measured_at=77.0,
            ),
            admit_fn=_always_admit,
        )

        proxy.begin_job()
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_measured_at() is None

    def test_a_proxy_without_the_shared_time_carries_none(self) -> None:
        """A proxy built before the time existed still includes the figure, and no time."""
        controller = _controller()
        proxy = _StubProxy(cleared_device_free=_shared_figure())
        controller.register(2, proxy)
        staged = _staged_child(proxy, job_id="job-a")

        controller.step(_inputs(staged=staged, device_free_mb=13_500.0, measured_at=10.0), admit_fn=_always_admit)

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 13_500.0
        assert proxy.take_cleared_device_free_measured_at() is None

    def test_a_single_clear_carries_the_time_on_both_permits(self) -> None:
        """An idle waiter cleared with both permits reads the same reading's time through each lease."""
        controller = _controller(tail=False)
        proxy = _timed_proxy(with_stage=True)
        controller.register(2, proxy)
        proxy.begin_job()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None

        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), device_free_mb=13_500.0, measured_at=300.0),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )

        assert stage_lease.acquire(True, 0.0) is True
        assert stage_lease.take_cleared_device_free_measured_at() == 300.0
        assert stage_lease.take_cleared_device_free_measured_at() is None
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_measured_at() == 300.0

    def test_a_stage_grant_carries_its_own_time(self) -> None:
        """A stage grant beside a running sampler includes its reading's time, apart from the sample permit."""
        controller = _controller(slot_cap=1, tail=False)
        sampler = _StubProxy(with_stage=True)
        proxy = _timed_proxy(with_stage=True)
        controller.register(1, sampler)
        controller.register(2, proxy)
        sampler.begin_job()
        proxy.begin_job()
        controller.step(_inputs(staged=(_job_waiter(1, 0),), measured_at=10.0), admit_fn=_always_admit)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None

        controller.step(
            _inputs(
                staged=(_job_waiter(2, 1),),
                active=(_sampler(1),),
                device_free_mb=9_000.0,
                measured_at=42.0,
            ),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )

        assert controller.grant_state(2) is GrantState.STAGED
        assert stage_lease.acquire(True, 0.0) is True
        assert stage_lease.take_cleared_device_free_mb() == 9_000.0
        assert stage_lease.take_cleared_device_free_measured_at() == 42.0
        assert stage_lease.take_cleared_device_free_measured_at() is None
        assert proxy.acquire(True, 0.0) is False, "the stage grant carries no sample permit"
        assert proxy.take_cleared_device_free_measured_at() is None

    def test_an_unconsumed_stage_grant_takes_the_refreshed_time(self) -> None:
        """A stage grant the child has not taken is refreshed with the figure and its time."""
        proxy = _timed_proxy(with_stage=True)
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()
        proxy._parent_grant_stage(device_free_mb=9_000.0, device_free_measured_at=5.0)

        assert proxy._parent_refresh_stage_figure(
            device_free_mb=9_500.0,
            device_free_measured_at=6.0,
            sampling_reserve_mb=None,
        )

        assert stage_lease.acquire(True, 0.0) is True
        assert stage_lease.take_cleared_device_free_mb() == 9_500.0
        assert stage_lease.take_cleared_device_free_measured_at() == 6.0

    def test_a_reading_after_the_stage_take_does_not_reach_the_sample_grant(self) -> None:
        """Once the child takes its stage permit, the sample grant keeps the figure and time from before its upload.

        The child subtracts allocation growth from the grant's reading, using reservation checkpoints taken
        after each load. Refreshing that reading during upload would count uploaded weights twice and
        understate the free memory available to the child.
        """
        controller = _controller(tail=False)
        proxy = _timed_proxy(with_stage=True)
        controller.register(2, proxy)
        proxy.begin_job()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        waiters = (_job_waiter(2, 1),)
        controller.step(
            _inputs(staged=waiters, device_free_mb=9_373.0, measured_at=300.0),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )
        assert controller.grant_state(2) is GrantState.CLEARED
        assert stage_lease.acquire(True, 0.0) is True

        for reading, measured_at in ((7_476.0, 302.0), (6_178.0, 302.4)):
            controller.step(
                _inputs(staged=waiters, device_free_mb=reading, measured_at=measured_at),
                admit_fn=_always_admit,
                stage_admit_fn=_RecordingAdmit(True),
            )

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 9_373.0
        assert proxy.take_cleared_device_free_measured_at() == 300.0

    def test_a_stage_take_right_after_the_stage_rewrite_leaves_both_figures_on_one_reading(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A child that takes the stage permit between the stage rewrite and the probe gets the same reading twice.

        The stage figure sizes the upload and the sample figure is rebased on afterwards. A sample figure left on
        the reading before would undo the stage rebase.
        """
        controller = _controller(tail=False)
        proxy = _timed_proxy(with_stage=True)
        controller.register(2, proxy)
        proxy.begin_job()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        waiters = (_job_waiter(2, 1),)
        controller.step(
            _inputs(staged=waiters, device_free_mb=4_544.0, measured_at=300.0),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )
        assert controller.grant_state(2) is GrantState.CLEARED
        rewrite_stage = proxy._parent_refresh_stage_figure

        def rewrite_then_child_takes_the_stage(**figures: float | None) -> bool:
            rewritten = rewrite_stage(**figures)  # type: ignore[arg-type]
            assert stage_lease.acquire(True, 0.0) is True
            return rewritten

        monkeypatch.setattr(proxy, "_parent_refresh_stage_figure", rewrite_then_child_takes_the_stage)
        controller.step(
            _inputs(staged=waiters, device_free_mb=11_547.0, measured_at=300.3),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )
        monkeypatch.undo()
        controller.step(
            _inputs(staged=waiters, device_free_mb=6_000.0, measured_at=300.6),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )

        assert stage_lease.take_cleared_device_free_mb() == 11_547.0
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 11_547.0
        assert proxy.take_cleared_device_free_measured_at() == 300.3

    def test_the_reserve_is_restored_after_the_stage_take_without_a_new_figure(self) -> None:
        """Job start clears both grant figures. After the stage permit is taken, refresh restores only the reserve.

        The child then keeps the free-VRAM view its stage grant rebased, which already counts its upload as growth.
        """
        controller = _controller(tail=False)
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            cleared_device_free=_shared_figure(),
            cleared_device_free_at=_shared_figure(),
            stage=_held_empty_clearance(),
            staged_device_free=_shared_figure(),
            staged_device_free_at=_shared_figure(),
            cleared_sampling_reserve=_shared_figure(),
            staged_sampling_reserve=_shared_figure(),
        )
        controller.register(2, proxy)
        waiters = (
            ClearanceWaiter(process_id=2, priority=1, job_id="job-a", weights_mb=4_900.0, sampling_reserve_mb=1_519.0),
        )
        controller.step(
            _inputs(staged=waiters, device_free_mb=8_198.0, measured_at=100.0),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )
        proxy.begin_job()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        assert stage_lease.acquire(True, 0.0) is True

        controller.step(
            _inputs(staged=waiters, device_free_mb=6_178.0, measured_at=102.4),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )

        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_sampling_reserve_mb() == 1_519.0
        assert proxy.take_cleared_device_free_mb() is None
        assert proxy.take_cleared_device_free_measured_at() is None
        assert controller.reserves_restored_after_job_start == 1

    @staticmethod
    def _staged_beside_a_sampler(controller: ClearanceController) -> _StubProxy:
        """Clear process 1 for its job, then stage process 2 beside it on a reading of 6560 MB at time 49.0."""
        sampler = _StubProxy(with_stage=True)
        proxy = _timed_proxy(with_stage=True)
        controller.register(1, sampler)
        controller.register(2, proxy)
        sampler.begin_job()
        proxy.begin_job()
        controller.step(_inputs(staged=(_job_waiter(1, 0),), measured_at=10.0), admit_fn=_always_admit)
        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),), device_free_mb=6_560.0, measured_at=49.0),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )
        assert controller.grant_state(2) is GrantState.STAGED
        return proxy

    def test_a_staged_child_still_waiting_for_its_stage_permit_gets_the_sample_reading(self) -> None:
        """Before the stage permit is taken, upload has not begun and the grant can use the latest reading."""
        controller = _controller(slot_cap=1, tail=False)
        proxy = self._staged_beside_a_sampler(controller)

        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), device_free_mb=8_100.0, measured_at=50.69),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )

        assert controller.grant_state(2) is GrantState.CLEARED
        assert proxy.acquire(True, 0.0) is True
        assert proxy.take_cleared_device_free_mb() == 8_100.0
        assert proxy.take_cleared_device_free_measured_at() == 50.69


class TestTailOverlapObservability:
    """A tail-overlap early clear emits its own INFO signal exactly once per outgoing sampler."""

    def _drive_tail_bonus(self, controller: ClearanceController) -> None:
        """Clear an outgoing sampler, advance it into its tail, and clear one extra waiter on the bonus slot."""
        outgoing = _StubProxy()
        incoming = _StubProxy()
        controller.register(1, outgoing)
        controller.register(2, incoming)
        # Clear the outgoing sampler and advance it to a tailing denoise progress the bonus keys on.
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=1, priority=0, job_id="job-a"),)),
            admit_fn=_always_admit,
        )
        # The outgoing sampler holds the only steady slot, so the incoming waiter can only clear on the bonus.
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=2, priority=1),), active=(_tailing(),)),
            admit_fn=_always_admit,
        )

    def test_tail_bonus_clear_emits_dedicated_info_line_once(self) -> None:
        """The bonus clear logs one dedicated INFO line carrying the outgoing token, progress, and headroom."""
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(lambda record: messages.append(record), level="INFO")
        try:
            controller = _controller(slot_cap=1, tail=True)
            self._drive_tail_bonus(controller)
            # A further tick for the same outgoing sampler must not re-emit (one-per-job dedup).
            controller.step(
                _inputs(staged=(ClearanceWaiter(process_id=3, priority=2),), active=(_tailing(),)),
                admit_fn=_always_admit,
            )
        finally:
            logger.remove(sink_id)

        tail_lines = [m for m in messages if "tail-overlap early clear" in m]
        assert len(tail_lines) == 1
        line = tail_lines[0]
        assert "job-a" in line  # the outgoing sampler's job id token
        assert "0.90" in line  # the outgoing sampler's denoise progress fraction
        assert "17952MB" in line  # measured headroom: 20000 device-free minus the 2048 reserve

    def test_grant_and_denial_tallies_accumulate(self) -> None:
        """The session tally counts the grant and attributes each denied tick to the clause that refused."""
        controller = _controller(slot_cap=1, tail=True)
        self._drive_tail_bonus(controller)
        assert controller.tail_overlap_grant_count == 1

        # The same outgoing sampler is now deduped, and a paging tick is refused earlier in the order.
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=3, priority=2),), active=(_tailing(),)),
            admit_fn=_always_admit,
        )
        controller.step(
            _inputs(staged=(ClearanceWaiter(process_id=3, priority=2),), active=(_tailing(),), paging=True),
            admit_fn=_always_admit,
        )
        counts = controller.tail_overlap_denial_counts
        assert counts[TailOverlapDenialReason.ALREADY_GRANTED] == 1
        assert counts[TailOverlapDenialReason.PAGING_ACTIVE] == 1

    def test_denial_line_is_edge_triggered_on_the_reason(self) -> None:
        """An unchanged denial reason logs once; a different clause logs again with the suppressed count."""
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(lambda record: messages.append(record), level="DEBUG")
        clock_seconds = 100.0
        try:
            controller = _controller(slot_cap=1, tail=True, clock=lambda: clock_seconds)
            controller.register(1, _StubProxy())
            controller.step(
                _inputs(staged=(ClearanceWaiter(process_id=1, priority=0, job_id="job-a"),)),
                admit_fn=_always_admit,
            )
            slow = _inputs(staged=(ClearanceWaiter(process_id=2, priority=1),), active=(_tailing(remaining=30.0),))
            for _ in range(3):
                controller.step(slow, admit_fn=_always_admit)
            controller.step(
                _inputs(staged=(ClearanceWaiter(process_id=2, priority=1),), active=(_tailing(),), paging=True),
                admit_fn=_always_admit,
            )
        finally:
            logger.remove(sink_id)

        denial_lines = [m for m in messages if "tail-overlap handoff denied" in m]
        assert len(denial_lines) == 2
        assert "remaining" in denial_lines[0]
        assert "30.0s" in denial_lines[0]
        assert "paging" in denial_lines[1]
        assert "suppressed 2 unchanged repeats" in denial_lines[1]


class TestTailOverlapTallyFormatting:
    """The compact tally the duty-cycle line carries."""

    def test_tally_ranks_denial_shares(self) -> None:
        """Grants, denials, and the largest denial shares read straight off the line."""
        line = format_tail_overlap_tally(
            4,
            {
                TailOverlapDenialReason.REMAINING_ABOVE_WINDOW: 72,
                TailOverlapDenialReason.NO_STAGED_WAITER: 35,
                TailOverlapDenialReason.HEADROOM_SHORT: 11,
                TailOverlapDenialReason.PAGING_ACTIVE: 0,
            },
        )
        assert line == "tail-overlap: 4 granted / 118 denied (remaining 61%, no-waiter 30%, headroom 9%)"

    def test_unused_slots_trail_the_line_without_diluting_the_shares(self) -> None:
        """Ticks where the steady slots covered the queue are reported apart from the refusing clauses."""
        line = format_tail_overlap_tally(
            4,
            {
                TailOverlapDenialReason.REMAINING_ABOVE_WINDOW: 72,
                TailOverlapDenialReason.NO_STAGED_WAITER: 35,
                TailOverlapDenialReason.HEADROOM_SHORT: 11,
                TailOverlapDenialReason.BONUS_SLOT_UNUSED: 42,
            },
        )
        assert line == (
            "tail-overlap: 4 granted / 118 denied (remaining 61%, no-waiter 30%, headroom 9%) [slot-unused 42]"
        )

    def test_only_unused_slots_still_reports(self) -> None:
        """A worker that never had to lean on the handoff says so rather than going silent."""
        assert format_tail_overlap_tally(0, {TailOverlapDenialReason.BONUS_SLOT_UNUSED: 9}) == (
            "tail-overlap: 0 granted / 0 denied [slot-unused 9]"
        )

    def test_tally_is_absent_when_the_gate_never_applied(self) -> None:
        """Nothing granted and nothing denied means the handoff never applied, so no tally is composed."""
        assert format_tail_overlap_tally(0, {}) is None

    def test_stage_figures_share_the_line(self) -> None:
        """Stage grants and refusals follow the tail-overlap figures, and stand alone when it never applied."""
        assert format_tail_overlap_tally(
            1,
            {TailOverlapDenialReason.PAGING_ACTIVE: 1},
            stage_grants_issued=3,
            stage_refusals=2,
        ) == ("tail-overlap: 1 granted / 1 denied (paging 100%); stage: 3 granted / 2 refused")
        assert format_tail_overlap_tally(0, {}, stage_grants_issued=0, stage_refusals=4) == (
            "stage: 0 granted / 4 refused"
        )


class TestControllerLiveness:
    """A controller that never clears must not wedge the pool: children still sample via the timeout path."""

    def test_pool_stays_live_when_admission_never_fits(self) -> None:
        """With admission permanently denied, no grants are ever issued yet the queue keeps being offered."""
        controller = _controller()
        proxy = _StubProxy()
        controller.register(2, proxy)
        staged = (ClearanceWaiter(process_id=2, priority=1),)

        for _ in range(5):
            result = controller.step(_inputs(staged=staged), admit_fn=_never_admit)
            assert result.held_process_ids == (2,)
        assert controller.held_grant_count == 0

        # The child times out on its lease and samples unpriced; the controller retires it on done and the
        # slot reopens for the next waiter rather than staying wedged.
        proxy.child_signal_done()
        controller.step(_inputs(), admit_fn=_never_admit)
        assert controller.grant_state(2) is GrantState.IDLE


class TestStageLeaseProxy:
    """The stage view takes its permit once per job and includes the stage grant's figure once."""

    def _proxy(self) -> tuple[ClearanceLeaseProxy, _FakeSemaphore, Synchronized[float]]:
        stage = _held_empty_clearance()
        figure = _shared_figure()
        proxy = ClearanceLeaseProxy(
            clearance=_held_empty_clearance(),
            done=_FakeSemaphore(),
            stage=stage,
            staged_device_free=figure,
        )
        return proxy, stage, figure

    def test_stage_acquire_consumes_the_permit_and_carries_its_figure_once(self) -> None:
        """A granted stage acquire takes the permit, reads the figure once, and passes later acquires through."""
        proxy, stage, _figure = self._proxy()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()
        proxy._parent_grant_stage(device_free_mb=9000.0)

        assert stage_lease.acquire(True, 5.0) is True
        assert stage.value == 0
        assert stage_lease.take_cleared_device_free_mb() == 9000.0
        assert stage_lease.take_cleared_device_free_mb() is None
        assert stage_lease.acquire(True, 0.0) is True, "a later stage acquire of the same job passes through"
        assert proxy.acquire(True, 0.0) is False, "the stage permit grants no sample window"

    def test_begin_job_resets_the_stage_permit(self) -> None:
        """The next job waits for its own stage grant, and an unconsumed grant's figure is unset."""
        proxy, _stage, figure = self._proxy()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()
        proxy._parent_grant_stage(device_free_mb=9000.0)
        assert stage_lease.acquire(True, 0.0) is True

        proxy._parent_grant_stage(device_free_mb=7000.0)
        proxy.begin_job()
        assert math.isnan(figure.value)
        assert stage_lease.acquire(True, 0.0) is True  # the late permit is still there
        assert stage_lease.take_cleared_device_free_mb() is None, "a late permit carries no figure"

        proxy.begin_job()
        assert stage_lease.acquire(True, 0.0) is False

    def test_reclaim_returns_true_exactly_when_the_stage_permit_is_unconsumed(self) -> None:
        """Reclaim takes back an untaken stage permit and finds nothing once the child took it."""
        proxy, stage, _figure = self._proxy()
        stage_lease = proxy.stage_lease
        assert stage_lease is not None
        proxy.begin_job()
        assert proxy._parent_reclaim_unconsumed_stage_permit() is False

        proxy._parent_grant_stage(device_free_mb=None)
        assert proxy._parent_reclaim_unconsumed_stage_permit() is True
        assert stage.value == 0

        proxy._parent_grant_stage(device_free_mb=None)
        assert stage_lease.acquire(True, 0.0) is True
        assert proxy._parent_reclaim_unconsumed_stage_permit() is False

    def test_a_proxy_without_a_stage_semaphore_has_no_stage_lease(self) -> None:
        """A proxy built without a stage semaphore exposes no stage lease and has nothing to reclaim."""
        proxy = ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore())
        assert proxy.stage_lease is None
        assert proxy._parent_reclaim_unconsumed_stage_permit() is False

    def test_a_proxy_handed_over_by_spawn_keeps_a_working_stage_view(self) -> None:
        """The child's copy of the proxy, as spawn pickles it, stages on the parent's permit and figure.

        The proxy reaches the child as an inference process argument, which the spawn context pickles while it
        launches the child; multiprocessing primitives refuse to pickle anywhere else. The stage view refers back
        to its proxy, so the copy must rebind it to the copy rather than to a stray proxy of its own.
        """
        context = multiprocessing.get_context("spawn")
        stage = context.BoundedSemaphore(1)
        stage.acquire(False)
        clearance = context.BoundedSemaphore(1)
        clearance.acquire(False)
        proxy = ClearanceLeaseProxy(
            clearance=clearance,
            done=context.Semaphore(0),
            cleared_device_free=context.Value("d", math.nan),
            stage=stage,
            staged_device_free=context.Value("d", math.nan),
        )

        # pyrefly: ignore[bad-argument-type] - a stand-in for the launcher, with the two methods pickling calls
        set_spawning_popen(_InProcessSpawningPopen())
        try:
            payload = bytes(ForkingPickler.dumps(proxy))
        finally:
            set_spawning_popen(None)
        child_proxy = pickle.loads(payload)

        child_stage_lease = child_proxy.stage_lease
        assert child_stage_lease is not None
        assert child_stage_lease._proxy is child_proxy
        child_proxy.begin_job()
        assert child_stage_lease.acquire(False) is False, "the parent holds the stage permit empty"

        child_proxy.begin_job()
        proxy._parent_grant_stage(device_free_mb=8192.0)
        assert child_stage_lease.acquire(False) is True
        assert child_stage_lease.take_cleared_device_free_mb() == 8192.0
        assert proxy._parent_reclaim_unconsumed_stage_permit() is False, "the child took the parent's permit"


class _DetachableFd:
    """The duplicated descriptor ``multiprocessing.reduction.DupFd`` hands the pickler on POSIX."""

    def __init__(self, fd: int) -> None:
        self._fd = fd

    def detach(self) -> int:
        return self._fd


class _InProcessSpawningPopen:
    """Stands in for the spawn launcher so primitives pickle as they do into a child, rebuilt in this process.

    The launcher duplicates each handle into the child; here the duplicate lands in this process, so the rebuilt
    primitive is the same kernel object the parent holds, as the child's is.
    """

    def duplicate_for_child(self, handle: int) -> int:
        if sys.platform == "win32":
            import _winapi

            current = _winapi.GetCurrentProcess()
            return _winapi.DuplicateHandle(current, handle, current, 0, False, _winapi.DUPLICATE_SAME_ACCESS)
        return os.dup(handle)

    def DupFd(self, fd: int) -> _DetachableFd:  # noqa: N802 - the name multiprocessing.reduction.DupFd calls
        return _DetachableFd(fd)


def _job_waiter(process_id: int, priority: int) -> ClearanceWaiter:
    return ClearanceWaiter(process_id=process_id, priority=priority, job_id=f"job-{process_id}")


def _sampler(process_id: int) -> ActiveSampler:
    return ActiveSampler(process_id=process_id, job_id=f"job-{process_id}", progress_fraction=0.5)


class _RecordingAdmit:
    """A stage admission that records each process it was asked about and answers a fixed verdict."""

    def __init__(self, verdict: bool) -> None:
        self.verdict = verdict
        self.asked: list[int] = []

    def __call__(self, process_id: int) -> bool:
        self.asked.append(process_id)
        return self.verdict


def _one_sampling(controller: ClearanceController, waiter_ids: tuple[int, ...]) -> dict[int, _StubProxy]:
    """Register process 1 and the waiters, all with stage permits, and clear process 1 for its job."""
    proxies = {process_id: _StubProxy(with_stage=True) for process_id in (1, *waiter_ids)}
    for process_id, proxy in proxies.items():
        controller.register(process_id, proxy)
        proxy.begin_job()
    controller.step(_inputs(staged=(_job_waiter(1, 0),)), admit_fn=_always_admit)
    assert controller.grant_state(1) is GrantState.CLEARED
    return proxies


class TestControllerStageGrant:
    """The controller stages the head waiter's weights beside a running sampler and clears it later."""

    def test_a_single_clear_grants_both_permits(self) -> None:
        """An idle waiter cleared by the sample pass gets its stage and sample permits together."""
        controller = _controller(tail=False)
        proxy = _StubProxy(with_stage=True)
        controller.register(2, proxy)
        stage_admit = _RecordingAdmit(True)

        result = controller.step(
            _inputs(staged=(_job_waiter(2, 1),)),
            admit_fn=_always_admit,
            stage_admit_fn=stage_admit,
        )

        assert result.cleared_process_ids == (2,)
        assert controller.grant_state(2) is GrantState.CLEARED
        assert proxy.clearance_value == 1
        assert proxy.stage_value == 1
        assert controller.grants_issued == 1
        assert controller.stage_grants_issued == 0
        assert stage_admit.asked == []

    def test_the_stage_pass_stages_only_the_head_waiter(self) -> None:
        """Beside one sampler, only the head idle waiter is asked and staged, and only one per card."""
        controller = _controller(slot_cap=1, tail=False)
        proxies = _one_sampling(controller, (2, 3))
        stage_admit = _RecordingAdmit(True)
        inputs = _inputs(staged=(_job_waiter(3, 2), _job_waiter(2, 1)), active=(_sampler(1),))

        controller.step(inputs, admit_fn=_always_admit, stage_admit_fn=stage_admit)

        assert controller.grant_state(1) is GrantState.SAMPLING
        assert stage_admit.asked == [2]
        assert controller.grant_state(2) is GrantState.STAGED
        assert proxies[2].stage_value == 1
        assert proxies[2].clearance_value == 0
        assert controller.held_grant_count == 1

        controller.step(inputs, admit_fn=_always_admit, stage_admit_fn=stage_admit)
        assert stage_admit.asked == [2], "a card with a staged waiter stages no other"
        assert controller.grant_state(3) is GrantState.IDLE
        assert proxies[3].stage_value == 0
        assert controller.stage_grants_issued == 1

    def test_the_slot_query_reads_a_staged_waiter_as_holding_none(self) -> None:
        """A staged child reads as holding no sampling slot, and the sampler beside it reads as holding one."""
        controller = _controller(slot_cap=1, tail=False)
        _one_sampling(controller, (2,))
        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),)),
            admit_fn=_always_admit,
            stage_admit_fn=_RecordingAdmit(True),
        )

        assert controller.grant_state(1) is GrantState.SAMPLING
        assert controller.grant_state(2) is GrantState.STAGED
        assert controller.holds_sampling_slot(1) is True
        assert controller.holds_sampling_slot(2) is False
        assert controller.holds_sampling_slot(99) is False, "an unregistered child holds nothing"

    def test_a_staged_waiter_is_cleared_with_only_its_sample_permit(self) -> None:
        """When the sampler retires, the staged waiter is cleared by the sample pass and then samples."""
        controller = _controller(slot_cap=1, tail=False)
        proxies = _one_sampling(controller, (2,))
        stage_admit = _RecordingAdmit(True)
        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),)),
            admit_fn=_always_admit,
            stage_admit_fn=stage_admit,
        )
        assert controller.grant_state(2) is GrantState.STAGED
        stage_lease = proxies[2].stage_lease
        assert stage_lease is not None
        assert stage_lease.acquire(True, 0.0) is True  # the child uploads its weights
        grants_before = controller.grants_issued

        result = controller.step(
            _inputs(staged=(_job_waiter(2, 1),)),
            admit_fn=_always_admit,
            stage_admit_fn=stage_admit,
        )
        assert result.cleared_process_ids == (2,)
        assert controller.grant_state(1) is GrantState.IDLE
        assert proxies[1].stage_value == 0, "the retired sampler's untaken stage permit is taken back"
        assert controller.grant_state(2) is GrantState.CLEARED
        assert proxies[2].clearance_value == 1
        assert proxies[2].stage_value == 0, "the staged child is not granted a second stage permit"

        controller.step(_inputs(active=(_sampler(2),)), admit_fn=_always_admit, stage_admit_fn=stage_admit)
        assert controller.grant_state(2) is GrantState.SAMPLING
        assert controller.grants_issued == grants_before + 1
        assert controller.stage_grants_issued == 1

    def test_a_staged_child_seen_sampling_is_an_unpriced_window(self) -> None:
        """A staged child that samples before its sample grant is flagged once: its activation was never priced."""
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(lambda record: messages.append(record.record["message"]), level="WARNING")
        try:
            controller = _controller(slot_cap=1, tail=False)
            _one_sampling(controller, (2,))
            controller.step(
                _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),)),
                admit_fn=_always_admit,
                stage_admit_fn=_always_admit,
            )
            assert controller.grant_state(2) is GrantState.STAGED
            windows_before = controller.unpriced_sampling_windows

            controller.step(
                _inputs(active=(_sampler(1), _sampler(2))),
                admit_fn=_always_admit,
                stage_admit_fn=_always_admit,
            )
            assert controller.grant_state(2) is GrantState.SAMPLING
            assert controller.unpriced_sampling_windows == windows_before + 1
            assert sum("without a recorded grant for its sample window" in m for m in messages) == 1

            controller.step(
                _inputs(active=(_sampler(1), _sampler(2))),
                admit_fn=_always_admit,
                stage_admit_fn=_always_admit,
            )
            assert controller.unpriced_sampling_windows == windows_before + 1, "flagged once per window"
        finally:
            logger.remove(sink_id)

    def test_a_staged_grant_retires_when_its_child_moves_to_another_job(self) -> None:
        """A staged child that picks up a different job retires its grant and loses the untaken stage permit."""
        controller = _controller(slot_cap=1, tail=False)
        proxies = _one_sampling(controller, (2,))
        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),)),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )
        assert controller.grant_state(2) is GrantState.STAGED
        assert proxies[2].stage_value == 1

        moved_on = ClearanceWaiter(process_id=2, priority=1, job_id="job-other")
        controller.step(_inputs(staged=(moved_on,), active=(_sampler(1),)), admit_fn=_always_admit)
        assert controller.grant_state(2) is GrantState.IDLE
        assert proxies[2].stage_value == 0

    def test_a_refused_stage_leaves_the_waiter_idle_and_is_asked_again(self) -> None:
        """A refusal is counted and logged once per waiter and job; the next step asks again."""
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(lambda record: messages.append(record), level="DEBUG")
        try:
            controller = _controller(slot_cap=1, tail=False, clock=lambda: 100.0)
            proxies = _one_sampling(controller, (2,))
            stage_admit = _RecordingAdmit(False)
            inputs = _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),))
            controller.step(inputs, admit_fn=_always_admit, stage_admit_fn=stage_admit)
            assert controller.stage_refusals == 1
            assert controller.grant_state(2) is GrantState.IDLE
            assert proxies[2].stage_value == 0

            controller.step(inputs, admit_fn=_always_admit, stage_admit_fn=stage_admit)
        finally:
            logger.remove(sink_id)

        assert stage_admit.asked == [2, 2]
        assert controller.stage_refusals == 2
        assert controller.stage_grants_issued == 0
        refusal_lines = [m for m in messages if "stage grant for process 2 refused" in m]
        assert len(refusal_lines) == 1

    def test_the_tail_overlap_runs_only_without_a_stage_admission(self) -> None:
        """No stage admission keeps the tail-overlap handoff; a stage admission turns it off."""
        for stage_admit_fn, expected_tail_grants in ((None, 1), (_never_admit, 0)):
            controller = _controller(slot_cap=1, tail=True)
            controller.register(1, _StubProxy(with_stage=True))
            controller.register(2, _StubProxy(with_stage=True))
            controller.step(
                _inputs(staged=(ClearanceWaiter(process_id=1, priority=0, job_id="job-a"),)),
                admit_fn=_always_admit,
                stage_admit_fn=stage_admit_fn,
            )
            result = controller.step(
                _inputs(staged=(ClearanceWaiter(process_id=2, priority=1),), active=(_tailing(),)),
                admit_fn=_always_admit,
                stage_admit_fn=stage_admit_fn,
            )
            assert controller.tail_overlap_grant_count == expected_tail_grants
            assert result.cleared_process_ids == ((2,) if expected_tail_grants else ())
            if stage_admit_fn is not None:
                assert sum(controller.tail_overlap_denial_counts.values()) == 0
                assert controller.stage_refusals == 1

    def test_a_staged_grant_holds_no_sampling_slot(self) -> None:
        """With one slot and a staged waiter, a different idle waiter can still be sample-cleared."""
        controller = _controller(slot_cap=1, tail=False)
        proxies = _one_sampling(controller, (2, 3))
        controller.step(
            _inputs(staged=(_job_waiter(2, 1),), active=(_sampler(1),)),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )
        assert controller.grant_state(2) is GrantState.STAGED

        result = controller.step(
            _inputs(staged=(_job_waiter(2, 2), _job_waiter(3, 1))),
            admit_fn=_always_admit,
            stage_admit_fn=_always_admit,
        )
        assert result.cleared_process_ids == (3,)
        assert controller.grant_state(3) is GrantState.CLEARED
        assert controller.grant_state(2) is GrantState.STAGED
        assert proxies[2].clearance_value == 0
        assert controller.held_grant_count == 1


class TestRemainingSamplingEstimate:
    """The scheduler's remaining-time estimate, built from the step position and the first-step timestamp."""

    def _scheduler(self) -> InferenceScheduler:
        return make_testable_process_manager()._inference_scheduler

    def _sampling_process(
        self,
        *,
        current: int | None,
        total: int | None,
        first_step_at: float | None,
    ) -> HordeProcessInfo:
        process_info = make_mock_process_info(1, state=HordeProcessState.INFERENCE_STARTING)
        process_info.last_current_step = current
        process_info.last_total_steps = total
        process_info.current_first_step_at = first_step_at
        return process_info

    def test_extrapolates_the_jobs_own_step_rate(self) -> None:
        """Half a 20-step job in 5 seconds leaves about 5 seconds of sampling."""
        scheduler = self._scheduler()
        scheduler._clock = lambda: 105.0
        process_info = self._sampling_process(current=10, total=20, first_step_at=100.0)
        assert scheduler._remaining_sampling_seconds(process_info) == 5.0

    def test_withholds_an_estimate_early_in_the_loop(self) -> None:
        """Below the minimum progress the rate is dominated by loop entry, so no estimate is offered."""
        scheduler = self._scheduler()
        scheduler._clock = lambda: 101.0
        process_info = self._sampling_process(current=1, total=20, first_step_at=100.0)
        assert scheduler._remaining_sampling_seconds(process_info) is None

    def test_withholds_an_estimate_without_a_reported_position(self) -> None:
        """A process that has reported no step position yields nothing to extrapolate from."""
        scheduler = self._scheduler()
        process_info = self._sampling_process(current=None, total=None, first_step_at=100.0)
        assert scheduler._remaining_sampling_seconds(process_info) is None

    def test_saturated_final_step_reads_as_no_time_left(self) -> None:
        """A sampler sitting on its final step has nothing left to extrapolate: the handoff is due now."""
        scheduler = self._scheduler()
        scheduler._clock = lambda: 110.0
        process_info = self._sampling_process(current=20, total=20, first_step_at=100.0)
        assert scheduler._remaining_sampling_seconds(process_info) == 0.0


class TestIncomingLoadEstimate:
    """The measured weight-upload cost the handoff window is sized from."""

    def test_median_of_recent_uploads_per_card(self) -> None:
        """Only GPU-upload phases count, and the card's own uploads answer for it."""
        process_map = ProcessMap()
        process_map[1] = make_mock_process_info(1, device_index=0)
        process_map.on_job_metrics(
            1,
            JobPhaseMetrics(
                model_loads=[
                    ModelLoadEvent(model_name="m", phase="disk_to_ram", duration_seconds=30.0, timestamp=1.0),
                    ModelLoadEvent(model_name="m", phase="ram_to_vram", duration_seconds=4.0, timestamp=2.0),
                    ModelLoadEvent(model_name="m", phase="ram_to_vram", duration_seconds=6.0, timestamp=3.0),
                ],
            ),
        )
        assert process_map.recent_vram_load_seconds(0) == 5.0
        assert process_map.recent_vram_load_seconds(1) is None

    def test_no_observed_upload_reads_as_unmeasured(self) -> None:
        """A job that found its weights resident reports no upload, so the card stays unmeasured."""
        process_map = ProcessMap()
        process_map[1] = make_mock_process_info(1, device_index=0)
        process_map.on_job_metrics(1, JobPhaseMetrics())
        assert process_map.recent_vram_load_seconds(0) is None


class _SampleStageFake:
    """A minimal stand-in for the sampler child, exposing only what ``_run_sample_stage`` touches in dry run.

    Anything the stage reaches for beyond this raises, so the test states the stage's real dependency
    surface rather than tolerating a half-mocked process.
    """

    process_id = 3
    process_launch_identifier = 1
    _dry_run_skip_inference = True
    _sampling_window_with_lease_wait = HordeInferenceProcess._sampling_window_with_lease_wait

    def __init__(self, lease: ClearanceLeaseProxy) -> None:
        self._gpu_sampling_lease = lease
        self._last_progress_step_seen: int | None = None
        self._nonadvancing_progress_repeats = 0
        self.messages: list[object] = []
        self.process_message_queue = SimpleNamespace(put=self.messages.append)
        self.states: list[HordeProcessState] = []
        self.retained_weights_evicted_reports = 0

    def send_process_state_change_message(self, process_state: HordeProcessState, info: str = "") -> None:
        self.states.append(process_state)

    def send_stage_job_metrics_message(
        self, job_id: str, *, stage: object, sampling_window: SamplingWindow | None = None
    ) -> None:
        return None

    @staticmethod
    def _make_dummy_latent_bytes() -> bytes:
        return b"latent"

    def report_retained_weights_evicted(self) -> None:
        """Record the post-result residency correction the stage sends; its content is tested elsewhere."""
        self.retained_weights_evicted_reports += 1


class TestDisaggregatedSampleStageGrant:
    """A pinned sampler's every disaggregated stage waits for its own grant, exactly as a whole job does.

    The proxy's per-job flag latches on the first acquire and is cleared only by ``begin_job``. A sample
    stage that never called it left the sampler blocking once, on its first stage, and passing straight
    through on every stage after: the parent's grants stopped bracketing the denoise loops they price, and
    every later window sampled unpriced.
    """

    def _run_stage(self, fake: _SampleStageFake, monkeypatch: pytest.MonkeyPatch) -> None:
        """Drive one dry-run sample stage over a single slice against the fake sampler."""
        import horde_worker_regen.reference_helper as reference_helper

        monkeypatch.setattr(reference_helper, "ensure_offline_reference_manager", lambda: None)
        message = SimpleNamespace(slices=[SimpleNamespace(job_id=str(uuid.uuid4()))])
        HordeInferenceProcess._run_sample_stage(fake, message)  # type: ignore[arg-type]

    def test_each_stage_waits_for_its_own_grant(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After a stage consumes its grant, the next stage blocks again instead of passing through."""
        clearance = _FakeSemaphore(1, bound=1)  # the parent has granted the first window
        lease = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        fake = _SampleStageFake(lease)

        self._run_stage(fake, monkeypatch)
        assert lease.acquire(True, 0.0) is True  # the stage's own sample takes the granted permit
        assert clearance.value == 0

        self._run_stage(fake, monkeypatch)
        # No permit is available now, so the second stage's sample cannot proceed without a fresh grant.
        assert lease.acquire(True, 0.0) is False

    def test_a_multi_slice_batch_consumes_one_grant(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One control message is one window: slices after the first pass through rather than waiting again."""
        import horde_worker_regen.reference_helper as reference_helper

        monkeypatch.setattr(reference_helper, "ensure_offline_reference_manager", lambda: None)
        clearance = _FakeSemaphore(1, bound=1)
        lease = ClearanceLeaseProxy(clearance=clearance, done=_FakeSemaphore())
        fake = _SampleStageFake(lease)
        message = SimpleNamespace(
            slices=[SimpleNamespace(job_id=str(uuid.uuid4())) for _ in range(3)],
        )

        HordeInferenceProcess._run_sample_stage(fake, message)  # type: ignore[arg-type]

        assert lease.acquire(True, 0.0) is True
        assert lease.acquire(True, 0.0) is True  # a sibling slice never waits for a second grant
        assert clearance.value == 0

    def test_the_stage_primes_before_waiting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The sampler reports ``INFERENCE_PRIMED`` before it can block, so the parent sees a staged waiter."""
        fake = _SampleStageFake(ClearanceLeaseProxy(clearance=_held_empty_clearance(), done=_FakeSemaphore()))

        self._run_stage(fake, monkeypatch)

        assert fake.states[0] == HordeProcessState.INFERENCE_PRIMED
