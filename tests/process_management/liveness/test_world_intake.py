"""The dispatch world's intake through the production popper, on a host whose two cards are configured differently.

A row here attaches a real ``JobPopper`` to the world and takes every job through it, so the pop gates, the
megapixelstep pause and the offer stages are production's. A job source returns work only for the models and
sizes listed in each request, as the horde does.

The host is a 24 GB card with one lane beside a 16 GB card with three lanes that hosts safety. Supply is
unlimited for a large class and a small class. Dispatch runs the large class on the 24 GB card only, because the
16 GB card's weight budget, with safety's footprint reserved, is below the large class's weights.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import pytest
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopRequest, ImageGenerateJobPopResponse

from horde_worker_regen.process_management.jobs.job_popper import JobPopper
from horde_worker_regen.process_management.simulation._canned_scenarios import GeneratingJobSource, SoakImageTemplate
from tests.process_management.liveness._dispatch_world import (
    _CARD_24GB,
    _FLUX,
    _SDXL,
    CardSettings,
    _DispatchWorld,
)

pytestmark = pytest.mark.closed_loop

_TICK_SECONDS = 2.0
_POP_CYCLES_PER_TICK = 2
"""The popper's loop runs about once a second, so a two-second tick holds two cycles."""
_RUN_TICKS = 900
"""Half an hour of world time, about a hundred large jobs at the large card's pace."""

_LARGE_CARD = 0
_SMALL_CARD = 1
_CARD_PIXELS = {_LARGE_CARD: 4 * 1024 * 1024, _SMALL_CARD: 4 * 1024 * 1024}
_CARD_TOTALS_MB = {_LARGE_CARD: 24576.0, _SMALL_CARD: 16384.0}
_BOTH_CLASSES = frozenset({_FLUX.name, _SDXL.name})
_SMALL_CLASS_ONLY = frozenset({_SDXL.name})
_SUMMED_INTAKE_BUDGET = 4
"""One job for the large card (queue size 0, one thread) and three for the small card (queue size 2, one thread)."""

_LARGE_TEMPLATE = SoakImageTemplate(model=_FLUX.name, width=1024, height=1024, steps=4, weight=2.0)
"""25 effective megapixelsteps a job, a typical figure for a large-model job."""
_SMALL_TEMPLATE = SoakImageTemplate(model=_SDXL.name, width=1024, height=1024, steps=25)
"""26 effective megapixelsteps a job."""
_SAMPLE_SECONDS = {_FLUX.name: 12.0, _SDXL.name: 5.0}
"""Sampling seconds per job of each class, so a large job outlasts two small ones."""

_BUSY_FLOOR = 0.8
"""The minimum share of the run in which a card with unlimited supply for its classes has a job in progress."""
_MEGAPIXELSTEP_WAIT = "megapixelstep_wait"


class _SecondsByModel(Mapping[str, float]):
    """Sampling seconds per job id, looked up from the job's model, because the popper mints the job ids."""

    def __init__(self, world: _DispatchWorld) -> None:
        self._world = world
        self.timed_job_ids: set[str] = set()

    def __getitem__(self, job_id: str) -> float:
        for job in self._world.job_tracker.jobs_pending_inference:
            if str(job.id_) == job_id and job.model in _SAMPLE_SECONDS:
                self.timed_job_ids.add(job_id)
                return _SAMPLE_SECONDS[job.model]
        raise KeyError(job_id)

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


class _RecordingSource(GeneratingJobSource):
    """A generating source that records the models listed in each request."""

    def __init__(self) -> None:
        super().__init__([_LARGE_TEMPLATE, _SMALL_TEMPLATE], seed=7)
        self.requests: list[frozenset[str]] = []

    def next_pop_response(self, pop_request: ImageGenerateJobPopRequest | None = None) -> ImageGenerateJobPopResponse:
        """Record the request's models, then return a job as the generating source does."""
        if pop_request is not None:
            self.requests.append(frozenset(pop_request.models))
        return super().next_pop_response(pop_request)


@dataclass(frozen=True)
class _Run:
    """Represents the per-card figures recorded over one run of the host."""

    busy_ticks: dict[int, int]
    """The number of ticks at whose end each card had a job in progress."""
    idle_ticks: dict[int, int]
    idle_behind_other_card_work_ticks: dict[int, int]
    """The number of ticks at whose end each card was idle and every waiting job was of a class that dispatch
    runs only on the other card."""
    idle_at_the_pause_ticks: dict[int, int]
    """The number of ticks at whose end each card was idle and the tick's last pop cycle ended at the
    megapixelstep pause."""
    models_run: dict[int, set[str]]
    large_jobs_run: dict[int, int]
    requests: list[frozenset[str]]
    """The models listed in each request sent by the popper."""
    most_jobs_held: int
    pops_sent_after_a_pause: int
    """The number of ticks in which a request went out although the tick before ended at the megapixelstep pause."""
    every_job_timed_by_class: bool
    """Whether every job that ran took the sampling seconds this module sets for the job's class."""
    ticks: int

    def busy_share(self, card: int) -> float:
        """The share of the run in which ``card`` had a job in progress."""
        return self.busy_ticks[card] / self.ticks

    def idle_behind_other_card_work_share(self, card: int) -> float:
        """The share of the run in which ``card`` was idle with only the other card's work waiting."""
        return self.idle_behind_other_card_work_ticks[card] / self.ticks

    def idle_at_the_pause_share(self, card: int) -> float:
        """The share of the idle ticks of ``card`` that ended at the megapixelstep pause, or 0.0 without idle ticks."""
        if self.idle_ticks[card] == 0:
            return 0.0
        return self.idle_at_the_pause_ticks[card] / self.idle_ticks[card]


def _mixed_card_world(*, small_card_lists_large: bool) -> _DispatchWorld:
    """Build the host, with the small card's config listing the large class or leaving it out.

    The large card has queue size 0 and the small card queue size 2, so their intake budgets are one job and
    three jobs. Each card samples one job at a time, so the worker samples two.
    """
    return _DispatchWorld(
        card=_CARD_24GB,
        lane_count=4,
        max_threads=2,
        queue_depth=1,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
        card_max_pixels=_CARD_PIXELS,
        card_total_mb=_CARD_TOTALS_MB,
        card_settings={
            _LARGE_CARD: CardSettings(lanes=1, queue_size=0, max_threads=1, max_power=64, served_models=_BOTH_CLASSES),
            _SMALL_CARD: CardSettings(
                lanes=3,
                queue_size=2,
                max_threads=1,
                max_power=64,
                served_models=_BOTH_CLASSES if small_card_lists_large else _SMALL_CLASS_ONLY,
            ),
        },
        safety_card_index=_SMALL_CARD,
    )


async def _run(world: _DispatchWorld) -> _Run:
    """Feed the world through the popper for the whole run and record how each card spent it."""
    source = _RecordingSource()
    world.attach_popper(source)
    seconds = _SecondsByModel(world)
    world.sample_seconds_by_job = seconds
    runs_on = {_LARGE_CARD: _BOTH_CLASSES, _SMALL_CARD: _SMALL_CLASS_ONLY}
    busy = dict.fromkeys(_CARD_PIXELS, 0)
    idle = dict.fromkeys(_CARD_PIXELS, 0)
    idle_behind_other = dict.fromkeys(_CARD_PIXELS, 0)
    idle_at_the_pause = dict.fromkeys(_CARD_PIXELS, 0)
    jobs_run: dict[int, dict[str, str]] = {card: {} for card in _CARD_PIXELS}
    most_jobs_held = 0
    pops_sent_after_a_pause = 0
    gate: str | None = None
    for _ in range(_RUN_TICKS):
        gate_before = gate
        requests_before = len(source.requests)
        for _cycle in range(_POP_CYCLES_PER_TICK):
            gate = await world.pop_cycle()
        if gate_before == _MEGAPIXELSTEP_WAIT and len(source.requests) > requests_before:
            pops_sent_after_a_pause += 1
        most_jobs_held = max(most_jobs_held, len(world.job_tracker.jobs_pending_inference))
        await world.step()
        in_progress = set(world.job_tracker.jobs_in_progress)
        waiting = [job for job in world.job_tracker.jobs_pending_inference if job not in in_progress]
        for card in _CARD_PIXELS:
            on_card = world.scheduler._jobs_in_progress_on_card(card)
            jobs_run[card].update({str(job.id_): str(job.model) for job in on_card})
            if on_card:
                busy[card] += 1
                continue
            idle[card] += 1
            if gate == _MEGAPIXELSTEP_WAIT:
                idle_at_the_pause[card] += 1
            if waiting and not any(job.model in runs_on[card] for job in waiting):
                idle_behind_other[card] += 1
    ran_ids = {job_id for jobs in jobs_run.values() for job_id in jobs}
    return _Run(
        busy_ticks=busy,
        idle_ticks=idle,
        idle_behind_other_card_work_ticks=idle_behind_other,
        idle_at_the_pause_ticks=idle_at_the_pause,
        models_run={card: set(jobs.values()) for card, jobs in jobs_run.items()},
        large_jobs_run={
            card: sum(1 for model in jobs.values() if model == _FLUX.name) for card, jobs in jobs_run.items()
        },
        requests=source.requests,
        most_jobs_held=most_jobs_held,
        pops_sent_after_a_pause=pops_sent_after_a_pause,
        every_job_timed_by_class=ran_ids <= seconds.timed_job_ids,
        ticks=_RUN_TICKS,
    )


async def test_the_popper_feeds_the_small_card_when_its_config_leaves_the_large_class_out() -> None:
    """With the large class left out of the small card's config, the small card stays busy on the small class."""
    run = await _run(_mixed_card_world(small_card_lists_large=False))

    assert run.every_job_timed_by_class
    assert run.models_run[_SMALL_CARD] == {_SDXL.name}
    assert run.large_jobs_run[_LARGE_CARD] > 0
    assert run.busy_share(_SMALL_CARD) >= _BUSY_FLOOR
    assert run.idle_behind_other_card_work_share(_SMALL_CARD) < 0.02
    assert _SMALL_CLASS_ONLY in run.requests, "a pop scoped to the small card lists only the small class"
    assert run.most_jobs_held <= _SUMMED_INTAKE_BUDGET


async def test_the_megapixelstep_pause_runs_in_world_time() -> None:
    """The pause holds intake at most ticks of a saturated run, and it elapses in world seconds.

    Each pause lasts tens of seconds. The whole run takes less wall time than one pause, so a pause timed on
    the wall clock would not release a single pop.
    """
    world = _mixed_card_world(small_card_lists_large=False)
    run = await _run(world)

    held_at_the_pause = sum(1 for gate in world.pop_gates.values() if gate == _MEGAPIXELSTEP_WAIT)
    assert held_at_the_pause > _RUN_TICKS // 2
    assert run.pops_sent_after_a_pause >= 20


async def test_a_card_is_fed_when_its_config_lists_a_class_too_large_for_it() -> None:
    """A card whose config lists a class that dispatch does not run on it still receives jobs for its other class.

    The offer and the popper's under-fed card test subtract the fixed safety reservation, as dispatch does. A pop
    scoped to the small card then does not list the large class. Without the reservation, large jobs fetched
    by the small card's pops wait for the large card and hold the intake gates while the small card is idle.
    """
    run = await _run(_mixed_card_world(small_card_lists_large=True))

    if run.large_jobs_run[_SMALL_CARD] != 0:
        pytest.fail("precondition: dispatch keeps the large class off the small card")
    assert _BOTH_CLASSES in run.requests, "precondition: the large card's pops list both classes"
    assert _SMALL_CLASS_ONLY in run.requests, "a pop scoped to the small card lists only the small class"
    assert run.idle_behind_other_card_work_share(_SMALL_CARD) < 0.05
    assert run.busy_share(_SMALL_CARD) >= _BUSY_FLOOR


async def test_the_large_card_is_fed_while_the_small_card_holds_a_full_queue() -> None:
    """The large card stays busy on a host whose small card has a full queue of the small class.

    Each card's megapixelstep pause counts that card's work against that card's budget. The small card's two
    queued jobs are over its budget and pause its pops only. Counted against the summed budget, the same two jobs
    pause every pop, and the large card is busy for less than 60% of the run.
    """
    run = await _run(_mixed_card_world(small_card_lists_large=False))

    if run.busy_share(_LARGE_CARD) < _BUSY_FLOOR and run.idle_at_the_pause_share(_LARGE_CARD) < 0.5:
        pytest.fail("the large card is idle for a reason other than the megapixelstep pause")
    assert run.busy_share(_LARGE_CARD) >= _BUSY_FLOOR
    assert run.busy_share(_SMALL_CARD) >= _BUSY_FLOOR
    assert run.large_jobs_run[_SMALL_CARD] == 0
    assert run.most_jobs_held <= _SUMMED_INTAKE_BUDGET


async def test_a_summed_megapixelstep_pause_idles_the_large_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the gates counting the whole queue against the summed budgets, the large card is idle at the pause.

    The control for the row above. It turns per-card intake off on the same host, and the large card falls
    below the busy floor with most of its idle ticks ending at the megapixelstep pause.
    """
    monkeypatch.setattr(JobPopper, "_per_card_intake", property(lambda _popper: False))
    run = await _run(_mixed_card_world(small_card_lists_large=False))

    assert run.busy_share(_LARGE_CARD) < 0.6
    assert run.idle_at_the_pause_share(_LARGE_CARD) > 0.9
