"""The dispatch world's intake through the production popper, on a host whose two cards are configured differently.

A row here attaches a real ``JobPopper`` to the world and takes every job through it, so the pop gates, the
megapixelstep pause and the offer stages are production's. A job source returns work only for the models and
sizes listed in each request, as the horde does.

The host is a 24 GB card with one lane beside a 16 GB card with three lanes that hosts safety. Supply is
unlimited for a large class and a small class. Dispatch runs the large class on the 24 GB card only, because the
16 GB card's weight budget, with safety's footprint reserved, is below the large class's weights.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import pytest
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopRequest, ImageGenerateJobPopResponse

from horde_worker_regen.process_management.ipc.messages import HordeProcessState
from horde_worker_regen.process_management.jobs.job_popper import JobPopper
from horde_worker_regen.process_management.scheduling.governance.preload_admission import AdmissionDecision
from horde_worker_regen.process_management.scheduling.governance.whole_card import _MIN_HOLD_SECONDS, DominanceRung
from horde_worker_regen.process_management.scheduling.ledgers.retention import RETENTION_STALE_HOLD_SECONDS
from horde_worker_regen.process_management.scheduling.slot_duty import SlotDutyBucket
from horde_worker_regen.process_management.simulation._canned_scenarios import (
    GeneratingJobSource,
    SoakImageTemplate,
    make_empty_pop_response,
    make_job_from_template,
)
from tests.process_management.liveness._dispatch_world import (
    _CARD_8GB,
    _CARD_16GB,
    _CARD_24GB,
    _FLUX,
    _SD15,
    _SDXL,
    CardSettings,
    _CardClass,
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
_SAMPLE_SECONDS = {_FLUX.name: 12.0, _SDXL.name: 5.0, _SD15.name: 5.0}
"""Sampling seconds per job of each class, so a large job outlasts two small ones."""
_MOST_JOBS_HELD = _SUMMED_INTAKE_BUDGET + 1
"""The summed budget plus the one standby job that the large card takes while its only lane is busy."""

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
    assert run.most_jobs_held <= _MOST_JOBS_HELD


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
    assert run.most_jobs_held <= _MOST_JOBS_HELD


async def test_a_summed_megapixelstep_pause_idles_the_large_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the gates counting the whole queue against the summed budgets, the large card is idle at the pause.

    The control for the row above. It turns per-card intake off on the same host, and the large card falls
    below the busy floor with most of its idle ticks ending at the megapixelstep pause.
    """
    monkeypatch.setattr(JobPopper, "_per_card_intake", property(lambda _popper: False))
    run = await _run(_mixed_card_world(small_card_lists_large=False))

    assert run.busy_share(_LARGE_CARD) < 0.6
    assert run.idle_at_the_pause_share(_LARGE_CARD) > 0.9


_ONE_LANE_TICK_SECONDS = 1.0
_ONE_LANE_ROUND_TRIP_SECONDS = 2.0
"""World seconds between a pop request and its response on the one-lane host."""
_ONE_LANE_TICKS = 600
_ONE_LANE_TEMPLATE = SoakImageTemplate(model=_SD15.name, width=512, height=512, steps=25)
"""A job served by both cards at the world's default ``max_power``."""


@dataclass(frozen=True)
class _OneLaneRun:
    """Represents how a one-lane card with ``queue_size`` 0 spent a run whose pops take a round trip."""

    busy_share: float
    """The share of ticks that ended with a job in progress on the card."""
    jobs_run: int
    most_jobs_held: int
    median_wait_seconds: float
    """The median time a job waited between its pop and its dispatch."""


async def _one_lane_run(card: _CardClass, *, standby: bool) -> _OneLaneRun:
    """Run a card with one lane and ``queue_size`` 0 on unlimited supply of one class, through the popper."""
    world = _DispatchWorld(
        card=card,
        lane_count=1,
        max_threads=1,
        queue_depth=0,
        closed_loop=True,
        tick_seconds=_ONE_LANE_TICK_SECONDS,
        service_contexts=True,
    )
    world._runtime_config.bridge_data.standby_job_when_busy = standby
    world.attach_popper(
        GeneratingJobSource([_ONE_LANE_TEMPLATE], seed=7),
        round_trip_seconds=_ONE_LANE_ROUND_TRIP_SECONDS,
    )
    world.sample_seconds_by_job = _SecondsByModel(world)
    busy_ticks = 0
    most_jobs_held = 0
    dispatched_at: dict[str, float] = {}
    for _ in range(_ONE_LANE_TICKS):
        await world.pop_cycle()
        most_jobs_held = max(most_jobs_held, len(world.job_tracker.jobs_pending_inference))
        await world.step()
        in_progress = world.job_tracker.jobs_in_progress
        busy_ticks += 1 if in_progress else 0
        for job in in_progress:
            dispatched_at.setdefault(str(job.id_), world.now)
    waits = [dispatched - world.popped_at[job_id] for job_id, dispatched in dispatched_at.items()]
    return _OneLaneRun(
        busy_share=busy_ticks / _ONE_LANE_TICKS,
        jobs_run=len(dispatched_at),
        most_jobs_held=most_jobs_held,
        median_wait_seconds=statistics.median(waits) if waits else 0.0,
    )


_ONE_LANE_CARDS = [pytest.param(_CARD_24GB, id="24gb"), pytest.param(_CARD_8GB, id="8gb")]


@pytest.mark.parametrize("card", _ONE_LANE_CARDS)
async def test_a_one_lane_card_takes_its_next_job_before_the_running_one_ends(card: _CardClass) -> None:
    """A card with one lane and ``queue_size`` 0 stays busy when each pop takes a two second round trip.

    The popper requests one job past the card's budget when the running job is expected to end within a
    request's round trip plus the pop interval. The job arrives about when the lane frees, so the card holds
    two jobs at most and a job typically waits a few seconds for its dispatch.
    """
    run = await _one_lane_run(card, standby=True)

    assert run.busy_share >= 0.9
    assert run.most_jobs_held <= 2
    assert run.median_wait_seconds <= _ONE_LANE_ROUND_TRIP_SECONDS + 2 * _ONE_LANE_TICK_SECONDS


@pytest.mark.parametrize("card", _ONE_LANE_CARDS)
async def test_a_one_lane_card_idles_for_a_round_trip_per_job_with_the_standby_job_off(card: _CardClass) -> None:
    """With ``standby_job_when_busy`` off, the card requests its next job only after the lane frees.

    The control for the row above. Each five second job is followed by the request's round trip with the card
    idle, and the card does not hold a second job.
    """
    run = await _one_lane_run(card, standby=False)

    assert run.busy_share < 0.75
    assert run.most_jobs_held == 1


_CONTROL_TICKS = 450
_EQUAL_CARD_SETTINGS = CardSettings(
    lanes=2, queue_size=1, max_threads=1, max_power=64, served_models=_SMALL_CLASS_ONLY
)


async def _busy_shares(
    world: _DispatchWorld,
    cards: tuple[int | None, ...],
    template: SoakImageTemplate,
) -> dict[int | None, float]:
    """Feed ``world`` one job class through the popper and return the share of ticks in which each card had a job.

    A card of None stands for a single-card worker, which does not route by card.
    """
    world.attach_popper(GeneratingJobSource([template], seed=7))
    world.sample_seconds_by_job = _SecondsByModel(world)
    busy = dict.fromkeys(cards, 0)
    for _ in range(_CONTROL_TICKS):
        for _cycle in range(_POP_CYCLES_PER_TICK):
            await world.pop_cycle()
        await world.step()
        for card in cards:
            on_card = (
                world.job_tracker.jobs_in_progress if card is None else world.scheduler._jobs_in_progress_on_card(card)
            )
            if on_card:
                busy[card] += 1
    return {card: ticks / _CONTROL_TICKS for card, ticks in busy.items()}


async def test_two_equal_cards_keep_the_summed_gates_and_both_stay_busy() -> None:
    """Two cards with one profile share a union offer and the summed intake gates, and both are fed."""
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=4,
        max_threads=2,
        queue_depth=1,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
        card_max_pixels=dict.fromkeys((0, 1), 4 * 1024 * 1024),
        card_total_mb=dict.fromkeys((0, 1), _CARD_16GB.total_mb),
        card_settings={0: _EQUAL_CARD_SETTINGS, 1: _EQUAL_CARD_SETTINGS},
        safety_card_index=1,
    )

    shares = await _busy_shares(world, (0, 1), _SMALL_TEMPLATE)

    assert world.popper is not None
    assert world.popper._per_card_intake is False
    assert shares[0] >= _BUSY_FLOOR
    assert shares[1] >= _BUSY_FLOOR


async def test_a_single_card_stays_busy_through_the_popper() -> None:
    """One card takes every job through the summed gates, which on one card are that card's budgets."""
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=1,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
    )

    shares = await _busy_shares(world, (None,), _ONE_LANE_TEMPLATE)

    assert world.popper is not None
    assert world.popper._per_card_intake is False
    assert shares[None] >= _BUSY_FLOOR


_REENTRY_COOLDOWN_SECONDS = 180
"""The residency cooldown of the re-entry row, which the re-entry cooldown inherits."""
_REENTRY_ROW_TICKS = 600
"""The maximum number of ticks for the re-entry row. It stops earlier, once the cooldown has passed and the large class
is requested again."""
_REENTRY_TAIL_SECONDS = 60.0
"""How long the re-entry row runs past the cooldown, to see the large class requested again."""
_UNLIMITED_LARGE_JOBS = 10_000
_SMALL_JOBS_BEFORE_THE_GRANT = 4
"""The number of small jobs taken by the worker before the grant, so one lane is serving the small class."""
_SMALL_JOBS_IN_THE_COOLDOWN_FLOOR = 15
"""The minimum number of small jobs taken by the worker during the cooldown. A job samples for five seconds."""


class _BurstSource(GeneratingJobSource):
    """A source with a counted supply of the large class and unlimited supply of the small class.

    It returns a large job while the count lasts and the request lists the large class. Otherwise it returns a
    small job when the request lists the small class. It records the world time and the models of each request.
    """

    def __init__(self, world: _DispatchWorld, *, small_template: SoakImageTemplate) -> None:
        super().__init__([_LARGE_TEMPLATE, small_template], seed=7)
        self._world = world
        self._small_template = small_template
        self.large_jobs_left = 0
        self.requests: list[tuple[float, frozenset[str]]] = []
        self.small_jobs_sent_at: list[float] = []

    def next_pop_response(self, pop_request: ImageGenerateJobPopRequest | None = None) -> ImageGenerateJobPopResponse:
        """Record the request, then return a large job if possible, else a small job, else an empty response."""
        if pop_request is None:
            return make_empty_pop_response()
        models = frozenset(pop_request.models)
        self.requests.append((self._world.now, models))
        if self.large_jobs_left > 0 and _FLUX.name in models:
            self.large_jobs_left -= 1
            return make_job_from_template(_LARGE_TEMPLATE)
        if self._small_template.model in models:
            self.small_jobs_sent_at.append(self._world.now)
            return make_job_from_template(self._small_template)
        return make_empty_pop_response()


async def test_a_released_teardown_model_is_not_requested_again_inside_the_reentry_cooldown() -> None:
    """After a teardown residency is released, the large class stays out of the requests for the cooldown.

    A 16 GB card serves the small class on one lane while the large model's weights sit in RAM on the other lane
    under a teardown residency whose jobs have drained. The residency is released with small jobs waiting, and
    the weights stay on their lane. The horde has large jobs from then on. A request that lists the large class
    at that point fetches a job that tears the card down again seconds after the release. The re-entry cooldown
    opens at the release instead, so the worker serves the small class for the cooldown and requests the large
    class again once it has passed.

    The row records the grant on the ledger directly. In the world a waiting job's load takes the residency's lane
    in the tick of the release, whereas a live worker runs pop cycles between the release and that load.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=2,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
        cooldown_seconds=_REENTRY_COOLDOWN_SECONDS,
        high_performance_mode=True,
    )
    source = _BurstSource(world, small_template=_ONE_LANE_TEMPLATE)
    world.attach_popper(source)
    world.sample_seconds_by_job = _SecondsByModel(world)
    ledger = world.scheduler._whole_card_ledger

    granted = False
    released_at: float | None = None
    held_again_at: float | None = None
    small_jobs_waiting_at_release = 0
    for _ in range(_REENTRY_ROW_TICKS):
        for _cycle in range(_POP_CYCLES_PER_TICK):
            await world.pop_cycle()
        await world.step()
        if not granted:
            free_lanes = [
                lane_id
                for lane_id in world.inference_lane_ids()
                if world._process_map[lane_id].loaded_horde_model_name is None
            ]
            if len(source.small_jobs_sent_at) >= _SMALL_JOBS_BEFORE_THE_GRANT and free_lanes:
                granted = True
                world.seed_resident(free_lanes[0], _FLUX, in_vram=False)
                world._process_map[free_lanes[0]].last_process_state = HordeProcessState.WAITING_FOR_JOB
                ledger.record_grant(
                    None,
                    model=_FLUX.name,
                    forecast=None,
                    cooldown_until=world.now + _TICK_SECONDS,
                    now=world.now,
                    rung=DominanceRung.CANNOT_CO_RESIDE,
                )
            continue
        teardown_held = any(state.model == _FLUX.name for _card, state in ledger.teardown_held())
        if released_at is None:
            if not teardown_held:
                released_at = world.now
                small_jobs_waiting_at_release = len(world.job_tracker.jobs_pending_inference)
                source.large_jobs_left = _UNLIMITED_LARGE_JOBS
            continue
        if teardown_held and held_again_at is None:
            held_again_at = world.now
        if world.now > released_at + _REENTRY_COOLDOWN_SECONDS + _REENTRY_TAIL_SECONDS:
            break

    if released_at is None:
        pytest.fail(f"precondition: the teardown residency was granted and released. {world.state_dump()}")
    if small_jobs_waiting_at_release == 0:
        pytest.fail(f"precondition: small jobs wait at the release, so the worker is not idle. {world.state_dump()}")
    cooldown_ends_at = released_at + _REENTRY_COOLDOWN_SECONDS
    listed_inside = [
        at - released_at
        for at, models in source.requests
        if released_at < at < cooldown_ends_at and _FLUX.name in models
    ]
    assert not listed_inside, (
        f"the large class was requested {listed_inside[0]:.0f}s after its residency was released, inside the "
        f"{_REENTRY_COOLDOWN_SECONDS}s re-entry cooldown. {world.state_dump()}"
    )
    assert held_again_at is None or held_again_at >= cooldown_ends_at, (
        f"the card was torn down for the large class again {held_again_at - released_at:.0f}s after the release."
    )
    small_jobs_inside = sum(1 for at in source.small_jobs_sent_at if released_at < at < cooldown_ends_at)
    assert small_jobs_inside >= _SMALL_JOBS_IN_THE_COOLDOWN_FLOOR, (
        f"the worker took {small_jobs_inside} small jobs during the cooldown, so the card did not stay in use. "
        f"{world.state_dump()}"
    )
    assert any(at >= cooldown_ends_at and _FLUX.name in models for at, models in source.requests), (
        f"the large class was not requested again after the cooldown passed. {world.state_dump()}"
    )


_DRAINED_ROW_TICKS = 400
"""The maximum number of ticks for the drained-residency row. It stops earlier, once the re-entry cooldown has
passed."""
_LARGE_JOBS_IN_THE_RESIDENCY = 2
"""The number of large jobs offered by the horde for the residency. The second is taken under the residency's claim, so
the claim still stands when the residency drains."""
_HEAD_DISPATCH_SECONDS_AFTER_THE_DRAIN = 4 * _TICK_SECONDS
"""The maximum delay from the end of the last large job to the dispatch of the waiting small job. The release
regrows the lane stopped by the residency, and the small job dispatches onto a lane without its model."""


async def test_a_drained_teardown_residency_yields_to_the_small_job_queued_behind_it() -> None:
    """A teardown residency that has served its jobs is released for the small job that waits behind it.

    A 16 GB card serves the small class through the production popper. The horde then has two large jobs. The
    first takes the card under a teardown residency while a small job waits behind it, and the second arrives
    under the residency's claim. When the second ends, the residency's cooldown has 180 s left and its minimum
    hold window is still open. The small job's model is not loaded, and that model cannot load while the
    residency stands. The residency has run its jobs, so it is released on the pass that follows its drain, within the
    tick in which the last large job ends. The small job then dispatches, and the stall classifier does not report it
    as parked behind the residency.

    The horde has large jobs again from the release on. The re-entry cooldown opens at the release, so the large
    class stays out of the requests and the card is not torn down for it again until the cooldown has passed.
    """
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=2,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
        cooldown_seconds=_REENTRY_COOLDOWN_SECONDS,
        high_performance_mode=True,
    )
    source = _BurstSource(world, small_template=_ONE_LANE_TEMPLATE)
    world.attach_popper(source)
    world.sample_seconds_by_job = _SecondsByModel(world)
    ledger = world.scheduler._whole_card_ledger

    large_jobs_offered = False
    granted_at: float | None = None
    released_at: float | None = None
    held_again_at: float | None = None
    small_jobs_waiting_at_the_drain: int | None = None
    held_after_the_drain: list[float] = []
    parked_behind_the_drained_residency: list[float] = []
    for _ in range(_DRAINED_ROW_TICKS):
        if not large_jobs_offered and len(source.small_jobs_sent_at) >= _SMALL_JOBS_BEFORE_THE_GRANT:
            large_jobs_offered = True
            source.large_jobs_left = _LARGE_JOBS_IN_THE_RESIDENCY
        for _cycle in range(_POP_CYCLES_PER_TICK):
            await world.pop_cycle()
        await world.step()
        teardown_held = any(state.model == _FLUX.name for _card, state in ledger.teardown_held())
        if granted_at is None:
            if teardown_held:
                granted_at = world.now
            continue
        if released_at is None:
            pending_models = [job.model for job in world.job_tracker.jobs_pending_inference]
            if small_jobs_waiting_at_the_drain is None and _FLUX.name not in pending_models:
                small_jobs_waiting_at_the_drain = len(pending_models)
            observation = world.tick_observations[-1]
            head_parked_behind_the_residency = (
                observation.jobs_in_progress == 0
                and observation.head_model != _FLUX.name
                and observation.head_stall_bucket == SlotDutyBucket.WHOLE_CARD_RESERVED.value
            )
            if teardown_held and head_parked_behind_the_residency:
                parked_behind_the_drained_residency.append(world.now)
            if teardown_held and small_jobs_waiting_at_the_drain is not None:
                held_after_the_drain.append(world.now)
            if not teardown_held:
                released_at = world.now
                source.large_jobs_left = _UNLIMITED_LARGE_JOBS
            continue
        if teardown_held and held_again_at is None:
            held_again_at = world.now
        if world.now > released_at + _REENTRY_COOLDOWN_SECONDS + _REENTRY_TAIL_SECONDS:
            break

    if granted_at is None or released_at is None:
        pytest.fail(f"precondition: the teardown residency was granted and released. {world.state_dump()}")
    if not small_jobs_waiting_at_the_drain:
        pytest.fail(f"precondition: a small job waits behind the residency when it drains. {world.state_dump()}")
    large_job_ends = [
        window.sample_until
        for window in world.job_windows.values()
        if window.model == _FLUX.name and window.sample_until is not None and window.dispatched_at < released_at
    ]
    if len(large_job_ends) != _LARGE_JOBS_IN_THE_RESIDENCY:
        pytest.fail(
            f"precondition: the residency served {_LARGE_JOBS_IN_THE_RESIDENCY} large jobs, not {large_job_ends}"
        )
    drained_at = max(large_job_ends)

    assert not held_after_the_drain, (
        f"the residency was still held {[at - drained_at for at in held_after_the_drain]}s after its last large job "
        f"ended, with {small_jobs_waiting_at_the_drain} small job(s) waiting. {world.state_dump()}"
    )
    assert not parked_behind_the_drained_residency, (
        "the small job was parked behind the residency while the card was not running a job, at "
        f"{[at - drained_at for at in parked_behind_the_drained_residency]}s after the last large job ended. "
        f"{world.state_dump()}"
    )
    assert released_at - granted_at < _MIN_HOLD_SECONDS, (
        f"the row released the residency {released_at - granted_at:.0f}s after its grant, so it does not show a "
        "release inside the minimum hold window."
    )
    small_dispatches_after_the_drain = [
        window.dispatched_at
        for window in world.job_windows.values()
        if window.model == _ONE_LANE_TEMPLATE.model and window.dispatched_at >= drained_at
    ]
    assert small_dispatches_after_the_drain, f"no small job was dispatched after the drain. {world.state_dump()}"
    head_dispatch_delay = min(small_dispatches_after_the_drain) - drained_at
    assert head_dispatch_delay <= _HEAD_DISPATCH_SECONDS_AFTER_THE_DRAIN, (
        f"the waiting small job was dispatched {head_dispatch_delay:.0f}s after the last large job ended."
    )

    cooldown_ends_at = released_at + _REENTRY_COOLDOWN_SECONDS
    listed_inside = [
        at - released_at
        for at, models in source.requests
        if released_at < at < cooldown_ends_at and _FLUX.name in models
    ]
    assert not listed_inside, (
        f"the large class was requested {listed_inside[0]:.0f}s after its residency was released, inside the "
        f"{_REENTRY_COOLDOWN_SECONDS}s re-entry cooldown. {world.state_dump()}"
    )
    assert held_again_at is None or held_again_at >= cooldown_ends_at, (
        f"the card was torn down for the large class again {held_again_at - released_at:.0f}s after the release."
    )
    small_jobs_inside = sum(1 for at in source.small_jobs_sent_at if released_at < at < cooldown_ends_at)
    assert small_jobs_inside >= _SMALL_JOBS_IN_THE_COOLDOWN_FLOOR, (
        f"the worker took {small_jobs_inside} small jobs during the cooldown, so the card did not stay in use. "
        f"{world.state_dump()}"
    )
    assert any(at >= cooldown_ends_at and _FLUX.name in models for at, models in source.requests), (
        f"the large class was not requested again after the cooldown passed. {world.state_dump()}"
    )


_LARGE_LANE_HELD_MB = 14_400.0
"""The device memory held by the large model's lane from its first job on. A lane's allocator keeps its sampling
blocks reserved between jobs, so the lane holds more than the model's weights. On the 16 GB card that leaves less
free than the governor's soft floor, so the card stays under pressure for as long as the copy is loaded."""
_LARGE_JOB_TRANSIENT_MB = 400.0
_SMALL_JOB_TRANSIENT_MB = 1_200.0
_RELEASED_COPY_ROW_TICKS = 300
"""The maximum number of ticks for a released-copy row. It stops earlier, once the small job has dispatched."""
_SMALL_SUPPLY_RESUMES_AFTER_THE_RELEASE_SECONDS = 4 * _TICK_SECONDS
"""How long after the release the horde has small jobs again, in the row whose small job arrives late. The copy is
still inside its stale horizon then."""
_REENTRY_OBSERVED_SECONDS = 60.0
"""How long past the release the requests for the large class are observed, in the row whose small job waits at
the drain."""
_SMALL_JOB_DISPATCH_SECONDS_WITH_THE_COPY_ASKED_BACK = 4 * _TICK_SECONDS
"""The maximum delay from the moment a small job needs the card to its dispatch. The copy leaves the card in the
tick after the unload is sent, the governor takes two readings to return to healthy, and the small job's model then
loads."""


def _footprint_with_a_card_filling_large_lane(job: ImageGenerateJobPopResponse) -> tuple[float, float]:
    """Return the resident and the transient device memory of ``job`` in MB, for a row's truth hook."""
    if job.model == _FLUX.name:
        return _LARGE_LANE_HELD_MB, _LARGE_JOB_TRANSIENT_MB
    return _SD15.weights_mb, _SMALL_JOB_TRANSIENT_MB


class _PausableBurstSource(_BurstSource):
    """A burst source with a supply of the small class that a row can pause."""

    def __init__(self, world: _DispatchWorld, *, small_template: SoakImageTemplate) -> None:
        super().__init__(world, small_template=small_template)
        self.small_jobs_paused = False

    def next_pop_response(self, pop_request: ImageGenerateJobPopRequest | None = None) -> ImageGenerateJobPopResponse:
        """Return the burst source's response, without a small job while the small class is paused."""
        if not self.small_jobs_paused or pop_request is None:
            return super().next_pop_response(pop_request)
        models = frozenset(pop_request.models)
        self.requests.append((self._world.now, models))
        if self.large_jobs_left > 0 and _FLUX.name in models:
            self.large_jobs_left -= 1
            return make_job_from_template(_LARGE_TEMPLATE)
        return make_empty_pop_response()


def _world_whose_large_lane_fills_the_card() -> tuple[_DispatchWorld, _PausableBurstSource]:
    """Build the 16 GB one-card world of the released-copy rows, with the production popper attached."""
    world = _DispatchWorld(
        card=_CARD_16GB,
        lane_count=2,
        max_threads=1,
        queue_depth=2,
        closed_loop=True,
        tick_seconds=_TICK_SECONDS,
        service_contexts=True,
        cooldown_seconds=_REENTRY_COOLDOWN_SECONDS,
        high_performance_mode=True,
        true_footprint_mb=_footprint_with_a_card_filling_large_lane,
    )
    source = _PausableBurstSource(world, small_template=_ONE_LANE_TEMPLATE)
    world.attach_popper(source)
    world.sample_seconds_by_job = _SecondsByModel(world)
    return world, source


@dataclass(frozen=True)
class _ReleasedCopyRun:
    """Represents what a row recorded around the release of a teardown residency whose lane fills the card."""

    world: _DispatchWorld
    source: _PausableBurstSource
    drained_at: float
    released_at: float
    held_again_at: float | None
    retained_when_the_small_job_was_due: dict[int, str]
    """The retained copies at the end of the last tick before a small job could need the card. That is the tick
    before the release when a small job waits at the drain, and the tick before the small supply resumes
    otherwise."""
    small_jobs_waiting_at_the_release: int
    small_job_due_at: float
    """When a small job first needed the card after the residency. That is the release when one waited there, and
    the pop of the small job otherwise."""
    small_job_dispatched_at: float | None
    growth_hold_declines: int
    """The number of ticks after the drain in which the growth hold declined a small job's preload."""
    stale_revokes: int
    copies_returned_unused: int


async def _run_a_residency_whose_lane_fills_the_card(*, small_job_waits_at_the_drain: bool) -> _ReleasedCopyRun:
    """Serve two large jobs under a teardown residency on a 16 GB card, then run until a small job dispatches.

    The large model's lane holds 14.4 GB from its first job on, so the card is under the governor's soft floor
    while the copy is loaded and the growth hold declines every preload of another model. With
    ``small_job_waits_at_the_drain`` the horde has small jobs throughout, so one waits behind the residency and the
    residency is released for it. Without it the horde does not have a small job from the grant until a few
    seconds after the release, so the small job arrives at a card that is idle and holds only the released copy.
    """
    world, source = _world_whose_large_lane_fills_the_card()
    ledger = world.scheduler._whole_card_ledger

    large_jobs_offered = False
    granted = False
    released_at: float | None = None
    held_again_at: float | None = None
    small_jobs_waiting_at_the_release = 0
    retained_at_the_last_tick: dict[int, str] = {}
    retained_when_the_small_job_was_due: dict[int, str] | None = None
    for _ in range(_RELEASED_COPY_ROW_TICKS):
        if not large_jobs_offered and len(source.small_jobs_sent_at) >= _SMALL_JOBS_BEFORE_THE_GRANT:
            large_jobs_offered = True
            source.large_jobs_left = _LARGE_JOBS_IN_THE_RESIDENCY
            source.small_jobs_paused = not small_job_waits_at_the_drain
        small_supply_resumes = (
            released_at is not None
            and source.small_jobs_paused
            and world.now >= released_at + _SMALL_SUPPLY_RESUMES_AFTER_THE_RELEASE_SECONDS
        )
        if small_supply_resumes:
            retained_when_the_small_job_was_due = retained_at_the_last_tick
            source.small_jobs_paused = False
        for _cycle in range(_POP_CYCLES_PER_TICK):
            await world.pop_cycle()
        await world.step()
        teardown_held = any(state.model == _FLUX.name for _card, state in ledger.teardown_held())
        if not granted:
            granted = teardown_held
        elif released_at is None and not teardown_held:
            released_at = world.now
            small_jobs_waiting_at_the_release = sum(
                1 for job in world.job_tracker.jobs_pending_inference if job.model == _ONE_LANE_TEMPLATE.model
            )
            if small_job_waits_at_the_drain:
                # The horde has large jobs again, so a request that lists the large class fetches one.
                source.large_jobs_left = _UNLIMITED_LARGE_JOBS
                retained_when_the_small_job_was_due = retained_at_the_last_tick
        elif released_at is not None and teardown_held and held_again_at is None:
            held_again_at = world.now
        retained_at_the_last_tick = dict(world.retained_residents())
        small_job_dispatched = released_at is not None and any(
            window.model == _ONE_LANE_TEMPLATE.model and window.dispatched_at >= released_at
            for window in world.job_windows.values()
        )
        reentry_observed = (
            not small_job_waits_at_the_drain
            or released_at is None
            or world.now > released_at + _REENTRY_OBSERVED_SECONDS
        )
        if small_job_dispatched and reentry_observed:
            break

    if released_at is None:
        pytest.fail(f"precondition: the teardown residency was granted and released. {world.state_dump()}")
    large_job_ends = [
        window.sample_until
        for window in world.job_windows.values()
        if window.model == _FLUX.name and window.sample_until is not None and window.dispatched_at < released_at
    ]
    if len(large_job_ends) != _LARGE_JOBS_IN_THE_RESIDENCY:
        pytest.fail(
            f"precondition: the residency served {_LARGE_JOBS_IN_THE_RESIDENCY} large jobs, not {large_job_ends}"
        )
    drained_at = max(large_job_ends)
    if small_job_waits_at_the_drain:
        small_job_due_at = released_at
    else:
        pops_after_the_release = [at for at in source.small_jobs_sent_at if at > released_at]
        if not pops_after_the_release:
            pytest.fail(f"precondition: a small job was popped after the release. {world.state_dump()}")
        small_job_due_at = min(pops_after_the_release)
    small_dispatches = [
        window.dispatched_at
        for window in world.job_windows.values()
        if window.model == _ONE_LANE_TEMPLATE.model and window.dispatched_at >= small_job_due_at
    ]
    drain_tick = world.tick - round((world.now - drained_at) / _TICK_SECONDS)
    growth_hold_declines = {
        record.tick
        for record in world.decision_records
        if record.tick >= drain_tick
        and record.inputs.get("decision") == AdmissionDecision.DEFER_VRAM_GROWTH_HOLD.value
        and record.inputs.get("model") == _ONE_LANE_TEMPLATE.model
    }
    return _ReleasedCopyRun(
        world=world,
        source=source,
        drained_at=drained_at,
        released_at=released_at,
        held_again_at=held_again_at,
        retained_when_the_small_job_was_due=retained_when_the_small_job_was_due or {},
        small_jobs_waiting_at_the_release=small_jobs_waiting_at_the_release,
        small_job_due_at=small_job_due_at,
        small_job_dispatched_at=min(small_dispatches) if small_dispatches else None,
        growth_hold_declines=len(growth_hold_declines),
        stale_revokes=world.scheduler.retention.revokes,
        copies_returned_unused=world.scheduler.retention.evicted_unused,
    )


def _assert_the_small_job_did_not_wait_on_the_released_copy(run: _ReleasedCopyRun) -> None:
    """Assert that the small job dispatched once the released copy was unloaded, without a stale-hold revoke."""
    if _FLUX.name not in run.retained_when_the_small_job_was_due.values():
        pytest.fail(
            "precondition: the large model's copy is retained on its lane when the small job needs the card. "
            f"{run.world.state_dump()}"
        )
    if run.growth_hold_declines == 0:
        pytest.fail(
            "precondition: the card is under the governor's soft floor with the copy loaded, so the growth hold "
            f"declines the small job's preload. {run.world.state_dump()}"
        )
    assert run.small_job_dispatched_at is not None, f"no small job was dispatched. {run.world.state_dump()}"
    waited = run.small_job_dispatched_at - run.small_job_due_at
    assert waited <= _SMALL_JOB_DISPATCH_SECONDS_WITH_THE_COPY_ASKED_BACK, (
        f"the small job was dispatched {waited:.0f}s after it needed the card, with the released residency's copy "
        f"on the card. The stale-hold sweep revoked {run.stale_revokes} retained copies in that time, and its "
        f"horizon is {RETENTION_STALE_HOLD_SECONDS:.0f}s. {run.world.state_dump()}"
    )
    assert run.stale_revokes == 0, "the copy left the card through the stale-hold sweep"
    assert run.copies_returned_unused >= 1, "the retention ledger did not count the returned copy"


async def test_a_small_job_queued_at_the_release_does_not_wait_on_the_released_copy() -> None:
    """A small job that waits behind a drained teardown residency loads as soon as the residency's copy is unloaded.

    The residency is released for the small job in the tick of its drain. The released model's copy is still
    retained on its lane and holds the card under the governor's soft floor, so the growth hold declines the small
    job's preload. On that decline the scheduler unloads the copy, the card reads healthy two readings later, and
    the small job loads. Without that unload, the copy would stay until the stale-hold sweep revokes it. The sweep
    acts a minute after the copy's last job, on a card that has not read healthy in the meantime.

    The horde has large jobs again from the release on. The released model is not in play once its copy has left
    the card, so the re-entry cooldown still keeps the large class out of the requests and the card is not torn
    down for it again. The world's lane drops its record of a model that leaves the device, where a production lane
    keeps the model in host RAM and is still reported as holding a left-behind copy.
    """
    run = await _run_a_residency_whose_lane_fills_the_card(small_job_waits_at_the_drain=True)

    if run.small_jobs_waiting_at_the_release == 0:
        pytest.fail(f"precondition: a small job waits at the release. {run.world.state_dump()}")
    _assert_the_small_job_did_not_wait_on_the_released_copy(run)
    listed_after_the_release = [
        at - run.released_at for at, models in run.source.requests if at > run.released_at and _FLUX.name in models
    ]
    assert not listed_after_the_release, (
        f"the large class was requested {listed_after_the_release[0]:.0f}s after its residency was released, inside "
        f"the {_REENTRY_COOLDOWN_SECONDS}s re-entry cooldown. {run.world.state_dump()}"
    )
    assert run.held_again_at is None, (
        f"the card was torn down for the large class again {run.held_again_at - run.released_at:.0f}s after the "
        "release."
    )


async def test_a_small_job_that_arrives_after_the_release_does_not_wait_on_the_released_copy() -> None:
    """A small job popped onto an idle card that holds only a released residency's copy loads without a wait.

    The horde does not have a small job while the residency serves and drains, so the residency is released with
    nothing queued and its copy stays retained on its lane. A small job arrives a few seconds later. The growth hold
    declines its preload, the scheduler unloads the copy, and the small job loads once the card reads healthy.
    """
    run = await _run_a_residency_whose_lane_fills_the_card(small_job_waits_at_the_drain=False)

    if run.small_jobs_waiting_at_the_release != 0 or run.small_job_due_at <= run.released_at:
        pytest.fail(
            f"precondition: the residency is released with nothing queued, and the small job is popped later. "
            f"{run.world.state_dump()}"
        )
    _assert_the_small_job_did_not_wait_on_the_released_copy(run)


async def test_a_released_copy_that_nothing_waits_on_serves_the_models_next_job() -> None:
    """A released residency's copy stays on an idle card, and the next job of its model runs on it without a reload.

    The horde does not have a job of any class while the residency drains and is released. The worker is then idle, so
    the idle escape lists the large class again, and the horde has one more large job. The growth hold does not have a
    preload to decline, so the copy is not unloaded, and the job reuses it.
    """
    world, source = _world_whose_large_lane_fills_the_card()
    ledger = world.scheduler._whole_card_ledger
    retention = world.scheduler.retention

    large_jobs_offered = False
    granted = False
    released_at: float | None = None
    reuses_at_the_release = 0
    large_job_dispatched_after_the_release = False
    for _ in range(_RELEASED_COPY_ROW_TICKS):
        if not large_jobs_offered and len(source.small_jobs_sent_at) >= _SMALL_JOBS_BEFORE_THE_GRANT:
            large_jobs_offered = True
            source.large_jobs_left = _LARGE_JOBS_IN_THE_RESIDENCY
            source.small_jobs_paused = True
        for _cycle in range(_POP_CYCLES_PER_TICK):
            await world.pop_cycle()
        await world.step()
        teardown_held = any(state.model == _FLUX.name for _card, state in ledger.teardown_held())
        if not granted:
            granted = teardown_held
        elif released_at is None and not teardown_held:
            released_at = world.now
            reuses_at_the_release = retention.reuses
            if _FLUX.name not in world.retained_residents().values():
                pytest.fail(f"precondition: the large model's copy is retained at the release. {world.state_dump()}")
            source.large_jobs_left = 1
        large_job_dispatched_after_the_release = released_at is not None and any(
            window.model == _FLUX.name and window.dispatched_at > released_at for window in world.job_windows.values()
        )
        if large_job_dispatched_after_the_release:
            break

    if released_at is None or not world.job_windows:
        pytest.fail(f"precondition: the teardown residency was granted and released. {world.state_dump()}")
    assert large_job_dispatched_after_the_release, (
        f"the large job offered after the release was not dispatched. {world.state_dump()}"
    )
    assert retention.evicted_unused == 0, "the released copy was unloaded from the card with nothing waiting on it"
    assert retention.revokes == 0
    assert retention.reuses == reuses_at_the_release + 1, "the large job after the release did not reuse the copy"


def _release_a_teardown_on(world: _DispatchWorld, lane_id: int, ledger_card: int | None) -> None:
    """Put the large model on ``lane_id`` and record a rung-2 grant and its release on ``ledger_card``."""
    world.seed_resident(lane_id, _FLUX, in_vram=False)
    ledger = world.scheduler._whole_card_ledger
    ledger.record_grant(
        ledger_card,
        model=_FLUX.name,
        forecast=None,
        cooldown_until=world.now,
        now=world.now,
        rung=DominanceRung.CANNOT_CO_RESIDE,
    )
    ledger.record_restore(ledger_card, now=world.now)


async def test_a_single_card_reports_the_lane_holding_a_released_teardown_copy() -> None:
    """The scheduler reports the lane holding a model left by a released teardown, until the next grant.

    A single-card worker keys the ledger by None while the lane has device index 0, and the report still includes
    the lane.
    """
    world = _DispatchWorld(card=_CARD_16GB, lane_count=2, max_threads=1, queue_depth=1, closed_loop=True)
    lane_id, other_lane_id = world.inference_lane_ids()
    _release_a_teardown_on(world, lane_id, None)

    copies = world.scheduler.released_teardown_copies()

    assert copies.process_ids == frozenset({lane_id})
    assert copies.releases_by_model == {_FLUX.name: 1}

    world.scheduler._whole_card_ledger.record_grant(
        None,
        model=_SDXL.name,
        forecast=None,
        cooldown_until=world.now,
        now=world.now,
        rung=DominanceRung.CANNOT_CO_SAMPLE,
    )
    after_the_next_grant = world.scheduler.released_teardown_copies()

    assert other_lane_id not in copies.process_ids
    assert after_the_next_grant.process_ids == frozenset()
    assert after_the_next_grant.releases_by_model == {_FLUX.name: 1}


async def test_a_host_with_two_cards_does_not_report_released_teardown_copies() -> None:
    """On a host with more than one card the scheduler does not report a released copy or a release.

    The re-entry cooldown and its idle escape are worker-wide. A card whose only offered work is the released
    model would wait for the whole cooldown while the other card keeps the worker busy.
    """
    world = _mixed_card_world(small_card_lists_large=True)
    small_card_lane = next(lane for lane in world.inference_lane_ids() if world.card_of_lane(lane) == _SMALL_CARD)
    _release_a_teardown_on(world, small_card_lane, _SMALL_CARD)
    if world.scheduler._whole_card_ledger.released_teardown_model(_SMALL_CARD) != _FLUX.name:
        pytest.fail("precondition: the ledger holds the release on the small card")

    copies = world.scheduler.released_teardown_copies()

    assert copies.process_ids == frozenset()
    assert copies.releases_by_model == {}
