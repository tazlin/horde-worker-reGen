"""Unit tests for the whole-card residency ledger and the co-resident sizing rule."""

from __future__ import annotations

from loguru import logger

from horde_worker_regen.process_management.resources.resource_budget import StreamForecast
from horde_worker_regen.process_management.scheduling.governance import (
    WholeCardPhase,
    WholeCardResidencyLedger,
    WholeCardResidencyMachine,
    max_coresident_for_peak,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import (
    _ESTABLISH_WINDOW_LIMIT,
    _ESTABLISH_WINDOW_SECONDS,
    _GRACE_BUDGET_SECONDS,
    _GRACE_BUDGET_WINDOW_SECONDS,
    _MIN_HOLD_SECONDS,
    DominanceRung,
    WholeCardGrantKind,
    WholeCardPopClaimRelease,
    WholeCardPopClaimTracker,
)

_NOW = 1_000_000.0
_ESTABLISH_GRACE = 90.0
_RESTORE_GRACE = 30.0
_SETTLE_SPACING = 5.0
_SETTLE_EPSILON_MB = 128.0
_SETTLE_UPPER_BOUND = 20.0


def _granted_ledger(
    device_index: int | None = None,
    *,
    model: str = "heavy-model",
    establish_grace_seconds: float = 0.0,
) -> WholeCardResidencyLedger:
    """Build a ledger with one residency granted at ``_NOW``."""
    ledger = WholeCardResidencyLedger()
    ledger.record_grant(
        device_index,
        model=model,
        forecast=None,
        cooldown_until=_NOW + 300.0,
        now=_NOW,
        establish_grace_seconds=establish_grace_seconds,
    )
    return ledger


class TestLedgerQueries:
    """The ledger answers residency questions without touching live process state."""

    def test_empty_ledger_holds_nothing(self) -> None:
        """A fresh ledger reports no residencies anywhere."""
        ledger = WholeCardResidencyLedger()
        assert ledger.held() == []
        assert ledger.any_held() is False
        assert ledger.holder_for_model("any") == (False, None)
        assert ledger.get(0) is None

    def test_state_for_creates_lazily_and_is_stable(self) -> None:
        """The accessor creates one state per card and returns the same object thereafter."""
        ledger = WholeCardResidencyLedger()
        state = ledger.state_for(None)
        assert ledger.state_for(None) is state

    def test_grant_is_held_and_found_by_model(self) -> None:
        """A granted residency is held and locatable by its model, including on the None key."""
        ledger = _granted_ledger(None)
        assert ledger.any_held() is True
        assert ledger.holder_for_model("heavy-model") == (True, None)
        held = ledger.held()
        assert len(held) == 1
        assert held[0][0] is None

    def test_a_reuse_re_ask_keeps_the_establishment_stamp_and_refreshes_the_cooldown(self) -> None:
        """Re-asking for the model the card already holds keeps the grace anchor and extends the hold.

        The stamp anchors the recovery supervisor's grace window over one physical teardown. A later job for
        the same held model rides that residency without touching the card, so re-opening the window would
        hand the supervisor a fresh excuse for a queue nothing is currently tearing down.
        """
        ledger = _granted_ledger(0)
        kind = ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 600.0,
            now=_NOW + 50.0,
        )
        state = ledger.state_for(0)
        assert kind is WholeCardGrantKind.REUSE
        assert state.established_at == _NOW
        assert state.cooldown_until == _NOW + 600.0


class TestPhases:
    """The phase query splits a held residency into establishing and holding."""

    def test_no_residency_reads_none(self) -> None:
        """A card without a residency has no model and phase NONE."""
        ledger = WholeCardResidencyLedger()
        assert ledger.phase(0, now=_NOW, establish_grace_seconds=_ESTABLISH_GRACE) == (None, WholeCardPhase.NONE)

    def test_fresh_grant_is_establishing(self) -> None:
        """Inside the establish grace the residency reads as establishing."""
        ledger = _granted_ledger(0)
        model, phase = ledger.phase(0, now=_NOW + 10.0, establish_grace_seconds=_ESTABLISH_GRACE)
        assert model == "heavy-model"
        assert phase is WholeCardPhase.ESTABLISHING

    def test_past_grace_is_holding(self) -> None:
        """Past the establish grace the residency reads as holding."""
        ledger = _granted_ledger(0)
        _model, phase = ledger.phase(
            0,
            now=_NOW + _ESTABLISH_GRACE + 1.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
        )
        assert phase is WholeCardPhase.HOLDING


class TestGraceWindows:
    """Grace windows mark a held queue as intentional, bounded so a stuck setup still trips recovery."""

    def test_establishing_residency_is_in_grace(self) -> None:
        """A residency inside its establish window reports grace."""
        ledger = _granted_ledger(0)
        assert ledger.grace_active(
            now=_NOW + 10.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        )

    def test_grace_expires(self) -> None:
        """Past both windows the grace no longer applies."""
        ledger = _granted_ledger(0)
        assert not ledger.grace_active(
            now=_NOW + _ESTABLISH_GRACE + 1.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        )

    def test_restore_window_counts_even_after_model_clears(self) -> None:
        """The restore churn is covered by grace even though the model is already cleared."""
        ledger = _granted_ledger(0)
        state = ledger.state_for(0)
        state.model = None
        state.restore_at = _NOW + 100.0
        assert ledger.grace_active(
            now=_NOW + 110.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        )

    def test_drain_backstop_elapses_from_structural_completion(self) -> None:
        """The bounded drain backstop runs from the structural-completion latch, not the establishment."""
        ledger = _granted_ledger(0)
        # Established but not yet structurally complete: the backstop is not running at all.
        assert not ledger.drain_backstop_elapsed(0, now=_NOW + 500.0, settle_seconds=20.0)
        ledger.state_for(0).structural_complete_at = _NOW + 500.0
        assert not ledger.drain_backstop_elapsed(0, now=_NOW + 505.0, settle_seconds=20.0)
        assert ledger.drain_backstop_elapsed(0, now=_NOW + 525.0, settle_seconds=20.0)
        assert not ledger.drain_backstop_elapsed(1, now=_NOW + 525.0, settle_seconds=20.0)

    def _settled(self, ledger: WholeCardResidencyLedger, at: float, free_mb: float | None) -> bool:
        return ledger.drain_settled(
            0,
            now=_NOW + at,
            free_mb=free_mb,
            spacing_seconds=_SETTLE_SPACING,
            progress_epsilon_mb=_SETTLE_EPSILON_MB,
            upper_bound_seconds=_SETTLE_UPPER_BOUND,
        )

    def test_the_drain_is_not_judged_before_structural_completion(self) -> None:
        """Before the structural legs hold there is no sole residency whose drain could settle."""
        ledger = _granted_ledger(0)
        assert not self._settled(ledger, 100.0, 9000.0)
        assert not self._settled(ledger, 200.0, 9000.0)

    def test_a_flat_reading_settles_after_one_report_interval(self) -> None:
        """A reading that has not risen across the spacing settles the drain well inside the upper bound."""
        ledger = _granted_ledger(0)
        ledger.state_for(0).structural_complete_at = _NOW + 100.0
        assert not self._settled(ledger, 100.5, 13000.0)
        assert not self._settled(ledger, 103.0, 13050.0)
        assert self._settled(ledger, 105.5, 13050.0)

    def test_a_rising_reading_restarts_the_spacing(self) -> None:
        """Memory still returning to the driver moves the reference, so the head waits for the climb to stop."""
        ledger = _granted_ledger(0)
        ledger.state_for(0).structural_complete_at = _NOW + 100.0
        assert not self._settled(ledger, 100.5, 11000.0)
        assert not self._settled(ledger, 105.5, 12500.0)
        assert not self._settled(ledger, 109.0, 12500.0)
        assert self._settled(ledger, 110.5, 12500.0)

    def test_a_missing_reading_waits_for_the_upper_bound(self) -> None:
        """With no reading the drain cannot be judged, so only the upper bound releases the head."""
        ledger = _granted_ledger(0)
        ledger.state_for(0).structural_complete_at = _NOW + 100.0
        assert not self._settled(ledger, 110.0, None)
        assert self._settled(ledger, 100.0 + _SETTLE_UPPER_BOUND, None)

    def test_a_reading_that_never_stops_rising_is_released_at_the_upper_bound(self) -> None:
        """A climb that outlasts the upper bound still releases the head, which clearance then prices."""
        ledger = _granted_ledger(0)
        ledger.state_for(0).structural_complete_at = _NOW + 100.0
        free_mb = 8000.0
        for step in range(int(_SETTLE_UPPER_BOUND)):
            free_mb += 1000.0
            assert not self._settled(ledger, 100.0 + step, free_mb)
        assert self._settled(ledger, 100.0 + _SETTLE_UPPER_BOUND, free_mb + 1000.0)

    def test_a_re_established_residency_starts_a_fresh_reference(self) -> None:
        """A new teardown judges its own drain, never a reference taken during the previous one."""
        ledger = _granted_ledger(0)
        ledger.state_for(0).structural_complete_at = _NOW + 100.0
        assert not self._settled(ledger, 100.5, 13000.0)
        ledger.record_restore(0, now=_NOW + 102.0)
        ledger.record_grant(0, model="heavy-model", forecast=None, cooldown_until=_NOW + 400.0, now=_NOW + 103.0)
        ledger.state_for(0).structural_complete_at = _NOW + 104.0
        assert not self._settled(ledger, 106.0, 13000.0)
        assert self._settled(ledger, 111.0, 13000.0)


class TestMinHold:
    """A fresh grant is immune to early release for the time it takes to amortize the actuation paid."""

    def test_min_hold_denies_then_allows(self) -> None:
        """The floor is active from the grant and lapses once it elapses."""
        ledger = _granted_ledger(0)
        assert ledger.min_hold_active(0, now=_NOW + 1.0) is True
        assert ledger.min_hold_active(0, now=_NOW + _MIN_HOLD_SECONDS - 0.1) is True
        assert ledger.min_hold_active(0, now=_NOW + _MIN_HOLD_SECONDS) is False

    def test_min_hold_is_inert_without_a_held_residency(self) -> None:
        """A card with no residency (never granted, or already restored) holds nothing."""
        ledger = WholeCardResidencyLedger()
        assert ledger.min_hold_active(0, now=_NOW) is False
        granted = _granted_ledger(0)
        granted.record_restore(0, now=_NOW + 1.0)
        assert granted.min_hold_active(0, now=_NOW + 2.0) is False

    def test_only_a_physical_establishment_opens_a_new_floor(self) -> None:
        """Re-establishing after a restore restarts the floor; a reuse re-ask leaves it where it was.

        The floor exists to amortize actuation the card has actually paid for. A second job riding the held
        residency pays none, so extending the floor on its behalf would keep a different-model head locked
        out for as long as same-model work keeps arriving.
        """
        ledger = _granted_ledger(0)
        ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 300.0,
            now=_NOW + 10.0,
        )
        assert ledger.state_for(0).min_hold_until == _NOW + _MIN_HOLD_SECONDS
        ledger.record_restore(0, now=_NOW + 15.0)
        kind = ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 300.0,
            now=_NOW + 20.0,
        )
        assert kind is WholeCardGrantKind.ESTABLISH
        assert ledger.state_for(0).min_hold_until == _NOW + 20.0 + _MIN_HOLD_SECONDS


class TestEstablishRateLimit:
    """Establishments per card are counted over a rolling window so churn cannot run unbounded."""

    def _establish(self, ledger: WholeCardResidencyLedger, *, at: float) -> None:
        """Record one physical establish/restore cycle on card 0 at ``at``."""
        ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=at + 300.0,
            now=at,
        )
        ledger.record_restore(0, now=at)

    def test_unknown_card_is_never_rate_limited(self) -> None:
        """A card that has never established has no history to exceed."""
        ledger = WholeCardResidencyLedger()
        assert ledger.establish_rate_exceeded(0, now=_NOW) is False

    def test_limit_reached_within_the_window_then_replenished(self) -> None:
        """The allowance is spent inside the window and returns as the oldest establishment ages out."""
        ledger = WholeCardResidencyLedger()
        for index in range(_ESTABLISH_WINDOW_LIMIT):
            self._establish(ledger, at=_NOW + index)
            if index < _ESTABLISH_WINDOW_LIMIT - 1:
                assert ledger.establish_rate_exceeded(0, now=_NOW + index) is False
        assert ledger.establish_rate_exceeded(0, now=_NOW + _ESTABLISH_WINDOW_LIMIT) is True
        # The deferral a caller pays can never outlast the window itself.
        assert ledger.establish_rate_exceeded(0, now=_NOW + _ESTABLISH_WINDOW_SECONDS + 1.0) is False

    def test_the_limit_is_per_card(self) -> None:
        """One card exhausting its allowance leaves another card's untouched."""
        ledger = WholeCardResidencyLedger()
        for index in range(_ESTABLISH_WINDOW_LIMIT):
            self._establish(ledger, at=_NOW + index)
        assert ledger.establish_rate_exceeded(0, now=_NOW) is True
        assert ledger.establish_rate_exceeded(1, now=_NOW) is False


class TestGraceBudget:
    """Grace opened per card is capped over a rolling window, withholding the excuse window once spent."""

    def _cycle(self, ledger: WholeCardResidencyLedger, *, at: float) -> None:
        """Run one establish/restore cycle on card 0, asking for both nominal grace windows."""
        ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=at + 300.0,
            now=at,
            establish_grace_seconds=_ESTABLISH_GRACE,
        )
        ledger.record_restore(0, now=at + 1.0, restore_grace_seconds=_RESTORE_GRACE)

    @staticmethod
    def _spend(ledger: WholeCardResidencyLedger, *, seconds: float, at: float = _NOW) -> None:
        """Charge ``seconds`` of grace against card 0 directly, at ``at``."""
        ledger.state_for(0).grace_charges.append((at, seconds))

    def test_budget_accrues_withholds_and_replenishes(self) -> None:
        """Repeated cycles spend the allowance, after which windows are withheld until the charges age out."""
        ledger = WholeCardResidencyLedger()
        cycle_cost = _ESTABLISH_GRACE + _RESTORE_GRACE
        cycles = int(_GRACE_BUDGET_SECONDS // cycle_cost) + 1
        for index in range(cycles):
            self._cycle(ledger, at=_NOW + index * 10.0)
            assert ledger.grace_budget_exhausted(0, now=_NOW + index * 10.0 + 2.0) is (
                (index + 1) * cycle_cost >= _GRACE_BUDGET_SECONDS
            )
        spent = sum(seconds for _granted_at, seconds in ledger.state_for(0).grace_charges)
        assert spent == (cycles - 1) * cycle_cost, (
            "a cycle on a spent card does not open a window and does not charge the budget"
        )
        assert ledger.grace_budget_exhausted(0, now=_NOW + _GRACE_BUDGET_WINDOW_SECONDS + 100.0) is False

    def test_the_allowance_is_spent_at_its_boundary(self) -> None:
        """Spend equal to the allowance is the allowance used up, so the next window is withheld."""
        below = WholeCardResidencyLedger()
        self._spend(below, seconds=_GRACE_BUDGET_SECONDS - 1.0)
        assert below.grace_budget_exhausted(0, now=_NOW + 1.0) is False
        assert below.grace_seconds_to_open(0, window_seconds=_ESTABLISH_GRACE, now=_NOW + 1.0) == _ESTABLISH_GRACE

        at_allowance = WholeCardResidencyLedger()
        self._spend(at_allowance, seconds=_GRACE_BUDGET_SECONDS)
        assert at_allowance.grace_budget_exhausted(0, now=_NOW + 1.0) is True
        assert at_allowance.grace_seconds_to_open(0, window_seconds=_ESTABLISH_GRACE, now=_NOW + 1.0) == 0.0

    def test_a_spent_allowance_is_not_a_governor_hold(self) -> None:
        """The budget does not refuse an establishment. Only the rate limiter holds the card off."""
        ledger = WholeCardResidencyLedger()
        self._spend(ledger, seconds=_GRACE_BUDGET_SECONDS * 2)
        assert ledger.grace_budget_exhausted(0, now=_NOW + 1.0) is True, "precondition: the allowance is spent"

        assert ledger.governor_hold(0, now=_NOW + 1.0) is None
        assert ledger.grace_seconds_to_open(0, window_seconds=_ESTABLISH_GRACE, now=_NOW + 1.0) == 0.0

    def test_an_unspent_card_opens_the_whole_window(self) -> None:
        """A card with allowance left opens the window asked for, whatever its length."""
        ledger = WholeCardResidencyLedger()
        assert ledger.grace_seconds_to_open(0, window_seconds=_ESTABLISH_GRACE, now=_NOW) == _ESTABLISH_GRACE
        assert ledger.grace_seconds_to_open(1, window_seconds=_RESTORE_GRACE, now=_NOW) == _RESTORE_GRACE

    def test_an_establishment_on_a_spent_card_opens_no_window(self) -> None:
        """The card is taken as asked, without an excuse window and without a charge.

        The rate limiter still counts it, since the teardown is real churn whatever the supervisor is told.
        """
        ledger = WholeCardResidencyLedger()
        self._spend(ledger, seconds=_GRACE_BUDGET_SECONDS)
        kind = ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 300.0,
            now=_NOW + 1.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
        )

        assert kind is WholeCardGrantKind.ESTABLISH
        state = ledger.state_for(0)
        assert state.model == "heavy-model"
        assert list(state.grace_charges) == [(_NOW, _GRACE_BUDGET_SECONDS)], "the withheld window did not add a charge"
        assert len(state.establishments) == 1
        assert not ledger.grace_active(
            now=_NOW + 2.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        ), "a withheld window does not excuse the held queue"
        assert ledger.phase(0, now=_NOW + 2.0, establish_grace_seconds=_ESTABLISH_GRACE)[1] is (
            WholeCardPhase.ESTABLISHING
        ), "the residency is still physically establishing; only the excuse is withheld"

    def test_a_restore_on_a_spent_card_opens_no_window(self) -> None:
        """The restore still runs, but a spent card does not open a window for it and does not charge the budget."""
        ledger = WholeCardResidencyLedger()
        self._spend(ledger, seconds=_GRACE_BUDGET_SECONDS)
        ledger.record_restore(0, now=_NOW + 1.0, restore_grace_seconds=_RESTORE_GRACE)

        assert list(ledger.state_for(0).grace_charges) == [(_NOW, _GRACE_BUDGET_SECONDS)]
        assert not ledger.grace_active(
            now=_NOW + 2.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        )

    def test_a_window_granted_before_the_spend_runs_its_full_duration(self) -> None:
        """A window already granted excuses the held queue for its full duration whatever the spend says.

        The establishment the window covers is a teardown the scheduler commanded. Withdrawing its excuse
        part-way would have the recovery supervisor read that deliberate action as a structural wedge, so the
        budget is answered when a window opens and never revokes one in flight.
        """
        ledger = WholeCardResidencyLedger()
        self._spend(ledger, seconds=_GRACE_BUDGET_SECONDS - 1.0)
        last = _NOW + 10.0
        ledger.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=last + 300.0,
            now=last,
            establish_grace_seconds=_ESTABLISH_GRACE,
        )
        assert ledger.grace_budget_exhausted(0, now=last + 1.0) is True, (
            "precondition: the grant that opened the window spent the card's rolling grace budget"
        )
        for elapsed in (1.0, _ESTABLISH_GRACE / 2.0, _ESTABLISH_GRACE - 0.1):
            assert ledger.grace_active(
                now=last + elapsed,
                establish_grace_seconds=_ESTABLISH_GRACE,
                restore_grace_seconds=_RESTORE_GRACE,
            ), "the granted establish window holds for its whole duration despite the spent budget"
        assert not ledger.grace_active(
            now=last + _ESTABLISH_GRACE + 0.1,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        ), "the window's own duration is the liveness bound on a residency that never completes"

    def test_a_single_cycle_is_well_inside_the_budget(self) -> None:
        """The ordinary one-establish-per-rotation shape is never refused."""
        ledger = WholeCardResidencyLedger()
        self._cycle(ledger, at=_NOW)
        assert ledger.grace_budget_exhausted(0, now=_NOW + 5.0) is False


class TestGraceIsChargedPerPhysicalEpisode:
    """Grace and the establishment count are spent by teardown churn, never by reuse of a held residency.

    The cooldown exists so a burst of heavy jobs rides one residency instead of each churning a teardown and
    restore. That burst costs the card exactly one grace window, so charging it per job spends an allowance
    sized for physical churn on jobs that caused none, and the card then refuses the next genuine
    establishment while nothing has actually been torn down.
    """

    @staticmethod
    def _ask(ledger: WholeCardResidencyLedger, *, at: float, model: str = "heavy-model") -> WholeCardGrantKind:
        """Record one head's whole-card ask, exactly as the scheduler records it every cycle."""
        return ledger.record_grant(
            0,
            model=model,
            forecast=None,
            cooldown_until=at + 300.0,
            now=at,
            establish_grace_seconds=_ESTABLISH_GRACE,
        )

    def test_a_burst_reusing_one_residency_costs_one_window(self) -> None:
        """A fresh grant plus repeated same-model asks charge once and record one establishment."""
        ledger = WholeCardResidencyLedger()
        assert self._ask(ledger, at=_NOW) is WholeCardGrantKind.ESTABLISH
        for index in range(1, 12):
            assert self._ask(ledger, at=_NOW + index * 20.0) is WholeCardGrantKind.REUSE

        state = ledger.state_for(0)
        assert sum(seconds for _granted_at, seconds in state.grace_charges) == _ESTABLISH_GRACE
        assert len(state.establishments) == 1
        assert ledger.grace_budget_exhausted(0, now=_NOW + 240.0) is False
        assert ledger.establish_rate_exceeded(0, now=_NOW + 240.0) is False

    def test_a_restore_and_re_establish_costs_a_second_window(self) -> None:
        """Physically giving the card back and taking it again is a new episode, so it charges again."""
        ledger = WholeCardResidencyLedger()
        self._ask(ledger, at=_NOW)
        self._ask(ledger, at=_NOW + 10.0)
        ledger.record_restore(0, now=_NOW + 20.0, restore_grace_seconds=_RESTORE_GRACE)
        assert self._ask(ledger, at=_NOW + 30.0) is WholeCardGrantKind.ESTABLISH

        state = ledger.state_for(0)
        expected = _ESTABLISH_GRACE * 2 + _RESTORE_GRACE
        assert sum(seconds for _granted_at, seconds in state.grace_charges) == expected
        assert len(state.establishments) == 2

    def test_sustained_teardown_churn_still_exhausts_both_governors(self) -> None:
        """Repeated establish/restore cycles remain governed: the brake is on churn, not on demand."""
        ledger = WholeCardResidencyLedger()
        cycle_cost = _ESTABLISH_GRACE + _RESTORE_GRACE
        cycles = int(_GRACE_BUDGET_SECONDS // cycle_cost) + 1
        for index in range(cycles):
            at = _NOW + index * 5.0
            self._ask(ledger, at=at)
            ledger.record_restore(0, now=at + 1.0, restore_grace_seconds=_RESTORE_GRACE)

        now = _NOW + cycles * 5.0
        assert ledger.grace_budget_exhausted(0, now=now) is True
        assert ledger.establish_rate_exceeded(0, now=now) is True

    def test_a_different_model_taking_the_card_is_a_new_episode(self) -> None:
        """Swapping the resident model is a physical rotation, so it charges and counts."""
        ledger = WholeCardResidencyLedger()
        self._ask(ledger, at=_NOW)
        assert self._ask(ledger, at=_NOW + 30.0, model="other-heavy-model") is WholeCardGrantKind.ESTABLISH
        assert len(ledger.state_for(0).establishments) == 2


class TestGraceBudgetStatus:
    """The budget can say what it has spent and when the next allowance returns."""

    def test_status_reports_spend_remaining_and_the_next_replenishment(self) -> None:
        """The status quotes the rolling spend, what is left of the allowance, and the wait for more."""
        ledger = WholeCardResidencyLedger()
        state = ledger.state_for(0)
        state.grace_charges.append((_NOW, _GRACE_BUDGET_SECONDS))
        state.grace_charges.append((_NOW + 100.0, 60.0))

        status = ledger.grace_budget_status(0, now=_NOW + 200.0)
        assert status.allowance_seconds == _GRACE_BUDGET_SECONDS
        assert status.spent_seconds == _GRACE_BUDGET_SECONDS + 60.0
        assert status.remaining_seconds == 0.0
        # Only the first charge need age out for the spend to fall back inside the allowance.
        assert status.replenish_in_seconds == (_NOW + _GRACE_BUDGET_WINDOW_SECONDS) - (_NOW + 200.0)

    def test_an_unspent_card_needs_no_replenishment(self) -> None:
        """With nothing charged the whole allowance is available and no wait is quoted."""
        status = WholeCardResidencyLedger().grace_budget_status(0, now=_NOW)
        assert status.spent_seconds == 0.0
        assert status.remaining_seconds == _GRACE_BUDGET_SECONDS
        assert status.replenish_in_seconds == 0.0


class TestGovernorDeferral:
    """A head held off the card by the rate limiter is recorded as standing down, for the limiter's window."""

    def test_the_wait_runs_from_the_first_deferral(self) -> None:
        """Consecutive deferrals of one head report the wait since the first."""
        ledger = WholeCardResidencyLedger()
        assert ledger.note_governor_defer(0, model="heavy-model", now=_NOW) == 0.0
        assert ledger.note_governor_defer(0, model="heavy-model", now=_NOW + 10.0) == 10.0
        assert ledger.governor_deferred_head(0, now=_NOW + 10.0) == "heavy-model"

    def test_the_record_is_bounded_by_the_establish_window(self) -> None:
        """A deferral cannot outlast the limiter's window, so a stale record stops excusing the queue."""
        ledger = WholeCardResidencyLedger()
        ledger.note_governor_defer(0, model="heavy-model", now=_NOW)

        assert ledger.governor_deferred_head(0, now=_NOW + _ESTABLISH_WINDOW_SECONDS - 1.0) == "heavy-model"
        assert ledger.governor_deferred_head(0, now=_NOW + _ESTABLISH_WINDOW_SECONDS) is None
        assert ledger.any_governor_defer_active(now=_NOW + _ESTABLISH_WINDOW_SECONDS) is False

    def test_a_new_head_does_not_inherit_the_previous_wait(self) -> None:
        """The wait is one head's, so a different model starts its own."""
        ledger = WholeCardResidencyLedger()
        ledger.note_governor_defer(0, model="heavy-model", now=_NOW)
        assert ledger.note_governor_defer(0, model="other-heavy-model", now=_NOW + _ESTABLISH_WINDOW_SECONDS) == 0.0
        assert ledger.governor_deferred_head(0, now=_NOW + _ESTABLISH_WINDOW_SECONDS) == "other-heavy-model"

    def test_clearing_the_deferral_restarts_the_next_wait(self) -> None:
        """Once the limiter lets a head through, the next deferral is timed from scratch."""
        ledger = WholeCardResidencyLedger()
        ledger.note_governor_defer(0, model="heavy-model", now=_NOW)
        ledger.clear_governor_defer(0, now=_NOW + 1.0)
        assert ledger.governor_deferred_head(0, now=_NOW + 1.0) is None
        assert ledger.note_governor_defer(0, model="heavy-model", now=_NOW + _ESTABLISH_WINDOW_SECONDS + 1.0) == 0.0

    def test_clearing_a_recorded_deferral_logs_the_seconds_held(self) -> None:
        """A cleared record logs its model and hold; a clear with no record logs nothing."""
        ledger = WholeCardResidencyLedger()
        ledger.note_governor_defer(0, model="heavy-model", now=_NOW)
        messages: list[str] = []
        sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
        try:
            ledger.clear_governor_defer(0, now=_NOW + 42.0)
            ledger.clear_governor_defer(0, now=_NOW + 50.0)
        finally:
            logger.remove(sink_id)

        cleared = [line for line in messages if "governor deferral" in line]
        assert cleared == ["Whole-card governor deferral of heavy-model on card 0 cleared after 42s held."]

    def test_the_deferral_is_per_card(self) -> None:
        """One card's held head says nothing about another card's."""
        ledger = WholeCardResidencyLedger()
        ledger.note_governor_defer(0, model="heavy-model", now=_NOW)
        assert ledger.note_governor_defer(1, model="heavy-model", now=_NOW + 100.0) == 0.0
        assert ledger.governor_deferred_head(1, now=_NOW + 100.0) == "heavy-model"


class TestMaxCoresidentForPeak:
    """The sizing rule for how many live contexts a rejected peak can co-reside with."""

    def test_unsizable_without_total_vram(self) -> None:
        """No reported total VRAM means the depth cannot be sized."""
        assert (
            max_coresident_for_peak(
                total_vram_mb=None,
                per_process_overhead_mb=1200.0,
                marginal_overhead_mb=500.0,
                peak_mb=8000.0,
                reserve_mb=1000.0,
            )
            is None
        )

    def test_tight_budget_floors_at_one_context(self) -> None:
        """A peak that leaves less than one full context still allows the job's own context."""
        assert (
            max_coresident_for_peak(
                total_vram_mb=16000.0,
                per_process_overhead_mb=1200.0,
                marginal_overhead_mb=500.0,
                peak_mb=15000.0,
                reserve_mb=500.0,
            )
            == 1
        )

    def test_marginal_prices_additional_contexts(self) -> None:
        """Beyond the first full-cost context, each extra context costs only the marginal."""
        # Budget = 16000 - 8000 - 1000 = 7000; first context 1200, then (7000-1200)//500 = 11 more.
        assert (
            max_coresident_for_peak(
                total_vram_mb=16000.0,
                per_process_overhead_mb=1200.0,
                marginal_overhead_mb=500.0,
                peak_mb=8000.0,
                reserve_mb=1000.0,
            )
            == 12
        )

    def test_unmeasured_marginal_falls_back_to_full_cost(self) -> None:
        """An unmeasured marginal prices every context at the full first-context cost."""
        # Budget = 7000; first context 1200, then (7000-1200)//1200 = 4 more.
        assert (
            max_coresident_for_peak(
                total_vram_mb=16000.0,
                per_process_overhead_mb=1200.0,
                marginal_overhead_mb=None,
                peak_mb=8000.0,
                reserve_mb=1000.0,
            )
            == 5
        )


class TestWholeCardResidencyMachine:
    """The machine owns pure whole-card transition decisions."""

    def test_residency_demand_requires_enabled_head_and_teardown_need(self) -> None:
        """Only a head with a teardown forecast enters the residency pipeline."""
        machine = WholeCardResidencyMachine()
        forecast = StreamForecast(
            weights_mb=12_000.0,
            reserve_mb=2_000.0,
            free_now_mb=1_000.0,
            free_if_alone_mb=14_000.0,
            free_after_model_evict_mb=10_000.0,
            total_vram_mb=16_000.0,
            per_process_overhead_mb=1_000.0,
        )
        # Four live contexts against a three-context budget, so the reduction the branch proposes has
        # something to reduce and the demand is not suppressed for want of a remedy.
        assert machine.residency_demanded(forecast, enabled=True, is_head_blocker=True, live_inference_process_count=4)
        assert not machine.residency_demanded(
            forecast,
            enabled=False,
            is_head_blocker=True,
            live_inference_process_count=4,
        )
        assert not machine.residency_demanded(
            forecast,
            enabled=True,
            is_head_blocker=False,
            live_inference_process_count=4,
        )

    def test_a_reduction_with_nothing_to_reduce_is_not_a_residency_demand(self) -> None:
        """A process-count-reduction claim is refused when the budget already holds every live context.

        The branch's whole premise is that the live inference contexts over-commit the card and stopping some
        of them cures it. When the budget says more contexts fit than are running, the shortfall is made of
        charges the teardown cannot reclaim, and the residency machinery (pop monopoly, retention hold,
        sibling eviction) would only reach a topology the card is already in.
        """
        machine = WholeCardResidencyMachine()
        # Moderate weights on a 16GB card whose siblings-present floor is squeezed by charges no inference
        # teardown gives back, so the reduction branch reads True while thirteen contexts would still fit.
        forecast = StreamForecast(
            weights_mb=8_832.0,
            reserve_mb=1_519.0,
            base_reserve_mb=1_519.0,
            free_now_mb=8_000.0,
            free_if_alone_mb=15_030.0,
            free_after_model_evict_mb=8_718.0,
            total_vram_mb=16_384.0,
            per_process_overhead_mb=1_354.0,
            marginal_process_overhead_mb=384.0,
            # Safety's resident weights, the post-processing lane's context, and the image lane's decode
            # spike: the whole of the shortfall, and none of it an inference context.
            unreclaimable_charge_mb=5_928.0,
        )
        assert forecast.needs_process_count_reduction is True
        assert forecast.needs_exclusive_residency is False
        target = forecast.max_resident_processes()
        assert target is not None and target >= 2

        assert not machine.residency_demanded(
            forecast,
            enabled=True,
            is_head_blocker=True,
            live_inference_process_count=2,
        )
        # Run the pool past the budget and the same forecast demands the card again: there is now a context
        # for the reduction to take.
        assert machine.residency_demanded(
            forecast,
            enabled=True,
            is_head_blocker=True,
            live_inference_process_count=target + 1,
        )

    def test_a_deficit_larger_than_the_unreclaimable_charges_still_demands_the_card(self) -> None:
        """A card carrying no unreclaimable charges keeps its reduction demand, however roomy the budget reads.

        The suppression rests on the deficit being attributable to charges a teardown cannot reclaim. Where
        the forecast reports none, the live contexts are the only thing the shortfall can be made of and the
        reduction is exactly the right remedy.
        """
        machine = WholeCardResidencyMachine()
        forecast = StreamForecast(
            weights_mb=8_832.0,
            reserve_mb=1_519.0,
            base_reserve_mb=1_519.0,
            free_now_mb=8_000.0,
            free_if_alone_mb=15_030.0,
            free_after_model_evict_mb=8_718.0,
            total_vram_mb=16_384.0,
            per_process_overhead_mb=1_354.0,
            marginal_process_overhead_mb=384.0,
        )
        assert forecast.needs_process_count_reduction is True
        assert machine.residency_demanded(
            forecast,
            enabled=True,
            is_head_blocker=True,
            live_inference_process_count=2,
        )

    def test_the_suppression_never_reaches_a_weight_dominant_claim(self) -> None:
        """A model that needs sole residency keeps the card however many contexts the budget says fit.

        Sole residency is a statement about the weights, not about context arithmetic, so it is decided before
        the reduction branch and its suppression.
        """
        machine = WholeCardResidencyMachine()
        forecast = StreamForecast(
            weights_mb=11_500.0,
            reserve_mb=2_500.0,
            base_reserve_mb=1_519.0,
            free_now_mb=3_000.0,
            free_if_alone_mb=15_030.0,
            free_after_model_evict_mb=14_646.0,
            total_vram_mb=16_384.0,
            per_process_overhead_mb=1_354.0,
            marginal_process_overhead_mb=384.0,
            wants_whole_card=True,
        )
        assert forecast.needs_exclusive_residency is True
        assert machine.residency_demanded(
            forecast,
            enabled=True,
            is_head_blocker=True,
            live_inference_process_count=1,
        )

    def test_an_unsized_forecast_names_no_process_target(self) -> None:
        """A forecast that cannot size the card reports None, which is not the same statement as one.

        Sole residency is a measured verdict. Where the card was never sized (no reported total VRAM, or no
        forecast at all), reporting 1 would hand the caller a teardown depth nobody measured.
        """
        machine = WholeCardResidencyMachine()
        unsized = StreamForecast(
            weights_mb=12_000.0,
            reserve_mb=2_000.0,
            free_now_mb=1_000.0,
            free_if_alone_mb=14_000.0,
            free_after_model_evict_mb=10_000.0,
            total_vram_mb=None,
            per_process_overhead_mb=1_000.0,
        )
        assert machine.target_process_count(unsized) is None
        assert machine.target_process_count(None) is None

    def test_an_unsized_target_leaves_the_process_count_leg_satisfied(self) -> None:
        """With no depth to converge on, readiness turns on the other legs rather than parking forever."""
        machine = WholeCardResidencyMachine()
        unsized = StreamForecast(
            weights_mb=12_000.0,
            reserve_mb=2_000.0,
            free_now_mb=1_000.0,
            free_if_alone_mb=14_000.0,
            free_after_model_evict_mb=10_000.0,
            total_vram_mb=None,
            per_process_overhead_mb=1_000.0,
        )
        # Four live processes and no target: the count cannot gate, but the live weight fit still can.
        assert machine.teardown_complete(
            unsized,
            loaded_process_count=4,
            safety_clear_of_card=True,
            weights_fit_live=True,
            drain_backstop_elapsed=False,
        )
        # The other legs keep gating: safety has not left the card yet.
        assert not machine.teardown_complete(
            unsized,
            loaded_process_count=4,
            safety_clear_of_card=False,
            weights_fit_live=True,
            drain_backstop_elapsed=False,
        )

    def test_teardown_complete_requires_target_and_safety_then_live_fit_or_backstop(self) -> None:
        """The readiness query mirrors the scheduler's structural teardown gate."""
        machine = WholeCardResidencyMachine()
        # A measured marginal is pinned so the teardown target is sole residency (1): with an unmeasured
        # marginal the forecast now seeds a small per-context constant, under which a second 13GB-model
        # context would nominally fit and the target would read 2. The gate mechanics under test are the
        # sole-residency ones, so the marginal is fixed to a value the card-filling weights do not admit twice.
        forecast = StreamForecast(
            weights_mb=13_000.0,
            reserve_mb=1_500.0,
            free_now_mb=1_000.0,
            free_if_alone_mb=14_500.0,
            free_after_model_evict_mb=10_000.0,
            total_vram_mb=16_000.0,
            per_process_overhead_mb=1_000.0,
            marginal_process_overhead_mb=600.0,
        )
        assert not machine.teardown_complete(
            forecast,
            loaded_process_count=2,
            safety_clear_of_card=True,
            weights_fit_live=True,
            drain_backstop_elapsed=False,
        )
        assert not machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=False,
            weights_fit_live=True,
            drain_backstop_elapsed=False,
        )
        assert machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=False,
            drain_backstop_elapsed=True,
        )

    def test_teardown_complete_waits_for_post_process_lane_to_vacate_the_card(self) -> None:
        """A residency that must stop the post-processing lane holds the head until that lane is gone.

        The lane's CUDA context is only freed when its process exits, so admitting the head while it is still
        resident (even with the weights nominally fitting) is exactly what leaves too little room and streams
        the weights. The gate must therefore wait on the structural ``post_process_cleared`` signal.
        """
        machine = WholeCardResidencyMachine()
        forecast = StreamForecast(
            weights_mb=11_500.0,
            reserve_mb=1_500.0,
            free_now_mb=14_000.0,
            free_if_alone_mb=15_000.0,
            free_after_model_evict_mb=13_000.0,
            total_vram_mb=16_000.0,
            per_process_overhead_mb=1_000.0,
        )
        # Sole residency reached, safety off, weights read as fitting live: but the lane has not yet vacated.
        assert not machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            post_process_pause_required=True,
            post_process_cleared=False,
            weights_fit_live=True,
            drain_backstop_elapsed=True,
        )
        # Once the lane is gone the head may load.
        assert machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            post_process_pause_required=True,
            post_process_cleared=True,
            weights_fit_live=True,
            drain_backstop_elapsed=True,
        )
        # A residency on a card the lane does not occupy never waits on it (default: not required, cleared).
        assert machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=True,
            drain_backstop_elapsed=False,
        )


class TestStructuralCompletionLatch:
    """The readiness query records when the teardown's structural legs first all passed."""

    @staticmethod
    def _machine() -> WholeCardResidencyMachine:
        """A machine holding one residency on card 0, granted at ``_NOW``."""
        machine = WholeCardResidencyMachine()
        machine.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 300.0,
            now=_NOW,
        )
        return machine

    @staticmethod
    def _forecast() -> StreamForecast:
        """A card-filling forecast whose teardown target is sole residency."""
        return StreamForecast(
            weights_mb=13_000.0,
            reserve_mb=1_500.0,
            free_now_mb=1_000.0,
            free_if_alone_mb=14_500.0,
            free_after_model_evict_mb=10_000.0,
            total_vram_mb=16_000.0,
            per_process_overhead_mb=1_000.0,
            marginal_process_overhead_mb=600.0,
        )

    def test_a_slow_teardown_does_not_start_the_backstop(self) -> None:
        """While siblings are still resident the latch stays unset, so the backstop is not running."""
        machine = self._machine()
        forecast = self._forecast()
        assert not machine.teardown_complete(
            forecast,
            loaded_process_count=3,
            safety_clear_of_card=True,
            weights_fit_live=False,
            drain_backstop_elapsed=False,
            device_index=0,
            now=_NOW + 200.0,
        )
        assert machine.state_for(0).structural_complete_at == 0.0
        assert not machine.drain_backstop_elapsed(0, now=_NOW + 200.0, settle_seconds=20.0)

    def test_the_latch_stamps_once_and_then_holds(self) -> None:
        """The first structurally-complete ask stamps the clock; later asks leave it alone."""
        machine = self._machine()
        forecast = self._forecast()
        machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=False,
            drain_backstop_elapsed=False,
            device_index=0,
            now=_NOW + 200.0,
        )
        assert machine.state_for(0).structural_complete_at == _NOW + 200.0
        machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=False,
            drain_backstop_elapsed=False,
            device_index=0,
            now=_NOW + 210.0,
        )
        assert machine.state_for(0).structural_complete_at == _NOW + 200.0
        assert not machine.drain_backstop_elapsed(0, now=_NOW + 215.0, settle_seconds=20.0)
        assert machine.drain_backstop_elapsed(0, now=_NOW + 220.0, settle_seconds=20.0)

    def test_a_re_established_grant_does_not_inherit_an_elapsed_backstop(self) -> None:
        """A retry tears the card down again, so its backstop starts from the new teardown."""
        machine = self._machine()
        forecast = self._forecast()
        machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=False,
            drain_backstop_elapsed=False,
            device_index=0,
            now=_NOW,
        )
        assert machine.drain_backstop_elapsed(0, now=_NOW + 100.0, settle_seconds=20.0)
        machine.record_restore(0, now=_NOW + 90.0)
        machine.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 400.0,
            now=_NOW + 100.0,
        )
        assert not machine.drain_backstop_elapsed(0, now=_NOW + 100.0, settle_seconds=20.0)

    def test_a_reuse_re_ask_keeps_a_converged_residencys_backstop(self) -> None:
        """A later job for the model the card already holds does not restart the drain clock.

        The card is already converged and drained for that model; restarting the backstop on every re-ask
        would re-park a head behind a teardown that finished long ago.
        """
        machine = self._machine()
        forecast = self._forecast()
        machine.teardown_complete(
            forecast,
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=False,
            drain_backstop_elapsed=False,
            device_index=0,
            now=_NOW,
        )
        machine.record_grant(
            0,
            model="heavy-model",
            forecast=None,
            cooldown_until=_NOW + 400.0,
            now=_NOW + 100.0,
        )
        assert machine.state_for(0).structural_complete_at == _NOW
        assert machine.drain_backstop_elapsed(0, now=_NOW + 100.0, settle_seconds=20.0)

    def test_omitting_the_clock_records_nothing(self) -> None:
        """A caller that only wants the answer (the ledger's pure query form) latches nothing."""
        machine = self._machine()
        assert machine.teardown_complete(
            self._forecast(),
            loaded_process_count=1,
            safety_clear_of_card=True,
            weights_fit_live=True,
            drain_backstop_elapsed=False,
            device_index=0,
        )
        assert machine.state_for(0).structural_complete_at == 0.0


class TestDominantModelRun:
    """A rung-1 grant is a run: it claims the offer and tears nothing down, so it charges no churn."""

    _MAX_HOLD = 180.0

    @staticmethod
    def _run_ledger(model: str = "flux") -> WholeCardResidencyMachine:
        ledger = WholeCardResidencyMachine()
        ledger.record_grant(
            None,
            model=model,
            forecast=None,
            cooldown_until=_NOW + 45.0,
            now=_NOW,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )
        return ledger

    def test_a_run_claims_the_offer_without_a_grace_window_or_a_governor_charge(self) -> None:
        """The run claims the offer, yet the supervisor excuses no held queue and no churn governor counts it."""
        ledger = self._run_ledger()
        state = ledger.state_for(None)
        assert state.rung is DominanceRung.CANNOT_CO_SAMPLE
        assert ledger.teardown_held() == []
        claim = ledger.pop_claim(None, now=_NOW + 1.0, max_hold_seconds=self._MAX_HOLD)
        assert claim is not None and claim.model == "flux"
        assert not ledger.grace_active(
            now=_NOW + 1.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        )
        assert (
            ledger.phase(None, now=_NOW + 1.0, establish_grace_seconds=_ESTABLISH_GRACE)[1] is WholeCardPhase.HOLDING
        )
        assert not ledger.min_hold_active(None, now=_NOW + 1.0)
        assert len(state.establishments) == 0
        assert ledger.grace_budget_status(None, now=_NOW + 1.0).spent_seconds == 0.0

    def test_a_rung_two_ask_for_the_run_model_is_an_establishment(self) -> None:
        """The teardown starting over a run restarts every clock and counts toward the rate limiter."""
        ledger = self._run_ledger()
        kind = ledger.record_grant(
            None,
            model="flux",
            forecast=None,
            cooldown_until=_NOW + 100.0,
            now=_NOW + 10.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            rung=DominanceRung.CANNOT_CO_RESIDE,
        )
        state = ledger.state_for(None)
        assert kind is WholeCardGrantKind.ESTABLISH
        assert state.rung is DominanceRung.CANNOT_CO_RESIDE
        assert state.established_at == _NOW + 10.0
        assert ledger.min_hold_active(None, now=_NOW + 11.0)
        assert len(state.establishments) == 1

    def test_a_rung_one_ask_never_demotes_a_teardown(self) -> None:
        """A run ask for a model a rung-2 residency holds is a reuse that leaves the teardown standing."""
        ledger = _granted_ledger(model="flux")
        kind = ledger.record_grant(
            None,
            model="flux",
            forecast=None,
            cooldown_until=_NOW + 100.0,
            now=_NOW + 10.0,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )
        assert kind is WholeCardGrantKind.REUSE
        assert ledger.state_for(None).rung is DominanceRung.CANNOT_CO_RESIDE

    def test_a_run_end_opens_no_restore_window(self) -> None:
        """A run stopped nothing, so its end leaves the supervisor and the grace budget untouched."""
        ledger = self._run_ledger()
        ledger.record_run_end(None)
        state = ledger.state_for(None)
        assert state.model is None
        assert state.restore_at == 0.0
        assert not ledger.grace_active(
            now=_NOW + 1.0,
            establish_grace_seconds=_ESTABLISH_GRACE,
            restore_grace_seconds=_RESTORE_GRACE,
        )
        assert ledger.grace_budget_status(None, now=_NOW + 1.0).spent_seconds == 0.0


class TestTerminalFaultClaimEnd:
    """A terminal fault of the claimed model ends the claim; a fault of another model does not."""

    _MAX_HOLD = 180.0

    def test_a_fault_of_the_claimed_model_releases_the_claim_and_its_retention(self) -> None:
        """The claim stops narrowing the offer and the residency stops being retained past its own work."""
        ledger = _granted_ledger(model="qwen")
        assert ledger.note_terminal_fault("qwen", now=_NOW + 5.0) is True
        assert ledger.pop_claim(None, now=_NOW + 6.0, max_hold_seconds=self._MAX_HOLD) is None
        assert ledger.pop_claim_retention_ended(None, now=_NOW + 6.0, max_hold_seconds=self._MAX_HOLD)
        assert ledger.note_terminal_fault("qwen", now=_NOW + 7.0) is False

    def test_a_fault_of_another_model_leaves_the_claim_standing(self) -> None:
        """Only the claimed model's own failure says the narrowed offer feeds the card failing work."""
        ledger = _granted_ledger(model="qwen")
        assert ledger.note_terminal_fault("sdxl", now=_NOW + 5.0) is False
        assert ledger.note_terminal_fault(None, now=_NOW + 5.0) is False
        assert ledger.pop_claim(None, now=_NOW + 6.0, max_hold_seconds=self._MAX_HOLD) is not None

    def test_the_tracker_names_the_terminal_fault_end(self) -> None:
        """The release edge and the status surface name the fault, never the residency or the hold."""
        ledger = _granted_ledger(model="qwen")
        tracker = WholeCardPopClaimTracker()
        tracker.disclose_edge(ledger.pop_claim(None, now=_NOW + 1.0, max_hold_seconds=self._MAX_HOLD), now=_NOW + 1.0)
        ledger.note_terminal_fault("qwen", now=_NOW + 5.0)
        tracker.note_terminal_fault_release()
        tracker.disclose_edge(ledger.pop_claim(None, now=_NOW + 5.0, max_hold_seconds=self._MAX_HOLD), now=_NOW + 5.0)
        assert tracker.recent_release(_NOW + 6.0) is WholeCardPopClaimRelease.TERMINAL_FAULT


class TestReleasedTeardownRecord:
    """A restore records the released rung-2 model for its card until the card's next grant, and counts it."""

    def test_a_restore_records_the_released_model_and_counts_the_release(self) -> None:
        """The record holds the model for the released card only, and the model's count rises by one."""
        ledger = _granted_ledger(0, model="krea")
        assert ledger.released_teardown_model(0) is None
        assert ledger.teardown_release_counts() == {}

        ledger.record_restore(0, now=_NOW + 100.0)

        assert ledger.released_teardown_model(0) == "krea"
        assert ledger.released_teardown_model(1) is None
        assert ledger.teardown_release_counts() == {"krea": 1}
        assert not ledger.any_held()

    def test_a_restore_on_a_card_whose_grace_allowance_is_spent_still_records_the_release(self) -> None:
        """The record does not depend on the restore opening a grace window."""
        ledger = WholeCardResidencyLedger()
        grants_to_spend_the_allowance = int(_GRACE_BUDGET_SECONDS // _ESTABLISH_GRACE) + 1
        for index in range(grants_to_spend_the_allowance):
            ledger.record_grant(
                None,
                model=f"model-{index}",
                forecast=None,
                cooldown_until=_NOW,
                now=_NOW + index,
                establish_grace_seconds=_ESTABLISH_GRACE,
            )
        if not ledger.grace_budget_exhausted(None, now=_NOW + grants_to_spend_the_allowance):
            raise AssertionError("precondition: the card's grace allowance is spent")

        ledger.record_restore(
            None,
            now=_NOW + grants_to_spend_the_allowance,
            restore_grace_seconds=_RESTORE_GRACE,
        )

        released = f"model-{grants_to_spend_the_allowance - 1}"
        assert ledger.released_teardown_model(None) == released
        assert ledger.teardown_release_counts() == {released: 1}

    def test_the_next_grant_of_either_rung_ends_the_record_and_keeps_the_count(self) -> None:
        """The card's lanes belong to the new grant, so the record ends. The count is kept."""
        for rung in (DominanceRung.CANNOT_CO_RESIDE, DominanceRung.CANNOT_CO_SAMPLE):
            ledger = _granted_ledger(model="krea")
            ledger.record_restore(None, now=_NOW + 100.0)

            ledger.record_grant(
                None,
                model="sdxl",
                forecast=None,
                cooldown_until=_NOW + 400.0,
                now=_NOW + 110.0,
                rung=rung,
            )

            assert ledger.released_teardown_model(None) is None, rung
            assert ledger.teardown_release_counts() == {"krea": 1}, rung

    def test_a_second_release_of_the_same_model_raises_its_count(self) -> None:
        """Each release is counted, so a polling reader can detect a release that happened between two reads."""
        ledger = _granted_ledger(model="krea")
        ledger.record_restore(None, now=_NOW + 100.0)
        ledger.record_grant(None, model="krea", forecast=None, cooldown_until=_NOW + 400.0, now=_NOW + 110.0)
        assert ledger.released_teardown_model(None) is None

        ledger.record_restore(None, now=_NOW + 200.0)

        assert ledger.released_teardown_model(None) == "krea"
        assert ledger.teardown_release_counts() == {"krea": 2}

    def test_a_run_end_does_not_record_or_count_a_release(self) -> None:
        """A rung-1 run did not tear anything down, and its model can serve its next job in place."""
        ledger = WholeCardResidencyLedger()
        ledger.record_grant(
            None,
            model="flux",
            forecast=None,
            cooldown_until=_NOW + 300.0,
            now=_NOW,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )

        ledger.record_run_end(None)

        assert ledger.released_teardown_model(None) is None
        assert ledger.teardown_release_counts() == {}

    def test_a_run_end_keeps_an_earlier_release_record_off_the_card(self) -> None:
        """The run's grant already ended the record, and the run's end does not bring it back."""
        ledger = _granted_ledger(model="krea")
        ledger.record_restore(None, now=_NOW + 100.0)
        ledger.record_grant(
            None,
            model="flux",
            forecast=None,
            cooldown_until=_NOW + 400.0,
            now=_NOW + 110.0,
            rung=DominanceRung.CANNOT_CO_SAMPLE,
        )

        ledger.record_run_end(None)

        assert ledger.released_teardown_model(None) is None


class TestJobsDispatchedUnderAGrant:
    """A job dispatched under a grant ends the minimum hold. One dispatched without a grant ends a release record."""

    def test_a_dispatched_job_of_the_held_model_ends_the_minimum_hold_where_the_caller_says_so(self) -> None:
        """A job dispatched under the grant ends the hold only for a caller on a host that paces the model's return."""
        ledger = _granted_ledger(0)
        assert ledger.min_hold_active(0, now=_NOW + 10.0, served_work_ends_hold=True) is True
        disclosure = ledger.min_hold_disclosure(0, now=_NOW + 10.0, served_work_ends_hold=True)
        assert disclosure is not None
        assert "has not run a job since" in disclosure

        ledger.note_job_dispatched(0, model="heavy-model")

        assert ledger.state_for(0).jobs_dispatched == 1
        assert ledger.min_hold_active(0, now=_NOW + 10.0, served_work_ends_hold=True) is False
        assert ledger.min_hold_disclosure(0, now=_NOW + 10.0, served_work_ends_hold=True) is None

    def test_a_dispatched_job_does_not_end_the_minimum_hold_by_default(self) -> None:
        """Unless the caller passes ``served_work_ends_hold``, served jobs do not shorten the hold."""
        ledger = _granted_ledger(0)
        ledger.note_job_dispatched(0, model="heavy-model")

        assert ledger.min_hold_active(0, now=_NOW + 10.0) is True
        disclosure = ledger.min_hold_disclosure(0, now=_NOW + 10.0)
        assert disclosure is not None
        assert "has not run a job since" not in disclosure
        assert ledger.min_hold_active(0, now=_NOW + _MIN_HOLD_SECONDS) is False

    def test_a_job_of_another_model_or_on_another_card_does_not_count(self) -> None:
        """Only a job of the held model on the residency's own card counts toward the grant."""
        ledger = _granted_ledger(0)

        ledger.note_job_dispatched(0, model="light-model")
        ledger.note_job_dispatched(1, model="heavy-model")
        ledger.note_job_dispatched(0, model=None)

        assert ledger.state_for(0).jobs_dispatched == 0
        assert ledger.min_hold_active(0, now=_NOW + 10.0, served_work_ends_hold=True) is True

    def test_a_new_establishment_starts_the_count_again(self) -> None:
        """A restore and a later establishment each start from zero, and a reuse keeps the count."""
        ledger = _granted_ledger(0)
        ledger.note_job_dispatched(0, model="heavy-model")
        reuse = ledger.record_grant(
            0, model="heavy-model", forecast=None, cooldown_until=_NOW + 400.0, now=_NOW + 20.0
        )
        assert reuse is WholeCardGrantKind.REUSE
        assert ledger.state_for(0).jobs_dispatched == 1

        ledger.record_restore(0, now=_NOW + 30.0)
        assert ledger.state_for(0).jobs_dispatched == 0

        ledger.record_grant(0, model="heavy-model", forecast=None, cooldown_until=_NOW + 400.0, now=_NOW + 40.0)
        assert ledger.state_for(0).jobs_dispatched == 0
        assert ledger.min_hold_active(0, now=_NOW + 41.0, served_work_ends_hold=True) is True

    def test_a_grant_for_another_model_on_a_held_card_starts_the_count_again(self) -> None:
        """A grant that replaces the held model is an establishment, so the previous model's jobs are not counted."""
        ledger = _granted_ledger(0)
        ledger.note_job_dispatched(0, model="heavy-model")

        kind = ledger.record_grant(0, model="other-heavy", forecast=None, cooldown_until=_NOW + 400.0, now=_NOW + 20.0)

        assert kind is WholeCardGrantKind.ESTABLISH
        assert ledger.state_for(0).jobs_dispatched == 0
        assert ledger.min_hold_active(0, now=_NOW + 21.0, served_work_ends_hold=True) is True

    def test_a_dispatch_without_a_grant_ends_the_released_teardown_record(self) -> None:
        """A job of the released model dispatched without a grant ends the record and keeps the count."""
        ledger = _granted_ledger(0, model="krea")
        ledger.record_restore(0, now=_NOW + 100.0)

        ledger.note_job_dispatched(0, model="another-model")
        assert ledger.released_teardown_model(0) == "krea"

        ledger.note_job_dispatched(0, model="krea")

        assert ledger.released_teardown_model(0) is None
        assert ledger.teardown_release_counts() == {"krea": 1}
        assert ledger.state_for(0).jobs_dispatched == 0

    def test_the_establish_rate_limiter_bounds_releases_that_follow_served_work(self) -> None:
        """A card that is released after each served job is deferred at its third establishment in the window.

        The minimum hold does not keep a residency that has run a job, so the establish-rate limiter is what
        bounds how often such a card is torn down and restored.
        """
        ledger = WholeCardResidencyLedger()
        for index in range(_ESTABLISH_WINDOW_LIMIT):
            granted_at = _NOW + index * 30.0
            assert ledger.governor_hold(0, now=granted_at) is None
            ledger.record_grant(
                0, model="heavy-model", forecast=None, cooldown_until=granted_at + 45.0, now=granted_at
            )
            ledger.note_job_dispatched(0, model="heavy-model")
            assert ledger.min_hold_active(0, now=granted_at + 20.0, served_work_ends_hold=True) is False
            ledger.record_restore(0, now=granted_at + 20.0)

        third_ask_at = _NOW + _ESTABLISH_WINDOW_LIMIT * 30.0
        assert ledger.governor_hold(0, now=third_ask_at) is not None
        assert ledger.governor_hold(0, now=_NOW + _ESTABLISH_WINDOW_SECONDS + 1.0) is None
