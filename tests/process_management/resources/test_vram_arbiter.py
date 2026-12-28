"""Unit tests for the single VRAM arbiter's decision surface and observability counters.

The arbiter reasons from measured truth: a request fits iff its candidate outstanding cost fits the frozen
device-free reading net of the outstanding reservations that reading does not yet reflect and the one noise
buffer. There is no committed floor, no baseline term, and no foreign-pressure concept in the admission path:
those quantities are physically inside the device-free reading.
"""

from __future__ import annotations

import pytest
from loguru import logger

from horde_worker_regen.process_management.resources.admission_identity import (
    TenantLane,
    admission_noise_buffer_mb,
)
from horde_worker_regen.process_management.resources.vram_arbiter import (
    _CEILING_ATTEMPT_OVERSHOOT_CAP_MB,
    _CEILING_ATTEMPT_OVERSHOOT_FRACTION,
    _FIRST_PARTY_TEARDOWN_GRACE_SECONDS,
    _STARVATION_DIAGNOSTIC_SECONDS,
    ActuatorCommandKind,
    DeviceVramState,
    MeasuredVramSnapshot,
    VramArbiter,
    VramDisposition,
    VramRequest,
    VramRequestKind,
    VramVerdict,
    card_can_seat,
)


def _snapshot(state: DeviceVramState, *, device_index: int = 0) -> MeasuredVramSnapshot:
    """Wrap a single device state in a one-card snapshot."""
    return MeasuredVramSnapshot(devices={device_index: state})


def _roomy_state(**overrides: object) -> DeviceVramState:
    """A card with an ample device-free reading and no outstanding reservations, so an ordinary candidate fits.

    The floor noise buffer (512 MB) is left as the default so the admission arithmetic reads cleanly:
    available = device_free - reservations - 512. To simulate pressure a test lowers ``device_free_mb``; to
    stack admitted-but-unmaterialised demand it raises ``planned_unmaterialized_mb``.
    """
    defaults: dict[str, object] = {
        "total_vram_mb": 24000.0,
        "baseline_mb": 1000.0,
        "committed_vram_mb": 2000.0,
        "planned_unmaterialized_mb": 0.0,
        "committed_is_stale": False,
        "device_free_mb": 21000.0,
    }
    defaults.update(overrides)
    return DeviceVramState(**defaults)  # type: ignore[arg-type]


def _preload(**overrides: object) -> VramRequest:
    """A preload request with a moderate candidate delta, overridable per test."""
    defaults: dict[str, object] = {
        "kind": VramRequestKind.PRELOAD,
        "job_label": "model_a",
        "baseline": "stable_diffusion_xl",
        "device_index": 0,
        "candidate_delta_mb": 6000.0,
    }
    defaults.update(overrides)
    return VramRequest(**defaults)  # type: ignore[arg-type]


class TestAdmissionPath:
    """The measured-truth admission identity's dispositions and the escalation ladder."""

    def test_fits_when_candidate_fits_available_room(self) -> None:
        """A candidate whose cost fits the device-free reading net of the noise buffer admits."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state()))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=6000.0))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.admits is True
        assert verdict.measured.available_known is True

    def test_defer_offers_safety_weight_demotion_to_any_request_kind(self) -> None:
        """A dispatch short of room is offered the in-place safety demotion; cycling safety stays PP-only."""
        arbiter = VramArbiter()
        state = _roomy_state(
            device_free_mb=5000.0,
            safety_context_count=1,
            safety_reclaim_allowed=True,
            safety_weights_demotable=True,
        )
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(kind=VramRequestKind.MONOLITHIC_DISPATCH, candidate_delta_mb=5000.0))
        assert verdict.disposition == VramDisposition.DEFER
        kinds = [command.kind for command in verdict.required_actuations]
        assert kinds == [ActuatorCommandKind.DEMOTE_SAFETY_WEIGHTS]

    def test_defer_withholds_demotion_once_the_weights_are_already_demoted(self) -> None:
        """With nothing left to demote the ladder is empty for a dispatch, as before."""
        arbiter = VramArbiter()
        state = _roomy_state(device_free_mb=5000.0, safety_context_count=1, safety_weights_demotable=False)
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(kind=VramRequestKind.MONOLITHIC_DISPATCH, candidate_delta_mb=5000.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.required_actuations == ()

    def test_defer_emits_ladder_commands_in_order(self) -> None:
        """A candidate that overflows the device-free room defers with the ladder in escalation order."""
        arbiter = VramArbiter()
        # available = 5000 - 512 = 4488; a 5000 candidate does not fit, so the ladder is described.
        state = _roomy_state(device_free_mb=5000.0, idle_process_ids=frozenset({7, 3}))
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(
            _preload(
                candidate_delta_mb=5000.0,
                has_reclaimable_idle_model=True,
                can_reduce_live_contexts=True,
            ),
        )
        assert verdict.disposition == VramDisposition.DEFER
        kinds = [command.kind for command in verdict.required_actuations]
        assert kinds == [
            ActuatorCommandKind.RELEASE_CACHE,  # idle pid 3 (sorted first)
            ActuatorCommandKind.RELEASE_CACHE,  # idle pid 7
            ActuatorCommandKind.EVICT_IDLE_MODEL,
            ActuatorCommandKind.REDUCE_LIVE_CONTEXTS,
        ]
        release_targets = [
            c.target_process_id for c in verdict.required_actuations if c.kind == ActuatorCommandKind.RELEASE_CACHE
        ]
        assert release_targets == [3, 7]

    @pytest.mark.parametrize(
        ("request_kind", "eviction_kind"),
        [
            pytest.param(
                VramRequestKind.PP_JOB,
                ActuatorCommandKind.EVICT_COLDEST_IDLE_MODEL,
                id="post_processing_takes_one_coldest_resident",
            ),
            pytest.param(VramRequestKind.PRELOAD, ActuatorCommandKind.EVICT_IDLE_MODEL, id="preload_keeps_the_sweep"),
        ],
    )
    def test_eviction_rung_matches_the_request_kind(
        self,
        request_kind: VramRequestKind,
        eviction_kind: ActuatorCommandKind,
    ) -> None:
        """A lane tenant gets the single-step coldest eviction at the sweep's position; a preload keeps the sweep."""
        arbiter = VramArbiter()
        state = _roomy_state(device_free_mb=5000.0, idle_process_ids=frozenset({3}))
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(
            _preload(kind=request_kind, candidate_delta_mb=5000.0, has_reclaimable_idle_model=True),
        )
        assert verdict.disposition == VramDisposition.DEFER
        kinds = [command.kind for command in verdict.required_actuations]
        assert kinds == [ActuatorCommandKind.RELEASE_CACHE, eviction_kind]

    def test_ladder_omits_commands_that_could_free_nothing(self) -> None:
        """EVICT and REDUCE are emitted only when the request signals they could still free memory."""
        arbiter = VramArbiter()
        state = _roomy_state(device_free_mb=5000.0, idle_process_ids=frozenset({2}))
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(
            _preload(
                candidate_delta_mb=5000.0,
                has_reclaimable_idle_model=False,
                can_reduce_live_contexts=False,
            ),
        )
        assert verdict.disposition == VramDisposition.DEFER
        kinds = [command.kind for command in verdict.required_actuations]
        assert kinds == [ActuatorCommandKind.RELEASE_CACHE]

    def test_release_cache_never_targets_the_requesting_slot(self) -> None:
        """The request's own target slot is never asked to release the cache it is about to load into."""
        arbiter = VramArbiter()
        state = _roomy_state(device_free_mb=5000.0, idle_process_ids=frozenset({4, 9}))
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=5000.0, target_process_id=4))
        release_targets = {
            c.target_process_id for c in verdict.required_actuations if c.kind == ActuatorCommandKind.RELEASE_CACHE
        }
        assert release_targets == {9}

    def test_release_cache_never_targets_a_busy_lane(self) -> None:
        """A busy lane is never a RELEASE_CACHE target even when listed idle by another key."""
        arbiter = VramArbiter()
        state = _roomy_state(
            device_free_mb=5000.0,
            idle_process_ids=frozenset({4, 5}),
            busy_process_ids=frozenset({5}),
        )
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=5000.0))
        release_targets = {
            c.target_process_id for c in verdict.required_actuations if c.kind == ActuatorCommandKind.RELEASE_CACHE
        }
        assert 5 not in release_targets
        assert release_targets == {4}

    def test_deny_when_candidate_cannot_fit_an_empty_card(self) -> None:
        """A candidate larger than an emptied card's room denies (no escalation could seat it)."""
        arbiter = VramArbiter()
        # An empty card offers total - noise = 24000 - 512 = 23488; a candidate above that can never seat.
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=1000.0)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=30000.0))
        assert verdict.disposition == VramDisposition.DENY

    def test_candidate_already_resident_admits_as_a_no_op(self) -> None:
        """A dispatch onto already-resident weights admits even when the device-free reading has no room.

        The resident weights are physically inside the device-free reading already, so the dispatch
        materialises nothing; pricing its activation against the (now tight) reading would withhold a slot that
        is already open.
        """
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=100.0)))
        verdict = arbiter.evaluate(
            _preload(
                kind=VramRequestKind.MONOLITHIC_DISPATCH, candidate_delta_mb=6000.0, candidate_already_resident=True
            ),
        )
        assert verdict.disposition == VramDisposition.FITS
        assert "already resident" in verdict.reason
        assert verdict.measured.fits is False


class TestProportionalNoiseBuffer:
    """A device state's per-card noise buffer flows through the measured verdict it is priced against."""

    def test_verdict_uses_the_device_states_derived_buffer(self) -> None:
        """A 16375MB card assembled with the derived buffer prices room against 818.75, not the floor."""
        total = 16375.0
        state = _roomy_state(
            total_vram_mb=total,
            device_free_mb=12000.0,
            noise_buffer_mb=admission_noise_buffer_mb(total),
        )
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=1000.0))
        assert verdict.measured.noise_buffer_mb == pytest.approx(818.75)

    def test_derived_buffer_denies_a_demand_the_floor_would_admit(self) -> None:
        """The larger derived buffer flips an otherwise-fitting demand that the floor buffer would seat.

        With device-free 700 and a 100 MB candidate: the floor buffer leaves 188 MB of room (fits), the
        derived buffer (818.75) leaves negative room (does not fit).
        """
        total = 16375.0
        floor_state = _roomy_state(total_vram_mb=total, device_free_mb=700.0)
        derived_state = _roomy_state(
            total_vram_mb=total,
            device_free_mb=700.0,
            noise_buffer_mb=admission_noise_buffer_mb(total),
        )
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(floor_state))
        assert arbiter.evaluate(_preload(candidate_delta_mb=100.0)).disposition == VramDisposition.FITS
        arbiter.begin_cycle(_snapshot(derived_state))
        assert arbiter.evaluate(_preload(candidate_delta_mb=100.0)).disposition == VramDisposition.DEFER


class TestRelaxationAndMissingReading:
    """No cycle relaxes to the predictive path; a present card with no device-free reading defers, never denies."""

    def test_missing_snapshot_relaxes_to_fits(self) -> None:
        """Evaluating before a cycle is installed relaxes to admit on the predictive path."""
        arbiter = VramArbiter()
        verdict = arbiter.evaluate(_preload())
        assert verdict.disposition == VramDisposition.FITS

    def test_missing_device_relaxes_to_fits(self) -> None:
        """A request for a card absent from the snapshot relaxes to admit on the predictive path."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(), device_index=1))
        verdict = arbiter.evaluate(_preload(device_index=0))
        assert verdict.disposition == VramDisposition.FITS

    def test_present_card_without_device_free_defers_and_counts(self) -> None:
        """A present card with no device-free reading defers (never denies) and advances the missing counter."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=None)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=6000.0, is_head_of_queue=True))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured.available_known is False
        assert arbiter.device_free_missing_defers == 1

    def test_a_card_past_the_reading_bound_is_admitted_on_the_predictive_path(self) -> None:
        """A card marked as having no reading coming is admitted and no longer counted as a missing-reading defer."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=None, device_free_unavailable=True)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=6000.0, is_head_of_queue=True))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured.available_known is False
        assert arbiter.device_free_missing_defers == 0

    def test_a_reading_is_priced_whatever_the_unavailable_mark_says(self) -> None:
        """With a reading present the identity decides, so a stale mark cannot admit what does not fit."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=1000.0, device_free_unavailable=True)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=6000.0))
        assert verdict.disposition != VramDisposition.FITS
        assert verdict.measured.available_known is True

    def test_missing_device_free_diagnostic_throttled_per_cycle(self) -> None:
        """Two evaluations in one frozen cycle count each defer but warn at most once per card."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=None)))
        arbiter.evaluate(_preload())
        arbiter.evaluate(_preload())
        assert arbiter.device_free_missing_defers == 2


class TestReservationsReduceAvailable:
    """Outstanding reservations are subtracted from the device-free reading and can flip a verdict."""

    def test_reservations_reduce_the_available_room(self) -> None:
        """A candidate that fits the bare reading defers once outstanding reservations claim the room."""
        arbiter = VramArbiter()
        # available without reservations = 10000 - 512 = 9488 (fits 5000); with 6000 reserved = 3488 (does not).
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=10000.0)))
        assert arbiter.evaluate(_preload(candidate_delta_mb=5000.0)).disposition == VramDisposition.FITS
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=10000.0, planned_unmaterialized_mb=6000.0)))
        assert arbiter.evaluate(_preload(candidate_delta_mb=5000.0)).disposition == VramDisposition.DEFER

    def test_own_reservation_is_netted_so_a_reask_never_blocks_on_itself(self) -> None:
        """A re-ask nets its own outstanding reservation out, so its own admitted plan cannot deny it."""
        arbiter = VramArbiter()
        # 6000 reserved would defer a 5000 candidate, but if that reservation is the request's own it nets out.
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=10000.0, planned_unmaterialized_mb=6000.0)))
        blocked = arbiter.evaluate(_preload(candidate_delta_mb=5000.0))
        assert blocked.disposition == VramDisposition.DEFER
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=10000.0, planned_unmaterialized_mb=6000.0)))
        self_owned = arbiter.evaluate(_preload(candidate_delta_mb=5000.0, own_planned_unmaterialized_mb=6000.0))
        assert self_owned.disposition == VramDisposition.FITS

    def test_stacked_reservations_deny_a_second_admission_in_one_window(self) -> None:
        """A reservation booked earlier in the window is seen, so the room is not admitted against twice."""
        arbiter = VramArbiter()
        device_free = 13000.0
        candidate = 6158.0
        dispositions: list[VramDisposition] = []
        planned_mb = 0.0
        for _cycle in range(3):
            arbiter.begin_cycle(
                _snapshot(_roomy_state(device_free_mb=device_free, planned_unmaterialized_mb=planned_mb))
            )
            verdict = arbiter.evaluate(_preload(candidate_delta_mb=candidate))
            dispositions.append(verdict.disposition)
            if verdict.disposition == VramDisposition.FITS:
                planned_mb += candidate
        # available: cycle0 12488 (fits), cycle1 6330 (fits), cycle2 172 (does not: the stacked reservations win).
        assert dispositions[0] == VramDisposition.FITS
        assert dispositions[1] == VramDisposition.FITS
        assert dispositions[2] != VramDisposition.FITS


class TestHeadProtection:
    """A fitting non-head request is withheld when admitting it would leave the head unable to fit.

    A non-head job that takes physical room the head-of-queue job needs starves the head while
    line-skippers consume the card. The room the truthful device-free reading shows belongs to the head:
    a non-head request that would leave less than the head's priced demand defers, holding the room for the head.
    """

    def test_head_admits_into_the_room_the_reading_shows(self) -> None:
        """The true head admits when the device-free reading has physical room for it."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=8000.0)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=5000.0, is_head_of_queue=True))
        assert verdict.disposition == VramDisposition.FITS

    def test_non_head_is_held_when_admitting_it_would_starve_the_head(self) -> None:
        """A non-head request that fits defers when the head could not fit the room it would leave behind."""
        arbiter = VramArbiter()
        # available = 8000 - 512 = 7488; the non-head's 5000 leaves 2488, below the head's 5000 demand.
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=8000.0)))
        verdict = arbiter.evaluate(
            _preload(candidate_delta_mb=5000.0, is_head_of_queue=False, head_outstanding_mb=5000.0),
        )
        assert verdict.disposition == VramDisposition.DEFER
        assert "held for the head" in verdict.reason
        assert arbiter.admission_foreign_pressure_defers == 1

    def test_non_head_admits_when_room_remains_for_the_head(self) -> None:
        """A non-head request admits when the room it leaves still covers the head's demand."""
        arbiter = VramArbiter()
        # available = 20000 - 512 = 19488; the non-head's 5000 leaves 14488, above the head's 5000 demand.
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=20000.0)))
        verdict = arbiter.evaluate(
            _preload(candidate_delta_mb=5000.0, is_head_of_queue=False, head_outstanding_mb=5000.0),
        )
        assert verdict.disposition == VramDisposition.FITS
        assert arbiter.admission_foreign_pressure_defers == 0

    def test_non_head_without_a_known_head_demand_admits(self) -> None:
        """With the head's demand unknown at this seam, head protection is skipped and the non-head admits."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=8000.0)))
        verdict = arbiter.evaluate(
            _preload(candidate_delta_mb=5000.0, is_head_of_queue=False, head_outstanding_mb=None),
        )
        assert verdict.disposition == VramDisposition.FITS


class TestReserveDecoupling:
    """The operator's ``vram_reserve_mb`` never contributes to a load-feasibility denial (flux-wedge guard)."""

    def test_reserve_is_never_a_preload_denial_term(self) -> None:
        """A large operator reserve does not tip an otherwise-fitting preload into a denial."""
        arbiter = VramArbiter()
        # available = 21000 - 512 = 20488; the candidate exactly fits, and the 8192 reserve must not tip it over.
        state = _roomy_state(vram_reserve_mb=8192.0)
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=20488.0, is_head_of_queue=True))
        assert verdict.disposition == VramDisposition.FITS


class TestUnpriceableCandidate:
    """An unpriceable candidate is charged nothing, so it never denies on an unknown cost."""

    def test_unpriceable_candidate_is_charged_nothing(self) -> None:
        """A None candidate delta is charged zero and admits within any non-negative room."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=5000.0)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=None))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured.candidate_outstanding_mb == pytest.approx(0.0)


class TestStarvationDiagnostic:
    """A head deferred past the diagnostic horizon warns and counts, but still defers (never admits)."""

    def _wedged_head(self, starved_seconds: float) -> VramRequest:
        """A head whose candidate misses the device-free room by more than the measured-attempt band.

        The deficit is deliberately far beyond :data:`_MEASURED_ATTEMPT_BAND_MB`, so this is a genuine wedge
        the diagnostic backstop is for, not the small close-but-no shortfall the measured-load escape hatch
        admits: the head stays parked and the diagnostic fires.
        """
        return _preload(candidate_delta_mb=5000.0, is_head_of_queue=True, starved_seconds=starved_seconds)

    def _wedged_state(self) -> DeviceVramState:
        """A card whose device-free room falls thousands of MB short of the candidate net of the noise buffer."""
        return _roomy_state(device_free_mb=400.0)

    def test_diagnostic_emitted_past_the_horizon_without_admitting(self) -> None:
        """Past the horizon, once the head's one measured attempt is spent, it defers and the diagnostic fires.

        The card here is converged-empty, so the head's first ask past the horizon takes its single real load
        (nothing is left to reclaim, so there is nothing for a deferral to wait for). The attempt is one-shot
        per job: from the next ask onward the head takes the deferral this diagnostic backstops.
        """
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._wedged_state()))
        arbiter.evaluate(self._wedged_head(_STARVATION_DIAGNOSTIC_SECONDS + 5.0))
        arbiter.begin_cycle(_snapshot(self._wedged_state()))
        verdict = arbiter.evaluate(self._wedged_head(_STARVATION_DIAGNOSTIC_SECONDS + 5.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert arbiter.starvation_diagnostics == 1

    def test_diagnostic_throttled_to_once_per_cycle_per_device(self) -> None:
        """Two evaluations within one frozen cycle advance the diagnostic counter at most once."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._wedged_state()))
        arbiter.evaluate(self._wedged_head(_STARVATION_DIAGNOSTIC_SECONDS + 5.0))
        arbiter.evaluate(self._wedged_head(_STARVATION_DIAGNOSTIC_SECONDS + 5.0))
        assert arbiter.starvation_diagnostics == 1

    def test_head_below_the_horizon_emits_no_diagnostic(self) -> None:
        """A head deferred below the diagnostic horizon defers silently (no counter movement)."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._wedged_state()))
        verdict = arbiter.evaluate(self._wedged_head(5.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert arbiter.starvation_diagnostics == 0


class TestStarvationContextTeardown:
    """A head starved past the grace whose deficit is held by idle sibling contexts escalates to teardown.

    Idle sibling inference contexts hold a bare CUDA baseline that weight eviction cannot reclaim (a context is
    freed only when its process exits). A ladder with no rung that frees that baseline
    leaves an exclusive head starved indefinitely. Past the grace the arbiter escalates to a
    REDUCE_LIVE_CONTEXTS actuation that tears the idle contexts down, then admits once the room verifies.
    """

    def _starved_head(self, **overrides: object) -> VramRequest:
        """A head whose candidate does not fit, starved past the grace, with idle contexts to tear down."""
        defaults: dict[str, object] = {
            "candidate_delta_mb": 5000.0,
            "is_head_of_queue": True,
            "starved_seconds": _STARVATION_DIAGNOSTIC_SECONDS + 5.0,
            "idle_contexts_teardownable": True,
        }
        defaults.update(overrides)
        return _preload(**defaults)

    def test_starved_head_escalates_to_context_teardown(self) -> None:
        """The escalation defers with a single REDUCE_LIVE_CONTEXTS command and advances the teardown counter."""
        arbiter = VramArbiter()
        # available = 4000 - 512 = 3488; the 5000 candidate does not fit and the deficit is the idle contexts.
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        verdict = arbiter.evaluate(self._starved_head())
        assert verdict.disposition == VramDisposition.DEFER
        assert [c.kind for c in verdict.required_actuations] == [ActuatorCommandKind.REDUCE_LIVE_CONTEXTS]
        assert arbiter.starvation_context_teardowns == 1

    def test_teardown_then_admits_after_the_contexts_are_reduced(self) -> None:
        """Once the torn-down contexts free device room, the head's re-ask admits (never force-admitted)."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        assert arbiter.evaluate(self._starved_head()).disposition == VramDisposition.DEFER
        # The idle contexts exited, so the device-free reading recovered: the re-ask fits.
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=10000.0)))
        readmitted = arbiter.evaluate(self._starved_head())
        assert readmitted.disposition == VramDisposition.FITS

    def test_below_grace_defers_without_teardown(self) -> None:
        """A head starved below the escalation grace defers without a teardown command."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        verdict = arbiter.evaluate(self._starved_head(starved_seconds=5.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert ActuatorCommandKind.REDUCE_LIVE_CONTEXTS not in [c.kind for c in verdict.required_actuations]
        assert arbiter.starvation_context_teardowns == 0

    def test_no_teardownable_contexts_no_escalation(self) -> None:
        """Without idle contexts to reclaim, a starved head defers with an empty ladder and no teardown.

        Such a head sits on a converged-empty card, so its first ask spends its one measured load; the
        escalation this covers is what happens from the next ask on, when nothing is left to describe.
        """
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        arbiter.evaluate(self._starved_head(idle_contexts_teardownable=False))
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        verdict = arbiter.evaluate(self._starved_head(idle_contexts_teardownable=False))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.required_actuations == ()
        assert arbiter.starvation_context_teardowns == 0

    def test_unstarved_dispatch_never_tears_a_context_down(self) -> None:
        """An ordinary (un-starved) MONOLITHIC_DISPATCH request never escalates to context teardown."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        dispatch = VramRequest(
            kind=VramRequestKind.MONOLITHIC_DISPATCH,
            job_label="model_a",
            baseline="stable_diffusion_xl",
            device_index=0,
            candidate_delta_mb=5000.0,
            is_head_of_queue=True,
            starved_seconds=1.0,
            idle_contexts_teardownable=True,
        )
        verdict = arbiter.evaluate(dispatch)
        assert verdict.disposition == VramDisposition.DEFER
        assert ActuatorCommandKind.REDUCE_LIVE_CONTEXTS not in [c.kind for c in verdict.required_actuations]
        assert arbiter.starvation_context_teardowns == 0

    def test_starved_dispatch_head_escalates_to_context_teardown(self) -> None:
        """A starved MONOLITHIC_DISPATCH head with no device-free room tears its own idle contexts down.

        Parity with the preload seam: once the candidate does not fit the device-free reading and the deficit is
        held by the head's own idle sibling contexts, the dispatch head escalates to the same teardown past the
        grace.
        """
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        dispatch = VramRequest(
            kind=VramRequestKind.MONOLITHIC_DISPATCH,
            job_label="model_a",
            baseline="stable_diffusion_xl",
            device_index=0,
            candidate_delta_mb=5000.0,
            is_head_of_queue=True,
            starved_seconds=_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 5.0,
            idle_contexts_teardownable=True,
        )
        verdict = arbiter.evaluate(dispatch)
        assert verdict.disposition == VramDisposition.DEFER
        assert [c.kind for c in verdict.required_actuations] == [ActuatorCommandKind.REDUCE_LIVE_CONTEXTS]
        assert arbiter.starvation_context_teardowns == 1


class TestFirstPartyContextDefer:
    """A starved head's own idle sibling contexts are a reclaimable first-party deficit awaiting the grace.

    Before the teardown grace elapses, a head whose only unreclaimed deficit is its own teardownable idle
    contexts defers as a first-party reclaim (counted distinctly), not blamed on head-protection or diagnosed as
    a foreign wedge. Past the grace it escalates to the teardown.
    """

    def _first_party_head(self, **overrides: object) -> VramRequest:
        """A head whose only unreclaimed deficit is its own teardownable idle sibling contexts."""
        defaults: dict[str, object] = {
            "candidate_delta_mb": 5000.0,
            "is_head_of_queue": True,
            "idle_contexts_teardownable": True,
            "has_reclaimable_idle_model": False,
            "can_reduce_live_contexts": False,
        }
        defaults.update(overrides)
        return _preload(**defaults)

    def test_below_grace_defers_as_first_party(self) -> None:
        """Before the teardown grace the head defers on its own contexts, counted as a first-party defer."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        verdict = arbiter.evaluate(self._first_party_head(starved_seconds=5.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.required_actuations == ()
        assert arbiter.first_party_context_defers == 1
        assert arbiter.admission_foreign_pressure_defers == 0
        assert arbiter.starvation_context_teardowns == 0

    def test_head_with_no_teardownable_contexts_is_not_a_first_party_defer(self) -> None:
        """A starved head with no teardownable contexts defers via the ordinary path, not as first-party.

        With no reclaimable model and no teardownable context the card is converged-empty, so the head's
        first ask spends its one measured load and the deferral being classified here is the next one.
        """
        arbiter = VramArbiter()
        head = self._first_party_head(
            idle_contexts_teardownable=False,
            starved_seconds=_STARVATION_DIAGNOSTIC_SECONDS + 5.0,
        )
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        arbiter.evaluate(head)
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
        verdict = arbiter.evaluate(head)
        assert verdict.disposition == VramDisposition.DEFER
        assert arbiter.first_party_context_defers == 0
        assert arbiter.starvation_diagnostics == 1


class TestFirstPartyTeardownGraceTiming:
    """The first-party context teardown fires after a short grace, distinct from the 60s diagnostic threshold.

    In the first-party geometry no alternative remedy can arrive (weight eviction cannot free a bare context; a
    busy sibling finishing does not surrender its context), so the escalation is evidence-based and quick: it
    waits only a short grace to ride out state churn, not the 60s diagnostic clock the genuinely-foreign
    starvation path keeps.
    """

    def _state(self) -> DeviceVramState:
        """A card whose device-free room cannot hold the candidate: the deficit is the idle contexts."""
        return _roomy_state(device_free_mb=4000.0)

    def _first_party_head(self, starved_seconds: float) -> VramRequest:
        """A head whose deficit is its own teardownable idle contexts, starved for the given duration."""
        return _preload(
            candidate_delta_mb=5000.0,
            is_head_of_queue=True,
            starved_seconds=starved_seconds,
            idle_contexts_teardownable=True,
        )

    def test_just_below_the_grace_defers_without_teardown(self) -> None:
        """A head starved just under the grace defers as first-party without a teardown actuation."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state()))
        verdict = arbiter.evaluate(self._first_party_head(_FIRST_PARTY_TEARDOWN_GRACE_SECONDS - 1.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert ActuatorCommandKind.REDUCE_LIVE_CONTEXTS not in [c.kind for c in verdict.required_actuations]
        assert arbiter.starvation_context_teardowns == 0
        assert arbiter.first_party_context_defers == 1

    def test_just_past_the_grace_escalates_to_teardown(self) -> None:
        """A head starved just past the grace escalates to a REDUCE_LIVE_CONTEXTS teardown."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state()))
        verdict = arbiter.evaluate(self._first_party_head(_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 1.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert [c.kind for c in verdict.required_actuations] == [ActuatorCommandKind.REDUCE_LIVE_CONTEXTS]
        assert arbiter.starvation_context_teardowns == 1

    def test_teardown_fires_well_before_the_diagnostic_threshold(self) -> None:
        """Between the grace and the 60s diagnostic threshold the head tears down, not waits out the clock."""
        assert _FIRST_PARTY_TEARDOWN_GRACE_SECONDS < _STARVATION_DIAGNOSTIC_SECONDS
        midpoint = (_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + _STARVATION_DIAGNOSTIC_SECONDS) / 2.0
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state()))
        verdict = arbiter.evaluate(self._first_party_head(midpoint))
        assert [c.kind for c in verdict.required_actuations] == [ActuatorCommandKind.REDUCE_LIVE_CONTEXTS]
        assert arbiter.starvation_context_teardowns == 1
        assert arbiter.starvation_diagnostics == 0

    def test_foreign_geometry_keeps_the_60s_diagnostic_timing(self) -> None:
        """A starved head with no first-party contexts still warns at 60s, not the short grace."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state()))
        past_grace = _preload(
            candidate_delta_mb=5000.0,
            is_head_of_queue=True,
            starved_seconds=_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 1.0,
            idle_contexts_teardownable=False,
        )
        arbiter.evaluate(past_grace)
        assert arbiter.starvation_diagnostics == 0

        past_diagnostic = _preload(
            candidate_delta_mb=5000.0,
            is_head_of_queue=True,
            starved_seconds=_STARVATION_DIAGNOSTIC_SECONDS + 1.0,
            idle_contexts_teardownable=False,
        )
        # This card has nothing left to reclaim, and the shortfall is well past the measured-attempt band, so
        # the short probe delay does not apply: the head's first ask past the horizon spends its one measured
        # load. The diagnostic is what backstops every ask after that.
        arbiter.begin_cycle(_snapshot(self._state()))
        arbiter.evaluate(past_diagnostic)
        arbiter.begin_cycle(_snapshot(self._state()))
        arbiter.evaluate(past_diagnostic)
        assert arbiter.starvation_diagnostics == 1


class TestFlagIndependentStarvationLivenessRegression:
    """The 4090 flag-off wedge: a weight-dominant head starved behind its own idle sibling contexts.

    A 24GB card with ``whole_card_exclusive_residency`` off held two idle sibling inference contexts (5036 MB,
    the worker's own) when a Flux fp8 head (16097 MB) reached the queue. The head fit the card once those
    contexts were torn down, but the deferral was misattributed and rerouted to the structural-wedge recovery
    supervisor, which destroyed the pool. The arbiter now escalates to a verified context teardown regardless of
    the config flag (the scheduler feeds ``idle_contexts_teardownable`` true on the emergency-liveness seam even
    with the flag off), and the head admits once the contexts exit.
    """

    _TOTAL_MB = 24074.0
    _BASELINE_MB = 3972.0
    _NOISE_MB = 1204.0
    _CANDIDATE_MB = 16097.0

    def _state(self, *, committed_mb: float) -> DeviceVramState:
        """The card with ``committed_mb`` of the worker's own load and a truthful free reading net of it."""
        return DeviceVramState(
            total_vram_mb=self._TOTAL_MB,
            baseline_mb=self._BASELINE_MB,
            committed_vram_mb=committed_mb,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            noise_buffer_mb=self._NOISE_MB,
            device_free_mb=max(0.0, self._TOTAL_MB - self._BASELINE_MB - committed_mb),
        )

    def _head(self) -> VramRequest:
        """The Flux head re-asking its preload, starved past the threshold, its own idle contexts torn-down-able."""
        return _preload(
            job_label="Flux.1-Schnell",
            baseline="flux_1",
            candidate_delta_mb=self._CANDIDATE_MB,
            is_head_of_queue=True,
            starved_seconds=_STARVATION_DIAGNOSTIC_SECONDS + 51.0,
            idle_contexts_teardownable=True,
            has_reclaimable_idle_model=False,
            can_reduce_live_contexts=False,
        )

    def test_escalates_to_teardown_instead_of_rerouting_to_the_supervisor(self) -> None:
        """The head tears its own idle contexts down rather than being deferred and rerouted."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(committed_mb=5036.0)))
        verdict = arbiter.evaluate(self._head())
        assert verdict.disposition == VramDisposition.DEFER
        assert [c.kind for c in verdict.required_actuations] == [ActuatorCommandKind.REDUCE_LIVE_CONTEXTS]
        assert arbiter.starvation_context_teardowns == 1
        # The teardown fires before the starvation diagnostic path is reached.
        assert arbiter.admission_foreign_pressure_defers == 0
        assert arbiter.starvation_diagnostics == 0

    def test_reask_admits_once_the_idle_contexts_exit(self) -> None:
        """After the torn-down contexts free device room, the head's re-ask fits the card."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(committed_mb=5036.0)))
        assert arbiter.evaluate(self._head()).disposition == VramDisposition.DEFER
        # Both idle sibling contexts exited: the device-free reading recovered to a single retained context.
        arbiter.begin_cycle(_snapshot(self._state(committed_mb=2518.0)))
        assert arbiter.evaluate(self._head()).disposition == VramDisposition.FITS

    def test_reroute_remains_reachable_when_the_candidate_can_never_fit(self) -> None:
        """A candidate larger than an emptied card with no teardown target still DENIES: legitimate non-progress."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(committed_mb=5036.0)))
        oversized = _preload(
            candidate_delta_mb=self._TOTAL_MB,  # cannot fit even a fully cleared card
            is_head_of_queue=True,
            starved_seconds=_STARVATION_DIAGNOSTIC_SECONDS + 51.0,
            idle_contexts_teardownable=False,
        )
        assert arbiter.evaluate(oversized).disposition == VramDisposition.DENY


class TestDisaggSampling:
    """The concurrent-sampling arithmetic, pinned with the honest measured co-residency figures."""

    _TOTAL_MB = 16375.0
    _SAMPLER_ONLY_MB = 6158.0
    _DECODE_SPIKE_MB = 2500.0
    _FULL_LANE_QUOTA_MB = 8192.0
    _OVERHEAD_MB = 1288.0
    _MARGINAL_MB = 300.0

    def _state(self, *, vae_lane_decode_spike_mb: float) -> DeviceVramState:
        """A 16375MB card with one sampler already in flight and the lane's decode spike charged."""
        return DeviceVramState(
            total_vram_mb=self._TOTAL_MB,
            baseline_mb=0.0,
            committed_vram_mb=0.0,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            num_loaded_inference_processes=1,
            per_process_overhead_mb=self._OVERHEAD_MB,
            marginal_mb=self._MARGINAL_MB,
            vram_reserve_mb=0.0,
            vae_lane_decode_spike_mb=vae_lane_decode_spike_mb,
            active_sampling_peaks_total_mb=self._SAMPLER_ONLY_MB,
        )

    def _second_sample_request(self) -> VramRequest:
        """A second concurrent sampling of a same-size sampler (ledger already non-empty)."""
        return VramRequest(
            kind=VramRequestKind.DISAGG_SAMPLE,
            job_label="disagg_sample",
            baseline=None,
            device_index=0,
            sampling_peak_mb=self._SAMPLER_ONLY_MB,
            first_of_kind=False,
        )

    def test_first_of_kind_always_admits(self) -> None:
        """The first concurrent sampling admits on an empty ledger regardless of headroom."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(vae_lane_decode_spike_mb=self._FULL_LANE_QUOTA_MB)))
        request = self._second_sample_request()
        first = VramRequest(**{**request.__dict__, "first_of_kind": True})
        verdict = arbiter.evaluate(first)
        assert verdict.disposition == VramDisposition.FITS

    def test_two_samplers_plus_bounded_decode_spike_admit(self) -> None:
        """Two 6158MB samplers plus the bounded 2500MB decode spike fit the 16375MB card."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(vae_lane_decode_spike_mb=self._DECODE_SPIKE_MB)))
        verdict = arbiter.evaluate(self._second_sample_request())
        # headroom = 16375 - 1288 - 0 - 0 - 2500 = 12587; demand = 6158 + 6158 = 12316 <= 12587.
        assert verdict.disposition == VramDisposition.FITS

    def test_full_lane_quota_charge_denies_the_second_sampler(self) -> None:
        """Charging the full 8192MB lane quota instead denies the second sampler (the collapse tripwire)."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(vae_lane_decode_spike_mb=self._FULL_LANE_QUOTA_MB)))
        verdict = arbiter.evaluate(self._second_sample_request())
        # headroom = 16375 - 1288 - 8192 = 6895; demand 12316 does not fit.
        assert verdict.disposition == VramDisposition.DEFER

    def test_missing_peak_admits(self) -> None:
        """An unsizable sampling peak admits rather than wedging on missing telemetry."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(vae_lane_decode_spike_mb=self._FULL_LANE_QUOTA_MB)))
        request = VramRequest(**{**self._second_sample_request().__dict__, "sampling_peak_mb": None})
        verdict = arbiter.evaluate(request)
        assert verdict.disposition == VramDisposition.FITS


class TestStageDispatchNeverWithheld:
    """Encode and decode stage dispatches always proceed: the sampling gate is the pipeline's admission point.

    Gating the stages adds no admission control (an encode only leads to sampling if the concurrent-sampling
    gate admits the job) and every gating variant serialised the stage overlap the pipeline exists for.
    Decode in particular drains the pipeline: completing it releases the job's sampler hold, latents, and
    submit path, which is how memory pressure ends.
    """

    _TOTAL_MB = 16375.0
    _DECODE_SPIKE_MB = 2500.0

    def _state(self, *, device_free_mb: float | None) -> DeviceVramState:
        """A card whose device-free reading is tight enough that the admission identity would itself withhold."""
        return DeviceVramState(
            total_vram_mb=self._TOTAL_MB,
            baseline_mb=0.0,
            committed_vram_mb=0.0,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            noise_buffer_mb=admission_noise_buffer_mb(self._TOTAL_MB),
            device_free_mb=device_free_mb,
        )

    def _stage_request(self, kind: VramRequestKind, *, candidate_delta_mb: float | None) -> VramRequest:
        """An encode or decode stage dispatch onto an already-resident process."""
        return VramRequest(
            kind=kind,
            job_label="disagg_stage",
            baseline=None,
            device_index=0,
            candidate_delta_mb=candidate_delta_mb,
        )

    def test_encode_fits_though_the_identity_would_withhold(self) -> None:
        """A tight device-free reading would deny under the identity, yet the encode stage still proceeds."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(device_free_mb=100.0)))
        verdict = arbiter.evaluate(self._stage_request(VramRequestKind.DISAGG_ENCODE, candidate_delta_mb=None))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.admits is True
        # The admission identity is attached for observability and would itself have withheld here.
        assert verdict.measured.fits is False

    def test_decode_fits_even_with_no_device_free_room(self) -> None:
        """A decode proceeds even when the device-free reading has no room: draining ends the pressure."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(device_free_mb=1.0)))
        verdict = arbiter.evaluate(
            self._stage_request(VramRequestKind.DISAGG_DECODE, candidate_delta_mb=self._DECODE_SPIKE_MB),
        )
        assert verdict.disposition == VramDisposition.FITS

    def test_unknown_reading_fits(self) -> None:
        """A card with no device-free reading admits the stage rather than wedging the pipeline."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(device_free_mb=None)))
        verdict = arbiter.evaluate(self._stage_request(VramRequestKind.DISAGG_DECODE, candidate_delta_mb=99999.0))
        assert verdict.disposition == VramDisposition.FITS


class TestReclaimTripwire:
    """A preload over the device-free room defers with a reclaim command, then admits once the room frees.

    16375 MB card, 1878 baseline. With the first 6158 sampler resident and the lane holding its 2500 MB decode
    cache, the device-free reading is 5839 MB: a second 6158 sampler does not fit and must defer with a reclaim
    command, not perpetually defer while reclaimable memory exists. Once the lane releases its cache the
    reading recovers and the re-ask admits.
    """

    _TOTAL_MB = 16375.0
    _BASELINE_MB = 1878.0
    _SAMPLER_MB = 6158.0
    _LANE_CACHE_MB = 2500.0
    _LANE_PID = 9

    def _second_sampler_preload(self) -> VramRequest:
        return VramRequest(
            kind=VramRequestKind.PRELOAD,
            job_label="sampler_2",
            baseline="stable_diffusion_xl",
            device_index=0,
            target_process_id=1,
            candidate_delta_mb=self._SAMPLER_MB,
            is_head_of_queue=True,
            has_reclaimable_idle_model=True,
        )

    def _state(self, *, committed_mb: float, idle_process_ids: frozenset[int]) -> DeviceVramState:
        """A card whose device-free reading is the total net of baseline and the committed decomposition."""
        return DeviceVramState(
            total_vram_mb=self._TOTAL_MB,
            baseline_mb=self._BASELINE_MB,
            committed_vram_mb=committed_mb,
            planned_unmaterialized_mb=0.0,
            committed_is_stale=False,
            idle_process_ids=idle_process_ids,
            device_free_mb=max(0.0, self._TOTAL_MB - self._BASELINE_MB - committed_mb),
        )

    def test_second_sampler_defers_with_reclaim_then_admits_after_release(self) -> None:
        """The over-budget preload defers with a RELEASE_CACHE/EVICT command; releasing the cache admits the re-ask."""
        arbiter = VramArbiter()
        # First cycle: the first sampler is resident and the lane holds its decode cache (committed 8658).
        arbiter.begin_cycle(
            _snapshot(
                self._state(
                    committed_mb=self._SAMPLER_MB + self._LANE_CACHE_MB,
                    idle_process_ids=frozenset({self._LANE_PID}),
                ),
            ),
        )
        deferred = arbiter.evaluate(self._second_sampler_preload())
        assert deferred.disposition == VramDisposition.DEFER
        command_kinds = {command.kind for command in deferred.required_actuations}
        assert (
            ActuatorCommandKind.RELEASE_CACHE in command_kinds or ActuatorCommandKind.EVICT_IDLE_MODEL in command_kinds
        )
        assert any(
            command.kind == ActuatorCommandKind.RELEASE_CACHE and command.target_process_id == self._LANE_PID
            for command in deferred.required_actuations
        )

        # Next cycle: the lane released its 2500 MB cache, so the device-free reading recovered.
        arbiter.begin_cycle(_snapshot(self._state(committed_mb=self._SAMPLER_MB, idle_process_ids=frozenset())))
        readmitted = arbiter.evaluate(self._second_sampler_preload())
        assert readmitted.disposition == VramDisposition.FITS


def test_every_verdict_carries_a_populated_measured_verdict() -> None:
    """Every disposition attaches the measured admission identity the verdict was reasoned from."""
    arbiter = VramArbiter()
    arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=8000.0)))
    fits = arbiter.evaluate(_preload(candidate_delta_mb=1000.0))
    arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=4000.0)))
    deferred = arbiter.evaluate(_preload(candidate_delta_mb=5000.0, is_head_of_queue=True))
    denied = arbiter.evaluate(_preload(candidate_delta_mb=30000.0))
    assert fits.disposition == VramDisposition.FITS
    assert deferred.disposition == VramDisposition.DEFER
    assert denied.disposition == VramDisposition.DENY
    for verdict in (fits, deferred, denied):
        assert verdict.measured is not None
        assert verdict.measured.available_known is True


def test_stated_verdict_renders_the_measured_arithmetic() -> None:
    """A verdict as a person reads it renders the identity physically: candidate vs (free - reservations - noise)."""
    arbiter = VramArbiter()
    arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=8000.0, planned_unmaterialized_mb=1000.0)))
    verdict = arbiter.evaluate(_preload(candidate_delta_mb=1000.0))
    assert "device-free" in verdict.stated
    assert "reservations" in verdict.stated
    assert "noise" in verdict.stated
    assert "device-free" not in verdict.reason, "the compared half carries the block, never the measurements"


class TestTheComparedReasonSurvivesDriftingReadings:
    """A stored verdict reason must change when the block changes and only then.

    The reason is compared across cycles by the defer line's coalescing and across a settling window by the
    recovery coordinator's remedy-relevance judgement. Measured megabytes move every cycle as foreign VRAM
    breathes and reservations decay, so a reason carrying them would report a new block every cycle: the line
    would repeat forever and every remedy would look like it moved something.
    """

    @staticmethod
    def _defer_reason(*, device_free_mb: float, planned_unmaterialized_mb: float) -> str:
        """Return the stored reason for one non-fitting evaluation at the given readings."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(
            _snapshot(
                _roomy_state(
                    device_free_mb=device_free_mb,
                    planned_unmaterialized_mb=planned_unmaterialized_mb,
                ),
            ),
        )
        return arbiter.evaluate(_preload(candidate_delta_mb=9000.0)).reason

    def test_the_same_block_under_drifting_readings_reads_as_one_block(self) -> None:
        """The candidate misses by a different margin each cycle; it is still the one refusal."""
        reasons = {
            self._defer_reason(device_free_mb=free, planned_unmaterialized_mb=reservations)
            for free, reservations in ((6000.0, 0.0), (6431.0, 250.0), (5872.0, 811.0))
        }
        assert len(reasons) == 1, f"drifting readings produced {len(reasons)} distinct stored reasons: {reasons}"

    def test_a_different_block_reads_as_a_different_block(self) -> None:
        """A card that cannot be priced at all is not the same objection as a candidate that does not fit."""
        does_not_fit = self._defer_reason(device_free_mb=6000.0, planned_unmaterialized_mb=0.0)

        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state(device_free_mb=None)))
        unreadable = arbiter.evaluate(_preload(candidate_delta_mb=9000.0))
        assert unreadable.disposition == VramDisposition.DEFER
        assert unreadable.reason != does_not_fit

        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(_roomy_state()))
        fits = arbiter.evaluate(_preload(candidate_delta_mb=6000.0))
        assert fits.disposition == VramDisposition.FITS
        assert fits.reason != does_not_fit


class TestForeignAwareImpossibility:
    """The achievable ceiling nets the sustained foreign floor out of an emptied card's room.

    Anchored to the reproduced incident: a 16375 MB card whose desktop/other processes sustain ~1912 MB, so a
    ~14573 MB candidate cannot fit even after every worker resident is evicted, yet sits under the old
    ``total - noise`` boundary and would otherwise defer forever.
    """

    _TOTAL_MB = 16375.0
    _FOREIGN_MB = 1912.0
    _CANDIDATE_MB = 14573.0

    def _state(self, *, foreign_floor_mb: float | None) -> DeviceVramState:
        """An emptied card (ample device-free) carrying the derived noise buffer and the given foreign floor."""
        return _roomy_state(
            total_vram_mb=self._TOTAL_MB,
            device_free_mb=self._TOTAL_MB - self._FOREIGN_MB,
            noise_buffer_mb=admission_noise_buffer_mb(self._TOTAL_MB),
            foreign_floor_mb=foreign_floor_mb,
        )

    def test_unknown_floor_preserves_the_old_boundary(self) -> None:
        """With no foreign floor the impossibility boundary is exactly the pre-foreign ``total - noise``."""
        arbiter = VramArbiter()
        # total - noise = 16375 - 818.75 = 15556.25: a candidate just under it defers, just over it denies.
        arbiter.begin_cycle(_snapshot(self._state(foreign_floor_mb=None)))
        assert arbiter.evaluate(_preload(candidate_delta_mb=15556.0)).disposition == VramDisposition.DEFER
        arbiter.begin_cycle(_snapshot(self._state(foreign_floor_mb=None)))
        assert arbiter.evaluate(_preload(candidate_delta_mb=15557.0)).disposition == VramDisposition.DENY

    def test_foreign_floor_denies_a_candidate_the_old_boundary_would_defer(self) -> None:
        """The measured foreign floor flips the incident candidate from a forever-defer into a DENY."""
        # Without the floor: 14573 < 15556.25 -> DEFER (the wedge). With it: ceiling 13644.25 -> DENY.
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(foreign_floor_mb=None)))
        assert arbiter.evaluate(_preload(candidate_delta_mb=self._CANDIDATE_MB)).disposition == VramDisposition.DEFER
        arbiter.begin_cycle(_snapshot(self._state(foreign_floor_mb=self._FOREIGN_MB)))
        assert arbiter.evaluate(_preload(candidate_delta_mb=self._CANDIDATE_MB)).disposition == VramDisposition.DENY

    def test_candidate_below_ceiling_still_defers_with_a_floor(self) -> None:
        """A candidate under the foreign-aware ceiling is not impossible: it defers and reclaims, never denies."""
        arbiter = VramArbiter()
        # ceiling = 16375 - 818.75 - 1912 = 13644.25; a 13000 MB candidate is under it (not impossible), but
        # residents physically hold the card (a tight device-free reading), so it does not fit now and defers.
        tight = _roomy_state(
            total_vram_mb=self._TOTAL_MB,
            device_free_mb=5000.0,
            noise_buffer_mb=admission_noise_buffer_mb(self._TOTAL_MB),
            foreign_floor_mb=self._FOREIGN_MB,
        )
        arbiter.begin_cycle(_snapshot(tight))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=13000.0, is_head_of_queue=True))
        assert verdict.disposition == VramDisposition.DEFER

    def test_deny_reason_names_the_ceiling_arithmetic(self) -> None:
        """The impossibility DENY spells out candidate, achievable ceiling, total, noise, and foreign floor."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(foreign_floor_mb=self._FOREIGN_MB)))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=self._CANDIDATE_MB))
        assert verdict.disposition == VramDisposition.DENY
        stated = verdict.stated
        assert "14573" in stated
        assert "13644" in stated  # achievable ceiling
        assert "1912" in stated  # foreign floor
        assert "16375" in stated  # total
        assert "achievable ceiling" in verdict.reason, "the compared half still names which wall was hit"

    def test_any_other_device_can_seat_finds_a_roomy_sibling_card(self) -> None:
        """A multi-card cycle where one sibling could seat the candidate reports a reroute target exists."""
        arbiter = VramArbiter()
        impossible = self._state(foreign_floor_mb=self._FOREIGN_MB)
        roomy = _roomy_state(total_vram_mb=48000.0, device_free_mb=40000.0)
        arbiter.begin_cycle(MeasuredVramSnapshot(devices={0: impossible, 1: roomy}))
        request = _preload(candidate_delta_mb=self._CANDIDATE_MB, device_index=0)
        assert arbiter.any_other_device_can_seat(request, exclude_device_index=0) is True

    def test_any_other_device_can_seat_false_when_every_other_card_impossible(self) -> None:
        """When the only other card is equally impossible, no reroute target exists."""
        arbiter = VramArbiter()
        impossible = self._state(foreign_floor_mb=self._FOREIGN_MB)
        arbiter.begin_cycle(MeasuredVramSnapshot(devices={0: impossible, 1: impossible}))
        request = _preload(candidate_delta_mb=self._CANDIDATE_MB, device_index=0)
        assert arbiter.any_other_device_can_seat(request, exclude_device_index=0) is False

    @pytest.mark.parametrize("candidate_mb", [13000.0, 13644.0, 13645.0, 14573.0])
    def test_the_seat_predicate_agrees_with_the_ceiling_deny(self, candidate_mb: float) -> None:
        """A card can seat a request exactly when the arbiter does not deny it for the ceiling on that card."""
        state = self._state(foreign_floor_mb=self._FOREIGN_MB)
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(_preload(candidate_delta_mb=candidate_mb))
        denied_for_ceiling = verdict.disposition == VramDisposition.DENY and "achievable ceiling" in verdict.reason
        assert card_can_seat(_preload(candidate_delta_mb=candidate_mb), state) is not denied_for_ceiling

    def test_the_seat_predicate_counts_what_the_job_already_holds(self) -> None:
        """The whole need is the outstanding charge plus the job's holdings, as the ceiling DENY reads it."""
        state = self._state(foreign_floor_mb=self._FOREIGN_MB)
        assert card_can_seat(_preload(candidate_delta_mb=12000.0), state) is True
        assert card_can_seat(_preload(candidate_delta_mb=12000.0, candidate_held_mb=2000.0), state) is False

    def test_a_card_with_an_unknown_total_can_seat(self) -> None:
        """An unknown total cannot prove the card too small, so the predicate does not refuse it."""
        assert card_can_seat(_preload(candidate_delta_mb=99000.0), _roomy_state(total_vram_mb=None)) is True

    def test_single_device_has_no_reroute_target(self) -> None:
        """A single-driving-device cycle can never report another card that could seat the candidate."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._state(foreign_floor_mb=self._FOREIGN_MB)))
        request = _preload(candidate_delta_mb=self._CANDIDATE_MB, device_index=0)
        assert arbiter.any_other_device_can_seat(request, exclude_device_index=0) is False


class TestPartialSeatUnderTheCeiling:
    """A seat-carrying dispatch whose full charge is under the ceiling but over the reading takes its seat.

    With nothing left to reclaim, the room the full charge waits for only arrives if some other tenant happens to
    free it, while ComfyUI serves the job by loading a share of its weights either way.
    """

    _TOTAL_MB = 16375.0
    _FULL_MB = 12558.0
    _SEAT_MB = 9000.0

    def _card(self, **overrides: object) -> DeviceVramState:
        """A 16 GB card whose reading is short of the full charge and well above the seat."""
        defaults: dict[str, object] = {"total_vram_mb": self._TOTAL_MB, "device_free_mb": 12800.0}
        defaults.update(overrides)
        return _roomy_state(**defaults)

    def _dispatch(self, **overrides: object) -> VramRequest:
        """A fresh head-of-queue extra-large dispatch carrying a partial-load seat."""
        defaults: dict[str, object] = {
            "kind": VramRequestKind.MONOLITHIC_DISPATCH,
            "candidate_delta_mb": self._FULL_MB,
            "partial_seat_mb": self._SEAT_MB,
            "is_head_of_queue": True,
            "head_job_id": "job-1",
        }
        defaults.update(overrides)
        return _preload(**defaults)

    def test_a_converged_card_admits_at_the_seat(self) -> None:
        """The full charge misses the reading, the card has nothing to reclaim, and the seat fits: FITS at the seat."""
        arbiter = VramArbiter()
        state = self._card()
        arbiter.begin_cycle(_snapshot(state))
        ceiling_mb = state.achievable_ceiling_mb()
        assert ceiling_mb is not None and ceiling_mb > self._FULL_MB

        verdict = arbiter.evaluate(self._dispatch())

        assert verdict.disposition == VramDisposition.FITS
        assert verdict.partial_seat is True
        assert verdict.measured_attempt is False

    def test_a_card_with_reclaim_left_keeps_the_full_charge(self) -> None:
        """While an idle resident could still be evicted, the request defers so the ladder frees room first."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))

        verdict = arbiter.evaluate(self._dispatch(has_reclaimable_idle_model=True))

        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.partial_seat is False

    def test_a_seat_that_misses_the_reading_does_not_admit(self) -> None:
        """A seat above the reading is no admit, so the request defers as before."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card(device_free_mb=8000.0)))

        verdict = arbiter.evaluate(self._dispatch())

        assert verdict.partial_seat is False
        assert verdict.admits is False

    def test_a_full_fit_is_preferred_over_the_seat(self) -> None:
        """When the full charge fits the reading, the job is admitted whole."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card(device_free_mb=15500.0)))

        verdict = arbiter.evaluate(self._dispatch())

        assert verdict.disposition == VramDisposition.FITS
        assert verdict.partial_seat is False

    _RESERVE_MB = 4000.0
    """The non-weight reserve inside the seat: a 5000 MB weight share plus this makes the 9000 MB seat."""
    _HELD_MB = 6000.0
    """What the job already holds, more than the seat's weight share, so the seat fits by netting it."""

    def _held_dispatch(self) -> VramRequest:
        """A seat-carrying dispatch whose holdings exceed its weight share and whose grant includes the reserve."""
        return self._dispatch(
            candidate_held_mb=self._HELD_MB,
            sampling_reserve_mb=self._RESERVE_MB,
        )

    def test_a_seat_fitting_by_its_holdings_waits_for_its_reserve(self) -> None:
        """A seat that fits only by netting what the job holds defers while the card is short of its reserve."""
        arbiter = VramArbiter()
        # available = 3600 - 512 = 3088 holds the 3000 MB seat outstanding; free 3600 is short of the 4000 reserve.
        arbiter.begin_cycle(_snapshot(self._card(device_free_mb=3600.0)))

        verdict = arbiter.evaluate(self._held_dispatch())

        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.partial_seat is False
        assert verdict.reserve_shortfall_mb == pytest.approx(400.0)
        assert "non-weight reserve" in verdict.reason

    def test_a_seat_whose_reserve_fits_is_admitted(self) -> None:
        """With free net of reservations at the reserve, the same seat is admitted as before."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card(device_free_mb=self._RESERVE_MB)))

        verdict = arbiter.evaluate(self._held_dispatch())

        assert verdict.disposition == VramDisposition.FITS
        assert verdict.partial_seat is True
        assert verdict.reserve_shortfall_mb is None


class TestMeasuredAttemptEscapeHatch:
    """The measured-load escape hatch: a starved head at a converged-empty card gets one real load attempt.

    The arithmetic refuses on the frozen reading (candidate > available), but a starved head at a card the
    worker has nothing left to reclaim on, whose demand is under the achievable ceiling and misses available by
    only a within-band shortfall, is admitted for one real load so measured reality decides rather than a
    conservative static prediction. The admit rides the ordinary FITS path (``measured_attempt`` flags it), and
    it fires at most once per head-starvation episode.
    """

    _CANDIDATE_MB = 14573.0
    """Faithful to the reproduced incident: a flux head whose static prediction is above the tight reading."""

    def _empty_card(self, **overrides: object) -> DeviceVramState:
        """A converged-empty card: an ample total, no reservations, a tight-but-close device-free reading.

        The default noise buffer (512 MB) is left in place, so available = device_free - 512. The device-free
        reading is set so a 14573 MB candidate misses available by a small within-band shortfall.
        """
        defaults: dict[str, object] = {"device_free_mb": 14868.0}
        defaults.update(overrides)
        return _roomy_state(**defaults)

    def _starved_head(self, **overrides: object) -> VramRequest:
        """A true head of queue, starved past the diagnostic horizon, with nothing left to reclaim for it."""
        defaults: dict[str, object] = {
            "candidate_delta_mb": self._CANDIDATE_MB,
            "is_head_of_queue": True,
            "head_job_id": "job-1",
            "starved_seconds": _STARVATION_DIAGNOSTIC_SECONDS + 1.0,
        }
        defaults.update(overrides)
        return _preload(**defaults)

    def test_within_band_starved_head_gets_one_measured_attempt(self) -> None:
        """The trigger case: a FITS flagged as a measured attempt, and the attempts counter advances once."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        verdict = arbiter.evaluate(self._starved_head())
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.admits is True
        assert verdict.measured_attempt is True
        # The candidate genuinely did not fit the instantaneous reading; the admit is the escape hatch, not a fit.
        assert verdict.measured.fits is False
        assert arbiter.measured_attempts == 1

    def test_second_evaluation_same_episode_does_not_reattempt(self) -> None:
        """One-shot per episode: a second evaluation of the same head defers rather than re-attempting."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        first = arbiter.evaluate(self._starved_head())
        assert first.measured_attempt is True
        second = arbiter.evaluate(self._starved_head())
        assert second.disposition == VramDisposition.DEFER
        assert second.measured_attempt is False
        assert arbiter.measured_attempts == 1

    def test_in_progress_attempt_is_carried_through_without_a_new_one_shot(self) -> None:
        """A job the scheduler already tagged keeps admitting (preload -> dispatch) without consuming a one-shot."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        verdict = arbiter.evaluate(self._starved_head(measured_attempt_in_progress=True))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True
        # A continuation is not a fresh emission, so the attempts counter does not advance.
        assert arbiter.measured_attempts == 0

    def test_beyond_band_shortfall_on_a_converged_card_still_attempts(self) -> None:
        """On a card with nothing left to reclaim the shortfall's size does not decide: the head attempts.

        A band expresses how far the arithmetic may be wrong before waiting beats trying, and waiting is only
        a bet on a card whose reading can still improve. Here it cannot, so a wider shortfall does not make
        the head wait: it makes it wait forever. The demand is bounded from above by the achievable ceiling
        instead, and a real load that fails arms the ceiling hold on that evidence.
        """
        arbiter = VramArbiter()
        # available = 14356; a candidate 1100 MB over it is beyond the 1024 MB band but under the ceiling.
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        verdict = arbiter.evaluate(self._starved_head(candidate_delta_mb=14356.0 + 1100.0))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True
        assert arbiter.measured_attempts == 1

    def test_a_measured_candidate_beyond_the_band_waits_only_the_probe_delay(self) -> None:
        """A trusted measured peak is the evidence the starvation horizon waits for, so the shorter delay applies.

        Beyond the band an unmeasured candidate waits the diagnostic horizon (an unseen tenant is the likelier
        cause); a candidate the hardware has demonstrated at that peak misses by the room its own staged encoder
        holds, and waits the card's probe delay alone.
        """
        arbiter = VramArbiter()
        early_seconds = _FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 1.0
        assert early_seconds < _STARVATION_DIAGNOSTIC_SECONDS
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        unmeasured = self._starved_head(candidate_delta_mb=14356.0 + 1100.0, starved_seconds=early_seconds)
        assert arbiter.evaluate(unmeasured).measured_attempt is False

        arbiter.begin_cycle(_snapshot(self._empty_card()))
        measured = self._starved_head(
            candidate_delta_mb=14356.0 + 1100.0, starved_seconds=early_seconds, candidate_measured=True
        )
        verdict = arbiter.evaluate(measured)
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True

    def test_beyond_the_ceiling_allowance_still_denies(self) -> None:
        """Past the ceiling by more than prediction error can explain, the candidate DENIES with no attempt.

        A candidate over the achievable ceiling is structurally impossible on this card. It is granted one
        real load only when it clears the ceiling by a small, prediction-error-sized margin (see
        :class:`TestCeilingMeasuredAttempt`); a wider gap keeps the outright DENY.
        """
        arbiter = VramArbiter()
        # ceiling = 16375 - 512 - 1912 = 13951, so the allowance is the 1024 MB cap; 15500 clears both.
        state = self._empty_card(total_vram_mb=16375.0, foreign_floor_mb=1912.0)
        arbiter.begin_cycle(_snapshot(state))
        verdict = arbiter.evaluate(self._starved_head(candidate_delta_mb=15500.0))
        assert verdict.disposition == VramDisposition.DENY
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_reclaimable_card_defers_rather_than_gambling(self) -> None:
        """A card with an idle resident model to evict is not converged-empty: reclaim first, do not attempt."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card(idle_process_ids=frozenset({2}))))
        verdict = arbiter.evaluate(self._starved_head(has_reclaimable_idle_model=True))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_outstanding_reservation_card_is_not_converged_empty(self) -> None:
        """An outstanding worker reservation means make-room has not converged: defer, do not attempt."""
        arbiter = VramArbiter()
        # A 3000 MB reservation the free reading does not yet reflect; not the requester's own, so not netted.
        arbiter.begin_cycle(_snapshot(self._empty_card(planned_unmaterialized_mb=3000.0)))
        verdict = arbiter.evaluate(self._starved_head())
        assert verdict.disposition != VramDisposition.FITS
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_unstarved_head_does_not_attempt(self) -> None:
        """Below the starvation horizon the head defers and reclaims as before; the gamble is starvation-gated."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        verdict = arbiter.evaluate(self._starved_head(starved_seconds=5.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_non_head_does_not_attempt(self) -> None:
        """The escape hatch is a head-of-queue remedy: a line-skipper never triggers it."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        verdict = arbiter.evaluate(self._starved_head(is_head_of_queue=False, starved_seconds=0.0))
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_an_attempt_whose_reserve_exceeds_the_free_waits_without_spending_its_one_shot(self) -> None:
        """Free below the grant's reserve: the child would load nothing and its activation would go over the card.

        The head defers with the reserve named, and the one-shot stays unspent, so the attempt fires once the
        card's free holds the reserve.
        """
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card(device_free_mb=1024.0)))
        held = arbiter.evaluate(self._starved_head(sampling_reserve_mb=1659.0))
        assert held.disposition == VramDisposition.DEFER
        assert held.measured_attempt is False
        assert held.reserve_shortfall_mb == pytest.approx(635.0)
        assert "non-weight reserve" in held.reason
        assert arbiter.measured_attempts == 0

        arbiter.begin_cycle(_snapshot(self._empty_card(device_free_mb=1659.0)))
        granted = arbiter.evaluate(self._starved_head(sampling_reserve_mb=1659.0))
        assert granted.disposition == VramDisposition.FITS
        assert granted.measured_attempt is True
        assert granted.reserve_shortfall_mb is None
        assert arbiter.measured_attempts == 1

    def test_an_attempt_at_or_above_its_reserve_is_granted_as_before(self) -> None:
        """A reserve the measured free holds leaves the attempt exactly as it was without one."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card()))
        verdict = arbiter.evaluate(self._starved_head(sampling_reserve_mb=2000.0))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True
        assert arbiter.measured_attempts == 1

    def test_an_attempt_in_progress_waits_for_its_reserve_too(self) -> None:
        """A tagged attempt re-asked at clearance is held while the free is below its reserve."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._empty_card(device_free_mb=1024.0)))
        verdict = arbiter.evaluate(self._starved_head(measured_attempt_in_progress=True, sampling_reserve_mb=1659.0))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False
        assert verdict.reserve_shortfall_mb == pytest.approx(635.0)


class TestSoleResidencyHolderProbe:
    """The measured-load probe of a staged waiter that alone holds its card under a teardown residency.

    The probe delay lets churn on the card settle. When the card does not have another inference process or
    anything left to reclaim, the reading at the end of the delay is the reading at its start, so the waiter's one
    real load is due at once. Any other request keeps the delay.
    """

    _CARD_FREE_MB = 14868.0
    """The default 512 MB noise buffer leaves 14356 MB available."""
    _CANDIDATE_MB = 14573.0
    """217 MB above the available room, a within-band shortfall."""

    def _card(self, **overrides: object) -> DeviceVramState:
        """A converged-empty card whose reading misses the candidate by a few hundred megabytes."""
        defaults: dict[str, object] = {"device_free_mb": self._CARD_FREE_MB}
        defaults.update(overrides)
        return _roomy_state(**defaults)

    def _holder(self, **overrides: object) -> VramRequest:
        """The sole holder's staged job on its first clearance pass."""
        defaults: dict[str, object] = {
            "kind": VramRequestKind.MONOLITHIC_DISPATCH,
            "target_process_id": 2,
            "candidate_delta_mb": self._CANDIDATE_MB,
            "is_head_of_queue": True,
            "head_job_id": "job-1",
            "starved_seconds": 0.0,
            "lease_wait_seconds": 0.0,
            "attempt_deadline_seconds": 50.0,
            "sole_residency_holder": True,
        }
        defaults.update(overrides)
        return _preload(**defaults)

    @staticmethod
    def _evaluate(state: DeviceVramState, request: VramRequest) -> VramVerdict:
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(state))
        return arbiter.evaluate(request)

    @pytest.mark.parametrize("candidate_mb", [_CANDIDATE_MB, 14356.0 + 1100.0], ids=["within_band", "beyond_band"])
    def test_the_probe_is_due_at_zero_starved_seconds(self, candidate_mb: float) -> None:
        """The first evaluation grants the measured attempt, at any shortfall that permits a staged waiter's probe."""
        verdict = self._evaluate(self._card(), self._holder(candidate_delta_mb=candidate_mb))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True
        assert verdict.measured.fits is False

    def test_any_other_staged_waiter_keeps_the_delay(self) -> None:
        """Without the sole-holder fact the staged waiter defers up to the probe delay and probes after it."""
        waiting = self._evaluate(self._card(), self._holder(sole_residency_holder=False))
        assert waiting.disposition == VramDisposition.DEFER
        assert waiting.measured_attempt is False
        starved = self._holder(sole_residency_holder=False, starved_seconds=_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 1.0)
        assert self._evaluate(self._card(), starved).measured_attempt is True

    def test_an_undispatched_head_keeps_its_delay_and_its_long_horizon(self) -> None:
        """A head without an attempt deadline is not a staged waiter, so the fact does not shorten its wait."""

        def head(**overrides: object) -> VramRequest:
            return self._holder(attempt_deadline_seconds=None, lease_wait_seconds=None, **overrides)

        assert self._evaluate(self._card(), head()).measured_attempt is False
        beyond_band = head(
            candidate_delta_mb=14356.0 + 1100.0, starved_seconds=_FIRST_PARTY_TEARDOWN_GRACE_SECONDS + 1.0
        )
        assert self._evaluate(self._card(), beyond_band).measured_attempt is False

    @pytest.mark.parametrize(
        "reclaimable",
        ["has_reclaimable_idle_model", "has_reclaimable_idle_tenancy", "idle_contexts_teardownable"],
    )
    def test_a_card_with_something_to_reclaim_is_not_probed(self, reclaimable: str) -> None:
        """The reclaim still comes first. A card that is not converged-empty holds the sole holder too."""
        verdict = self._evaluate(self._card(), self._holder(**{reclaimable: True}))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False

    def test_a_lane_rung_that_would_close_the_shortfall_is_not_pre_empted(self) -> None:
        """A pausable post-processing lane whose return covers the shortfall keeps the probe waiting."""
        state = self._card(
            per_process_reserved_mb={1: 808.0, 2: 100.0},
            lane_by_process_id={1: TenantLane.POST_PROCESS, 2: TenantLane.INFERENCE_IDLE},
            marginal_mb=487.0,
            post_process_context_count=1,
            post_process_reclaim_allowed=True,
        )
        verdict = self._evaluate(state, self._holder())
        assert verdict.room is not None and verdict.room.closable
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False

    def test_a_process_still_starting_on_the_card_keeps_the_probe_waiting(self) -> None:
        """A starting process's booked context is an outstanding reservation, so the card has not converged."""
        verdict = self._evaluate(self._card(planned_unmaterialized_mb=487.0), self._holder())
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False

    def test_the_attempt_stays_one_shot(self) -> None:
        """A second evaluation of the same job defers, and so does a job that spent its attempt earlier."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        assert arbiter.evaluate(self._holder()).measured_attempt is True
        assert arbiter.evaluate(self._holder()).measured_attempt is False
        assert arbiter.measured_attempts == 1
        spent = self._evaluate(self._card(), self._holder(measured_attempt_already_spent=True))
        assert spent.disposition == VramDisposition.DEFER

    def test_a_free_reading_below_the_reserve_holds_without_spending_the_attempt(self) -> None:
        """A reading taken while the previous job still holds memory holds the waiter, and the next one grants it."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card(device_free_mb=1024.0)))
        held = arbiter.evaluate(self._holder(sampling_reserve_mb=1659.0))
        assert held.disposition == VramDisposition.DEFER
        assert held.reserve_shortfall_mb == pytest.approx(635.0)
        arbiter.begin_cycle(_snapshot(self._card(device_free_mb=1659.0)))
        assert arbiter.evaluate(self._holder(sampling_reserve_mb=1659.0)).measured_attempt is True

    def test_a_candidate_over_the_ceiling_is_decided_as_before(self) -> None:
        """The fact does not change a ceiling refusal, on a paging card or past the overshoot allowance."""
        ceiling_mb = 16375.0 - 512.0 - 1912.0
        state = self._card(total_vram_mb=16375.0, foreign_floor_mb=1912.0, device_free_mb=13000.0)
        paging = self._evaluate(state, self._holder(candidate_delta_mb=ceiling_mb + 95.0, wddm_paging_active=True))
        assert paging.disposition == VramDisposition.DENY
        assert paging.measured_attempt is False
        beyond = self._evaluate(
            state, self._holder(candidate_delta_mb=ceiling_mb + _CEILING_ATTEMPT_OVERSHOOT_CAP_MB + 100.0)
        )
        assert beyond.disposition == VramDisposition.DENY
        assert beyond.measured_attempt is False


class TestCeilingMeasuredAttempt:
    """A candidate just over the achievable ceiling earns one real load rather than a permanent DENY.

    The ceiling is measured; the candidate is predicted. When a prediction clears a measured ceiling by a
    small margin, believing the prediction costs everything: the DENY is terminal, the ceiling hold it arms
    can only lift on a candidate below the ceiling, and a static prediction never moves, so the card is priced
    out of that model for good. An 8 GB card offering 7680 MB against an SDXL candidate carrying an 8000 MB
    static figure is exactly that case, on a card that provably serves the model. One real load settles it.
    """

    _TOTAL_MB = 8192.0
    _NOISE_MB = 512.0
    _CEILING_MB = 7680.0
    """total - noise - foreign floor: the most this card could ever offer one load."""
    _STATIC_SDXL_MB = 8000.0
    """The unmeasured per-baseline figure that sits 320 MB above the ceiling."""

    def _card(self, **overrides: object) -> DeviceVramState:
        """A converged-empty 8 GB card whose instantaneous reading also refuses the candidate."""
        defaults: dict[str, object] = {
            "total_vram_mb": self._TOTAL_MB,
            "noise_buffer_mb": self._NOISE_MB,
            "foreign_floor_mb": 0.0,
            "device_free_mb": 7000.0,
            "planned_unmaterialized_mb": 0.0,
        }
        defaults.update(overrides)
        return _roomy_state(**defaults)

    def _head(self, **overrides: object) -> VramRequest:
        """The head of queue asking for the over-ceiling candidate, with nothing left to reclaim for it."""
        defaults: dict[str, object] = {
            "candidate_delta_mb": self._STATIC_SDXL_MB,
            "is_head_of_queue": True,
            "head_job_id": "job-1",
        }
        defaults.update(overrides)
        return _preload(**defaults)

    def test_modest_overshoot_reaches_the_measured_attempt(self) -> None:
        """The trigger case, which previously denied outright: a FITS flagged as a measured attempt."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head())
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True
        # The candidate genuinely exceeds both the reading and the ceiling; the admit is the escape hatch.
        assert verdict.measured.fits is False
        assert arbiter.measured_attempts == 1

    def test_a_paging_card_grants_no_attempt(self) -> None:
        """With the driver paging the worker's allocations, the card's reading cannot grade the attempt: DENY."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head(wddm_paging_active=True))
        assert verdict.disposition == VramDisposition.DENY
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_attempt_needs_no_starvation_wait(self) -> None:
        """The ceiling trigger fires immediately: a DENY is terminal, so no starvation can ever accrue."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head(starved_seconds=0.0))
        assert verdict.measured_attempt is True

    def test_absurd_candidate_denies_with_no_attempt(self) -> None:
        """Twice the card is not prediction error: it denies outright rather than banging the card."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head(candidate_delta_mb=self._TOTAL_MB * 2))
        assert verdict.disposition == VramDisposition.DENY
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_overshoot_just_past_the_allowance_denies(self) -> None:
        """The bound is a real edge: 10% of the ceiling admits an attempt, a hair more does not."""
        allowance_mb = min(self._CEILING_MB * _CEILING_ATTEMPT_OVERSHOOT_FRACTION, _CEILING_ATTEMPT_OVERSHOOT_CAP_MB)
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        assert (
            arbiter.evaluate(self._head(candidate_delta_mb=self._CEILING_MB + allowance_mb)).measured_attempt is True
        )

        beyond = VramArbiter()
        beyond.begin_cycle(_snapshot(self._card()))
        verdict = beyond.evaluate(self._head(candidate_delta_mb=self._CEILING_MB + allowance_mb + 1.0))
        assert verdict.disposition == VramDisposition.DENY
        assert beyond.measured_attempts == 0

    def test_large_card_allowance_is_capped(self) -> None:
        """The proportional allowance never opens a multi-GB attempt window on a large card."""
        arbiter = VramArbiter()
        big = self._card(total_vram_mb=48000.0, noise_buffer_mb=1000.0, device_free_mb=40000.0)
        ceiling_mb = 47000.0
        arbiter.begin_cycle(_snapshot(big))
        verdict = arbiter.evaluate(self._head(candidate_delta_mb=ceiling_mb + _CEILING_ATTEMPT_OVERSHOOT_CAP_MB + 1.0))
        assert verdict.disposition == VramDisposition.DENY
        assert arbiter.measured_attempts == 0

    def test_one_shot_then_the_deny_stands(self) -> None:
        """No retry storm: the attempt fires once and the job falls back to the terminal DENY afterwards."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        assert arbiter.evaluate(self._head()).measured_attempt is True
        arbiter.begin_cycle(_snapshot(self._card()))
        second = arbiter.evaluate(self._head())
        assert second.disposition == VramDisposition.DENY
        assert second.measured_attempt is False
        assert arbiter.measured_attempts == 1

    def test_in_progress_attempt_keeps_being_admitted(self) -> None:
        """A tagged job keeps its admit so the preload -> dispatch progression completes on one attempt."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head(measured_attempt_in_progress=True))
        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True
        assert arbiter.measured_attempts == 0

    def test_accepted_ram_staged_job_may_attempt_when_its_weights_fit_the_ceiling(self) -> None:
        """Activation-inclusive prediction cannot permanently refuse accepted work whose checkpoint fits."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))

        verdict = arbiter.evaluate(
            self._head(
                candidate_delta_mb=self._CEILING_MB + _CEILING_ATTEMPT_OVERSHOOT_CAP_MB + 1000.0,
                candidate_weights_mb=self._CEILING_MB - 1000.0,
                accepted_work=True,
            )
        )

        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True

    @pytest.mark.parametrize(
        ("overshoot_mb", "accepted_work", "expected"),
        [
            pytest.param(320.0, False, "by 320 MB, within the 768 MB allowance;", id="allowance"),
            pytest.param(
                1768.0,
                True,
                "by 1768 MB, past the 768 MB allowance, admitted because the job is accepted work whose resident "
                "weights (6680 MB) fit the ceiling;",
                id="accepted_work",
            ),
        ],
    )
    def test_the_attempt_line_names_the_branch_that_admitted_it(
        self,
        overshoot_mb: float,
        accepted_work: bool,
        expected: str,
    ) -> None:
        """An overshoot past the allowance is not described as within it when accepted work's weights admitted it."""
        captured: list[str] = []
        handler_id = logger.add(lambda message: captured.append(message.record["message"]), level="WARNING")
        try:
            arbiter = VramArbiter()
            arbiter.begin_cycle(_snapshot(self._card()))
            verdict = arbiter.evaluate(
                self._head(
                    candidate_delta_mb=self._CEILING_MB + overshoot_mb,
                    candidate_weights_mb=self._CEILING_MB - 1000.0,
                    accepted_work=accepted_work,
                )
            )
        finally:
            logger.remove(handler_id)

        assert verdict.measured_attempt is True
        attempts = [line for line in captured if line.startswith("VRAM: attempting a measured load")]
        assert len(attempts) == 1, captured
        assert expected in attempts[0], attempts[0]

    def test_tracker_owned_spent_receipt_survives_arbiter_replacement(self) -> None:
        """A fresh arbiter still refuses a job/card pair whose tracker receipt says the attempt was spent."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))

        verdict = arbiter.evaluate(self._head(measured_attempt_already_spent=True))

        assert verdict.disposition == VramDisposition.DENY
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0

    def test_active_continuation_precedes_the_spent_receipt(self) -> None:
        """A preload already underway can reach dispatch even though starting it recorded the spent receipt."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))

        verdict = arbiter.evaluate(self._head(measured_attempt_in_progress=True, measured_attempt_already_spent=True))

        assert verdict.disposition == VramDisposition.FITS
        assert verdict.measured_attempt is True

    def test_distinct_cards_each_have_one_attempt(self) -> None:
        """One card's spent attempt does not suppress the same accepted head's opportunity on another card."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(MeasuredVramSnapshot(devices={0: self._card(), 1: self._card()}))
        first = arbiter.evaluate(self._head(device_index=0))
        second = arbiter.evaluate(self._head(device_index=1))

        assert first.measured_attempt is True
        assert second.measured_attempt is True
        assert arbiter.measured_attempts == 2

    def test_card_with_reclaim_left_defers_toward_convergence_instead_of_attempting(self) -> None:
        """The attempt runs only against the most room the card will ever offer, never over live work.

        The card still holds something reclaimable, so the attempt is refused. The verdict is a DEFER that
        routes that reclaim rather than the terminal DENY: the head is refused on a condition it does not
        control, and denying it there would decide servability from a pool shape that is still changing. The
        terminal verdict stays reachable, from a card that has actually converged.
        """
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head(has_reclaimable_idle_model=True))
        assert verdict.disposition == VramDisposition.DEFER
        assert verdict.measured_attempt is False
        assert arbiter.measured_attempts == 0
        assert ActuatorCommandKind.EVICT_IDLE_MODEL in [c.kind for c in verdict.required_actuations]

    def test_reroutable_candidate_denies_so_the_other_card_takes_it(self) -> None:
        """Rerouting to a card that fits the candidate beats attempting on one that may not."""
        arbiter = VramArbiter()
        roomy = _roomy_state(total_vram_mb=48000.0, device_free_mb=40000.0)
        arbiter.begin_cycle(MeasuredVramSnapshot(devices={0: self._card(), 1: roomy}))
        verdict = arbiter.evaluate(self._head())
        assert verdict.disposition == VramDisposition.DENY
        assert arbiter.measured_attempts == 0

    def test_non_head_requests_never_attempt(self) -> None:
        """Only the head of queue may spend the attempt; a line-skipping request denies as before."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head(is_head_of_queue=False))
        assert verdict.disposition == VramDisposition.DENY
        assert arbiter.measured_attempts == 0

    def test_attempt_reason_names_the_ceiling_arithmetic(self) -> None:
        """The admit explains itself: candidate, ceiling, and the overshoot that was tolerated."""
        arbiter = VramArbiter()
        arbiter.begin_cycle(_snapshot(self._card()))
        verdict = arbiter.evaluate(self._head())
        assert "measured load attempt" in verdict.reason
        assert "achievable ceiling" in verdict.reason


def test_a_reservation_refresh_replaces_only_the_reservation_terms() -> None:
    """The refresh changes a card's outstanding reservations and leaves its measured terms as frozen."""
    arbiter = VramArbiter()
    frozen = _roomy_state(planned_unmaterialized_mb=500.0)
    untouched = _roomy_state(planned_unmaterialized_mb=700.0)
    arbiter.begin_cycle(MeasuredVramSnapshot(devices={0: frozen, 1: untouched}))

    arbiter.refresh_cycle_reservations({0: (6000.0, 250.0)})

    assert arbiter.cycle_device_indices == (0, 1)
    refreshed = arbiter._cycle.device(0)  # type: ignore[union-attr]
    assert refreshed is not None
    assert refreshed.planned_unmaterialized_mb == 6000.0
    assert refreshed.preload_planned_unmaterialized_mb == 250.0
    assert refreshed.device_free_mb == frozen.device_free_mb
    assert refreshed.committed_vram_mb == frozen.committed_vram_mb
    assert arbiter._cycle.device(1) is untouched  # type: ignore[union-attr]


def test_a_candidate_that_fit_the_frozen_reservations_is_held_after_the_refresh() -> None:
    """A request that fit before a booking made in the same cycle does not fit once the booking is counted."""
    arbiter = VramArbiter()
    arbiter.begin_cycle(MeasuredVramSnapshot(devices={0: _roomy_state(device_free_mb=9000.0)}))
    request = _preload(candidate_delta_mb=4000.0)
    assert arbiter.evaluate(request).admits

    arbiter.refresh_cycle_reservations({0: (6000.0, 0.0)})

    assert not arbiter.evaluate(request).admits


def test_a_reservation_refresh_before_the_first_cycle_does_nothing() -> None:
    """Without a frozen cycle the refresh leaves the arbiter without one."""
    arbiter = VramArbiter()

    arbiter.refresh_cycle_reservations({0: (6000.0, 0.0)})

    assert arbiter.has_cycle is False
    assert arbiter.cycle_device_indices == ()
