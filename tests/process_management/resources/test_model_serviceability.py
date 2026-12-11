"""Tests for model-level VRAM serviceability arithmetic."""

from __future__ import annotations

import pytest
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE

from horde_worker_regen.process_management.gpu.gpu_eligibility import eligible_card_indices_for
from horde_worker_regen.process_management.resources.admission_identity import admission_noise_buffer_mb
from horde_worker_regen.process_management.resources.model_serviceability import (
    ConstrainedLaneState,
    ModelFootprintFigures,
    ModelServiceabilityTier,
    WholeCardSeat,
    assess_model_serviceability,
    check_card_weight_budget,
    decide_constrained_offer,
    held_back_from_offer,
    max_power_to_pixels,
    model_footprint_figures_for_baseline,
    model_serviceability_verdicts,
)
from horde_worker_regen.process_management.resources.resource_budget import predict_job_weight_mb
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_model_reference_record,
    make_test_card_runtimes,
    make_test_model_metadata,
    moss_card_below_recommended_minimum_mb,
)

_GB = 1024.0

# Core weights plus per-megapixel sampling activation, matching hordelib's burden seeds.
_SD15 = ModelFootprintFigures(weights_mb=3200.0, activation_per_megapixel_mb=900.0)
_SDXL = ModelFootprintFigures(weights_mb=4900.0, activation_per_megapixel_mb=1200.0)
_FLUX = ModelFootprintFigures(weights_mb=11500.0, activation_per_megapixel_mb=1500.0)


@pytest.mark.parametrize(
    ("card_gb", "figures", "expected"),
    [
        (8, _SD15, True),
        (8, _SDXL, True),
        (8, _FLUX, False),
        (16, _SD15, True),
        (16, _SDXL, True),
        (16, _FLUX, True),
        (24, _SD15, True),
        (24, _SDXL, True),
        (24, _FLUX, True),
    ],
)
def test_serviceability_scales_by_card_capacity(
    card_gb: int,
    figures: ModelFootprintFigures,
    expected: bool,
) -> None:
    """8GB excludes only models whose smallest job exceeds it; 16GB and 24GB keep fitting figures."""
    total_mb = card_gb * _GB

    verdict = assess_model_serviceability(
        total_vram_mb=total_mb,
        baseline_mb=1024.0,
        noise_buffer_mb=admission_noise_buffer_mb(total_mb),
        figures=figures,
    )

    assert verdict.serviceable is expected


def test_unknown_footprint_does_not_exclude_model() -> None:
    """Missing model figures abstain rather than de-listing a model."""
    verdict = assess_model_serviceability(
        total_vram_mb=8 * _GB,
        baseline_mb=1024.0,
        noise_buffer_mb=None,
        figures=None,
    )

    assert verdict.serviceable is True
    assert verdict.tier is ModelServiceabilityTier.SERVICEABLE


def test_sdxl_on_8gb_is_constrained_only_when_max_power_job_does_not_fit() -> None:
    """With ~6.1 GB usable SDXL fits at 512x512 but not at 1024x1024; the verdict names the largest fitting cap."""
    total_mb = 8 * _GB
    baseline_mb = 1536.0
    capacity_mb = total_mb - baseline_mb - admission_noise_buffer_mb(total_mb)

    fits = assess_model_serviceability(
        total_vram_mb=total_mb,
        baseline_mb=baseline_mb,
        noise_buffer_mb=None,
        figures=_SDXL,
        max_pixels=max_power_to_pixels(8),
    )
    assert fits.tier is ModelServiceabilityTier.SERVICEABLE

    constrained = assess_model_serviceability(
        total_vram_mb=total_mb,
        baseline_mb=baseline_mb,
        noise_buffer_mb=None,
        figures=_SDXL,
        max_pixels=max_power_to_pixels(64),
    )
    assert constrained.tier is ModelServiceabilityTier.CONSTRAINED
    assert constrained.serviceable is True
    cap = constrained.largest_fitting_max_power
    assert cap is not None
    assert 8 <= cap < 64
    assert _SDXL.footprint_mb(max_power_to_pixels(cap)) <= capacity_mb
    assert _SDXL.footprint_mb(max_power_to_pixels(cap + 1)) > capacity_mb
    assert "does NOT fit" in constrained.reason()
    assert f"largest fitting max_power is {cap}" in constrained.reason()


def test_unserviceable_when_smallest_job_does_not_fit() -> None:
    """Flux on 8GB cannot host even a 512x512 job, regardless of ``max_pixels``."""
    verdict = assess_model_serviceability(
        total_vram_mb=8 * _GB,
        baseline_mb=1024.0,
        noise_buffer_mb=None,
        figures=_FLUX,
        max_pixels=max_power_to_pixels(8),
    )

    assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE
    assert verdict.serviceable is False
    assert verdict.largest_fitting_max_power is None


# A streaming baseline: core weights that no consumer card can hold resident, with hordelib's recommended
# minimum card carried alongside (the qwen_image seed shape).
_STREAMING = ModelFootprintFigures(
    weights_mb=19500.0,
    activation_per_megapixel_mb=1500.0,
    min_recommended_card_mb=16000.0,
)


class TestStreamingBaselineServiceability:
    """A model whose core weights cannot be resident is judged by its recommended minimum card."""

    def test_a_card_meeting_the_recommended_minimum_serves_a_streaming_model_at_full_size(self) -> None:
        """24 GB minus a desktop baseline: the weights overflow, the recommended card fits, no size cap."""
        verdict = assess_model_serviceability(
            total_vram_mb=24 * _GB,
            baseline_mb=3600.0,
            noise_buffer_mb=None,
            figures=_STREAMING,
            max_pixels=max_power_to_pixels(32),
        )
        assert verdict.capacity_mb is not None and _STREAMING.streams_on(verdict.capacity_mb)
        assert verdict.tier is ModelServiceabilityTier.SERVICEABLE
        assert "streams" in verdict.reason()

    def test_a_card_below_the_recommended_minimum_cannot_serve_a_streaming_model(self) -> None:
        """16 GB minus a baseline sits under the recommended card: not offered at any size."""
        verdict = assess_model_serviceability(
            total_vram_mb=16 * _GB,
            baseline_mb=1500.0,
            noise_buffer_mb=None,
            figures=_STREAMING,
        )
        assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE

    def test_an_unknown_recommended_minimum_keeps_the_conservative_answer(self) -> None:
        """Without a recommended card there is nothing to judge a streaming fit by, so it does not fit."""
        figures = ModelFootprintFigures(weights_mb=19500.0, activation_per_megapixel_mb=1500.0)
        verdict = assess_model_serviceability(
            total_vram_mb=24 * _GB,
            baseline_mb=3600.0,
            noise_buffer_mb=None,
            figures=figures,
        )
        assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE
        assert "unknown" in verdict.reason()

    def test_a_resident_baseline_is_not_judged_by_its_recommendation(self) -> None:
        """SDXL on 8 GB: the weights fit, so the resident inequality governs even with a recommendation set.

        The recommendation may sit above what a small card achieves; a model the card provably seats must not
        be delisted by it.
        """
        sdxl = ModelFootprintFigures(
            weights_mb=4900.0,
            activation_per_megapixel_mb=1200.0,
            min_recommended_card_mb=8000.0,
        )
        verdict = assess_model_serviceability(
            total_vram_mb=8 * _GB,
            baseline_mb=512.0,
            noise_buffer_mb=None,
            figures=sdxl,
        )
        assert verdict.tier is not ModelServiceabilityTier.UNSERVICEABLE


class TestWholeCardServiceability:
    """A whole-card model is judged by its recommended minimum card against the card total, at any job size."""

    _KREA = ModelFootprintFigures(
        weights_mb=12600.0,
        activation_per_megapixel_mb=1500.0,
        min_recommended_card_mb=14000.0,
    )

    def test_a_16gb_card_serves_a_whole_card_model_at_full_size(self) -> None:
        """Krea-class weights on 16 GB behind a 2 GB desktop baseline: the co-fit caps it, the card class fits."""
        resident = assess_model_serviceability(
            total_vram_mb=16375.0,
            baseline_mb=2087.0,
            noise_buffer_mb=None,
            figures=self._KREA,
            max_pixels=max_power_to_pixels(32),
        )
        assert resident.tier is ModelServiceabilityTier.CONSTRAINED

        whole_card = assess_model_serviceability(
            total_vram_mb=16375.0,
            baseline_mb=2087.0,
            noise_buffer_mb=None,
            figures=self._KREA,
            max_pixels=max_power_to_pixels(32),
            whole_card=True,
        )
        assert whole_card.tier is ModelServiceabilityTier.SERVICEABLE
        assert whole_card.largest_fitting_max_power is not None
        assert "whole-card" in whole_card.reason()

    def test_a_card_below_the_recommended_minimum_cannot_serve_a_whole_card_model(self) -> None:
        """12 GB is under the recommended card: not offered at any size, whatever the resident arithmetic says."""
        verdict = assess_model_serviceability(
            total_vram_mb=12 * _GB,
            baseline_mb=500.0,
            noise_buffer_mb=None,
            figures=self._KREA,
            max_pixels=max_power_to_pixels(8),
            whole_card=True,
        )
        assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE

    def test_an_unknown_recommended_minimum_keeps_the_conservative_answer(self) -> None:
        """Without a recommended card there is nothing to judge a whole-card fit by."""
        figures = ModelFootprintFigures(weights_mb=12600.0, activation_per_megapixel_mb=1500.0)
        verdict = assess_model_serviceability(
            total_vram_mb=24 * _GB,
            baseline_mb=500.0,
            noise_buffer_mb=None,
            figures=figures,
            whole_card=True,
        )
        assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE
        assert "unknown" in verdict.reason()


class TestConstrainedOfferLane:
    """A constrained model rides its own capped pop instead of capping every other model's pop."""

    _OFFER = frozenset({"heavy", "light", "other"})

    def test_no_constrained_model_leaves_the_offer_alone(self) -> None:
        """With no constrained model the offer and max_power pass through and the cadence resets."""
        decision = decide_constrained_offer(
            ConstrainedLaneState(full_cycles_taken=2),
            offered_models=self._OFFER,
            model_caps={},
            pop_max_power=32,
        )
        assert decision.advertised_models == self._OFFER
        assert decision.pop_max_power == 32
        assert decision.constrained_pop is False
        assert decision.next_state == ConstrainedLaneState()

    def test_full_size_pops_alternate_with_one_constrained_pop(self) -> None:
        """Three full-size pops of the unconstrained models, then one pop of the constrained model at its cap."""
        state = ConstrainedLaneState()
        seen: list[tuple[frozenset[str], int, bool]] = []
        for _ in range(8):
            decision = decide_constrained_offer(
                state,
                offered_models=self._OFFER,
                model_caps={"heavy": 19},
                pop_max_power=32,
                full_cycles=3,
            )
            seen.append((decision.advertised_models, decision.pop_max_power, decision.constrained_pop))
            state = decision.next_state
        full = (frozenset({"light", "other"}), 32, False)
        constrained = (frozenset({"heavy"}), 19, True)
        assert seen == [full, full, full, constrained, full, full, full, constrained]

    def test_a_wholly_constrained_offer_is_capped_as_one_pop(self) -> None:
        """With nothing to protect, every model goes out capped at the smallest cap."""
        decision = decide_constrained_offer(
            ConstrainedLaneState(),
            offered_models=frozenset({"heavy", "heavier"}),
            model_caps={"heavy": 19, "heavier": 12},
            pop_max_power=32,
        )
        assert decision.advertised_models == frozenset({"heavy", "heavier"})
        assert decision.pop_max_power == 12
        assert decision.constrained_pop is False

    def test_an_idle_fill_pop_carries_the_unconstrained_models_at_full_size(self) -> None:
        """An idle-fill pop requests the quickest work: the constrained model is left out and nothing is capped."""
        state = ConstrainedLaneState(full_cycles_taken=3)
        decision = decide_constrained_offer(
            state,
            offered_models=self._OFFER,
            model_caps={"heavy": 19},
            pop_max_power=32,
            idle_fill=True,
        )
        assert decision.advertised_models == frozenset({"light", "other"})
        assert decision.pop_max_power == 32
        assert decision.constrained_pop is False
        assert decision.next_state == state

    def test_a_wholly_constrained_idle_fill_pop_is_still_capped(self) -> None:
        """With every offered model constrained there is nothing to protect on an idle-fill pop either."""
        decision = decide_constrained_offer(
            ConstrainedLaneState(),
            offered_models=frozenset({"heavy"}),
            model_caps={"heavy": 19},
            pop_max_power=32,
            idle_fill=True,
        )
        assert decision.advertised_models == frozenset({"heavy"})
        assert decision.pop_max_power == 19

    def test_a_pinned_constrained_model_takes_the_constrained_pop_now(self) -> None:
        """A whole-card claim's model rides its capped pop whatever the cadence says, so the claim never empties it."""
        decision = decide_constrained_offer(
            ConstrainedLaneState(full_cycles_taken=0),
            offered_models=self._OFFER,
            model_caps={"heavy": 19},
            pop_max_power=32,
            pinned_model="heavy",
            idle_fill=True,
        )
        assert decision.advertised_models == frozenset({"heavy"})
        assert decision.pop_max_power == 19
        assert decision.constrained_pop is True
        assert decision.next_state == ConstrainedLaneState()

    def test_a_pinned_unconstrained_model_leaves_the_cadence_alone(self) -> None:
        """A claim for a model the card fits at full size changes nothing about the lane."""
        state = ConstrainedLaneState(full_cycles_taken=1)
        decision = decide_constrained_offer(
            state,
            offered_models=self._OFFER,
            model_caps={"heavy": 19},
            pop_max_power=32,
            pinned_model="light",
        )
        assert decision.advertised_models == frozenset({"light", "other"})
        assert decision.pop_max_power == 32
        assert decision.next_state == ConstrainedLaneState(full_cycles_taken=2)

    def test_a_cap_never_exceeds_the_configured_max_power(self) -> None:
        """A cap above the configured max_power is clamped to it on the constrained pop."""
        decision = decide_constrained_offer(
            ConstrainedLaneState(full_cycles_taken=3),
            offered_models=self._OFFER,
            model_caps={"heavy": 40},
            pop_max_power=32,
        )
        assert decision.pop_max_power == 32


def test_footprint_figures_forward_the_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The serviceability footprint is looked up by model name so a per-model override applies."""
    import hordelib.feature_impact as feature_impact

    calls: list[tuple[str, str | None]] = []

    class _StubBurden:
        vram_per_megapixel_mb = 1500.0
        min_recommended_vram_mb = 14000.0

        def resident_weight_estimate_mb(self) -> float:
            return 12600.0

    def recorder(baseline: str, model_name: str | None = None) -> object:
        calls.append((baseline, model_name))
        return _StubBurden()

    monkeypatch.setattr(feature_impact, "get_baseline_burden", recorder)

    figures = model_footprint_figures_for_baseline("qwen_image", "Krea2-Turbo_fp8")

    assert figures is not None
    assert figures.weights_mb == 12600.0
    assert calls == [("qwen_image", "Krea2-Turbo_fp8")]


class TestModelServiceabilityVerdicts:
    """One verdict function serves the pop offer and the preload gate."""

    @staticmethod
    def _flux_card(total_vram_mb: float, *, noise_override_mb: int | None = None) -> tuple[dict, object]:
        model = "flux_model"
        config = make_mock_bridge_data(image_models_to_load=[model])
        config.vram_admission_noise_mb = noise_override_mb
        metadata = make_test_model_metadata(
            {model: make_mock_model_reference_record(model, baseline=KNOWN_IMAGE_GENERATION_BASELINE.flux_1)},
        )
        return make_test_card_runtimes(config=config, total_vram_mb=total_vram_mb), metadata

    def test_whole_card_model_is_judged_by_its_recommended_card_against_the_total(self) -> None:
        """A 16GB card meets Flux's 14GB recommendation even when foreign load leaves its smallest job streaming."""
        cards, metadata = self._flux_card(16384.0)

        verdicts = model_serviceability_verdicts(
            "flux_model",
            card_runtimes=cards,
            model_metadata=metadata,
            admission_baseline_provider=lambda _device: 4096.0,
            max_pixels=None,
        )

        assert [verdict.tier for _, verdict in verdicts] == [ModelServiceabilityTier.SERVICEABLE]
        assert verdicts[0][1].whole_card is True

    def test_the_offer_and_dispatch_use_the_same_cards_under_a_fixed_reservation(self) -> None:
        """With safety's footprint reserved on one of two 16GB cards, the offer and dispatch both keep Flux off it."""
        model = "flux_model"
        config = make_mock_bridge_data(image_models_to_load=[model])
        config.vram_admission_noise_mb = None
        metadata = make_test_model_metadata(
            {model: make_mock_model_reference_record(model, baseline=KNOWN_IMAGE_GENERATION_BASELINE.flux_1)},
        )
        cards = make_test_card_runtimes(config=config, total_vram_mb=16384.0, device_indices=(0, 1))
        reserved = {1: 3044.0}

        def serviceable_cards(reserved_by_card: dict[int, float] | None) -> set[int]:
            verdicts = model_serviceability_verdicts(
                model,
                card_runtimes=cards,
                model_metadata=metadata,
                admission_baseline_provider=None,
                max_pixels=None,
                fixed_reserved_vram_mb_by_card=reserved_by_card,
            )
            return {card.device_index for card, verdict in verdicts if verdict.serviceable}

        job = make_job_pop_response(model=model, width=1024, height=1024)
        baseline = KNOWN_IMAGE_GENERATION_BASELINE.flux_1.value
        dispatch_cards = eligible_card_indices_for(
            job,
            cards,
            baseline=baseline,
            weight_mb=predict_job_weight_mb(job, baseline),
            fixed_reserved_vram_mb_by_card=reserved,
        )

        assert serviceable_cards(None) == {0, 1}
        assert serviceable_cards(reserved) == {0}
        assert dispatch_cards == {0}
        only_the_reserved_card = {1: cards[1]}
        assert held_back_from_offer(
            model_serviceability_verdicts(
                model,
                card_runtimes=only_the_reserved_card,
                model_metadata=metadata,
                admission_baseline_provider=None,
                max_pixels=None,
                fixed_reserved_vram_mb_by_card=reserved,
            ),
        )

    def test_a_card_below_the_recommendation_is_unserviceable(self) -> None:
        """An 8GB card cannot meet the recommendation, so the model is neither offered nor preloaded."""
        cards, metadata = self._flux_card(8192.0)

        verdicts = model_serviceability_verdicts(
            "flux_model",
            card_runtimes=cards,
            model_metadata=metadata,
            admission_baseline_provider=None,
            max_pixels=None,
        )

        assert [verdict.tier for _, verdict in verdicts] == [ModelServiceabilityTier.UNSERVICEABLE]

    def test_the_noise_buffer_is_the_cards_admission_margin(self) -> None:
        """The operator's per-card override is the slack the verdict subtracts, as runtime admission does."""
        cards, metadata = self._flux_card(16384.0, noise_override_mb=0)

        verdicts = model_serviceability_verdicts(
            "flux_model",
            card_runtimes=cards,
            model_metadata=metadata,
            admission_baseline_provider=None,
            max_pixels=None,
        )

        assert verdicts[0][1].noise_buffer_mb == 0.0

    @pytest.mark.parametrize(
        ("seat_mb", "expected"),
        [(19000.0, ModelServiceabilityTier.SERVICEABLE), (21000.0, ModelServiceabilityTier.UNSERVICEABLE)],
        ids=["seat_fits_the_ceiling", "seat_over_the_ceiling"],
    )
    def test_a_rung_two_model_is_judged_by_its_seat_against_the_achievable_ceiling(
        self,
        seat_mb: float,
        expected: ModelServiceabilityTier,
    ) -> None:
        """The seat against the ceiling decides the offer, whatever the recommended minimum card says."""
        cards, metadata = self._flux_card(24576.0)
        seen: list[tuple[str, int | None]] = []

        def seat(model: str, device_index: int | None) -> WholeCardSeat:
            seen.append((model, device_index))
            return WholeCardSeat(seat_mb=seat_mb, ceiling_mb=20000.0)

        verdicts = model_serviceability_verdicts(
            "flux_model",
            card_runtimes=cards,
            model_metadata=metadata,
            admission_baseline_provider=None,
            max_pixels=None,
            whole_card_seat_provider=seat,
        )

        assert [verdict.tier for _, verdict in verdicts] == [expected]
        assert verdicts[0][1].whole_card_seat == WholeCardSeat(seat_mb=seat_mb, ceiling_mb=20000.0)
        assert "achievable ceiling" in verdicts[0][1].reason()
        assert seen == [("flux_model", next(iter(cards)))]

    def test_a_model_with_no_seat_keeps_the_recommended_card_rule(self) -> None:
        """A provider that has no seat for the model leaves the verdict on its other rules."""
        cards, metadata = self._flux_card(16384.0)

        verdicts = model_serviceability_verdicts(
            "flux_model",
            card_runtimes=cards,
            model_metadata=metadata,
            admission_baseline_provider=None,
            max_pixels=None,
            whole_card_seat_provider=lambda _model, _device: None,
        )

        assert [verdict.tier for _, verdict in verdicts] == [ModelServiceabilityTier.SERVICEABLE]
        assert verdicts[0][1].whole_card_seat is None

    @pytest.mark.parametrize(
        ("seat", "expected"),
        [
            (WholeCardSeat(seat_mb=4173.0, ceiling_mb=7676.0), ModelServiceabilityTier.SERVICEABLE),
            (None, ModelServiceabilityTier.UNSERVICEABLE),
        ],
        ids=["seat_supplied", "no_seat"],
    )
    def test_a_fitting_seat_serves_a_card_below_the_recommended_minimum(
        self,
        seat: WholeCardSeat | None,
        expected: ModelServiceabilityTier,
    ) -> None:
        """A whole-card model whose weights pass the card's weight budget is checked by the seat when one is supplied.

        The card is below the ``moss_image`` recommended minimum card while the seed's core weights pass the
        card's weight budget, and the supplied seat fits the ceiling. The seat rule is the more lenient of the
        two here, so a caller that supplies the seat and one that does not reach opposite verdicts.
        """
        total_vram_mb = moss_card_below_recommended_minimum_mb()
        model = "moss_model"
        config = make_mock_bridge_data(image_models_to_load=[model])
        metadata = make_test_model_metadata(
            {model: make_mock_model_reference_record(model, baseline=KNOWN_IMAGE_GENERATION_BASELINE.moss_image)},
        )
        cards = make_test_card_runtimes(config=config, total_vram_mb=total_vram_mb)

        verdicts = model_serviceability_verdicts(
            model,
            card_runtimes=cards,
            model_metadata=metadata,
            admission_baseline_provider=None,
            max_pixels=None,
            whole_card_seat_provider=lambda _model, _device: seat,
        )

        figures = verdicts[0][1].figures
        assert figures is not None
        assert figures.min_recommended_card_mb > total_vram_mb
        assert verdicts[0][1].whole_card is True
        assert verdicts[0][1].over_weight_budget is False
        assert [verdict.tier for _, verdict in verdicts] == [expected]

    def test_no_serving_card_yields_no_verdict(self) -> None:
        """A model no card offers has nothing to judge."""
        cards, metadata = self._flux_card(16384.0)

        assert (
            model_serviceability_verdicts(
                "other_model",
                card_runtimes=cards,
                model_metadata=metadata,
                admission_baseline_provider=None,
                max_pixels=None,
            )
            == []
        )


# Core weights no 16 GB card's weight budget holds, with a recommended minimum card a 16 GB card meets (the
# qwen_image seed shape: the recommendation alone would offer it).
_OVER_BUDGET_ON_16GB = ModelFootprintFigures(
    weights_mb=19500.0,
    activation_per_megapixel_mb=1500.0,
    min_recommended_card_mb=14000.0,
)


class TestWeightBudget:
    """Core weights over the card's weight budget are unserviceable in every branch, as dispatch rules."""

    def test_streaming_model_over_the_budget_is_unserviceable_though_its_recommended_card_fits(self) -> None:
        """16 GB: the model streams and its recommended card fits the capacity, but the weights exceed the budget."""
        verdict = assess_model_serviceability(
            total_vram_mb=16 * _GB,
            baseline_mb=0.0,
            noise_buffer_mb=0.0,
            figures=_OVER_BUDGET_ON_16GB,
        )

        assert verdict.capacity_mb is not None
        assert _OVER_BUDGET_ON_16GB.streams_on(verdict.capacity_mb)
        assert _OVER_BUDGET_ON_16GB.min_recommended_card_mb <= verdict.capacity_mb
        assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE
        assert verdict.over_weight_budget is True
        assert verdict.largest_fitting_max_power is None
        assert "exceed the weight budget" in verdict.reason()

    def test_whole_card_model_over_the_budget_is_unserviceable_though_its_recommended_card_fits(self) -> None:
        """The whole-card branch compares the recommendation with the total; the budget still rules first."""
        verdict = assess_model_serviceability(
            total_vram_mb=16 * _GB,
            baseline_mb=0.0,
            noise_buffer_mb=0.0,
            figures=_OVER_BUDGET_ON_16GB,
            whole_card=True,
        )

        assert verdict.tier is ModelServiceabilityTier.UNSERVICEABLE
        assert "exceed the weight budget" in verdict.reason()

    @pytest.mark.parametrize("whole_card", [False, True])
    def test_the_same_figures_are_serviceable_on_a_24gb_card(self, whole_card: bool) -> None:
        """24 GB holds the weights within its budget, so the over-budget rule does not fire."""
        verdict = assess_model_serviceability(
            total_vram_mb=24 * _GB,
            baseline_mb=0.0,
            noise_buffer_mb=0.0,
            figures=_OVER_BUDGET_ON_16GB,
            whole_card=whole_card,
        )

        assert verdict.over_weight_budget is False
        assert verdict.tier is ModelServiceabilityTier.SERVICEABLE

    def test_a_whole_card_model_subtracts_the_fixed_reservation(self) -> None:
        """Krea-class weights fit a 16 GB card's budget, but not what a 2 GB fixed reservation leaves of it."""
        krea = ModelFootprintFigures(
            weights_mb=12600.0,
            activation_per_megapixel_mb=1500.0,
            min_recommended_card_mb=14000.0,
        )
        unreserved = assess_model_serviceability(
            total_vram_mb=16375.0,
            baseline_mb=0.0,
            noise_buffer_mb=None,
            figures=krea,
            whole_card=True,
        )
        reserved = assess_model_serviceability(
            total_vram_mb=16375.0,
            baseline_mb=0.0,
            noise_buffer_mb=None,
            figures=krea,
            whole_card=True,
            fixed_reserved_vram_mb=2000.0,
        )

        assert unreserved.tier is ModelServiceabilityTier.SERVICEABLE
        assert reserved.tier is ModelServiceabilityTier.UNSERVICEABLE
        assert "fixed reservation 2000 MB" in reserved.reason()

    def test_a_shared_card_model_ignores_the_fixed_reservation(self) -> None:
        """A model that shares the card meets the tenant through runtime admission, so its budget is the total's."""
        verdict = assess_model_serviceability(
            total_vram_mb=16375.0,
            baseline_mb=0.0,
            noise_buffer_mb=None,
            figures=_FLUX,
            fixed_reserved_vram_mb=8000.0,
        )

        assert verdict.weight_budget is not None
        assert verdict.weight_budget.fixed_reserved_vram_mb == 0.0
        assert verdict.over_weight_budget is False

    @pytest.mark.parametrize(
        ("total_vram_mb", "weight_mb"),
        [(16 * _GB, None), (None, 19500.0), (0.0, 19500.0)],
    )
    def test_unknown_weight_or_total_abstains(self, total_vram_mb: float | None, weight_mb: float | None) -> None:
        """Missing facts read as fitting, so missing metadata never de-lists a model."""
        check = check_card_weight_budget(total_vram_mb=total_vram_mb, weight_mb=weight_mb)

        assert check.fits is True
        assert check.budget_mb is None

    def test_a_reservation_leaving_no_usable_vram_does_not_fit(self) -> None:
        """A reservation as large as the card leaves no budget at all."""
        check = check_card_weight_budget(total_vram_mb=8192.0, weight_mb=100.0, fixed_reserved_vram_mb=8192.0)

        assert check.fits is False
        assert "does NOT fit" in check.reason()

    def test_a_failed_budget_lookup_fits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unavailable budget estimate must not block routing."""
        import hordelib.vram_planning as vram_planning

        def _raise(total_vram_mb: int) -> int:
            raise RuntimeError("no estimate")

        monkeypatch.setattr(vram_planning, "compute_weight_budget_mb", _raise)

        check = check_card_weight_budget(total_vram_mb=16 * _GB, weight_mb=19500.0)

        assert check.fits is True
        assert check.budget_mb is None

    @pytest.mark.parametrize(("total_vram_mb", "expected"), [(16384.0, False), (24576.0, True)])
    def test_the_offer_holds_back_a_qwen_image_model_a_16gb_card_cannot_hold(
        self,
        total_vram_mb: float,
        expected: bool,
    ) -> None:
        """The verdicts the popper reads use hordelib's qwen_image seeds and agree with the dispatch budget."""
        model = "qwen_model"
        config = make_mock_bridge_data(image_models_to_load=[model])
        config.vram_admission_noise_mb = None
        metadata = make_test_model_metadata(
            {model: make_mock_model_reference_record(model, baseline=KNOWN_IMAGE_GENERATION_BASELINE.qwen_image)},
        )

        verdicts = model_serviceability_verdicts(
            model,
            card_runtimes=make_test_card_runtimes(config=config, total_vram_mb=total_vram_mb),
            model_metadata=metadata,
            admission_baseline_provider=None,
            max_pixels=None,
        )

        assert [verdict.serviceable for _, verdict in verdicts] == [expected]
