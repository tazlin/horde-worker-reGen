"""Tests for card capability aggregation and safe multi-card pop shaping.

The aggregate helper exposes independent field unions for analysis. Production emits that envelope only for
externally equivalent cards; heterogeneous cards require complete card-scoped requests so model, feature,
policy, and resolution correlations remain intact. A single-card plan reduces to that card's config.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.gpu.gpu_pop_shaping import (
    CardIntakeLoad,
    HeldJobIntake,
    advertised_capabilities,
    card_intake_loads,
    requires_card_scoped_pops,
    under_fed_cards,
)
from tests.process_management.conftest import make_mock_bridge_data, make_test_card_runtimes


def _card(*, device_index: int, max_concurrent: int, **config_overrides: object) -> CardRuntime:
    """A single CardRuntime whose effective config includes the given overrides."""
    config = make_mock_bridge_data(**config_overrides)
    runtimes = make_test_card_runtimes(
        device_indices=(device_index,),
        config=config,
        max_concurrent_inference=max_concurrent,
    )
    return runtimes[device_index]


class TestUnionAdvertising:
    """The aggregate envelope is the most permissive value across the selected cards."""

    def test_unions_models_features_resolution_and_threads(self) -> None:
        """Models union, features OR, max_power max, and threads sum across the two cards."""
        card0 = _card(
            device_index=0,
            max_concurrent=2,
            image_models_to_load=["model_a", "shared"],
            nsfw=False,
            allow_controlnet=False,
            allow_lora=True,
            max_power=8,
        )
        card1 = _card(
            device_index=1,
            max_concurrent=1,
            image_models_to_load=["model_b", "shared"],
            nsfw=True,
            allow_controlnet=True,
            allow_lora=False,
            max_power=16,
        )

        envelope = advertised_capabilities({0: card0, 1: card1})

        assert envelope.models == frozenset({"model_a", "model_b", "shared"})
        assert envelope.nsfw is False  # card 0 is SFW, so the combined offer is SFW
        assert envelope.allow_controlnet is True  # card 1 allows ControlNet
        assert envelope.allow_lora is True  # card 0 allows LoRA
        assert envelope.max_power == 16  # the bigger card's resolution ceiling
        assert envelope.threads == 3  # 2 + 1 summed concurrency

    def test_single_card_envelope_matches_that_card(self) -> None:
        """A one-card plan advertises exactly that card's config (the single-GPU reduction)."""
        card0 = _card(
            device_index=0,
            max_concurrent=2,
            image_models_to_load=["only_model"],
            nsfw=True,
            allow_post_processing=False,
            max_power=8,
        )

        envelope = advertised_capabilities({0: card0})

        assert envelope.models == frozenset({"only_model"})
        assert envelope.nsfw is True
        assert envelope.allow_post_processing is False
        assert envelope.max_power == 8
        assert envelope.threads == 2

    def test_sdxl_controlnet_union_requires_one_card_with_that_exact_support(self) -> None:
        """A broad ControlNet opt-in on every card does not imply SDXL ControlNet support."""
        classic_only = _card(
            device_index=0,
            max_concurrent=1,
            allow_img2img=True,
            allow_controlnet=True,
            allow_sdxl_controlnet=False,
        )
        sdxl = _card(
            device_index=1,
            max_concurrent=1,
            allow_img2img=True,
            allow_controlnet=True,
            allow_sdxl_controlnet=True,
        )

        assert advertised_capabilities({0: classic_only}).allow_controlnet is True
        assert advertised_capabilities({0: classic_only}).allow_sdxl_controlnet is False
        assert advertised_capabilities({0: classic_only, 1: sdxl}).allow_sdxl_controlnet is True

    def test_mixed_nsfw_policy_advertises_sfw(self) -> None:
        """A popped job cannot be attributed to a card, so a mixed fleet must offer SFW work only."""
        sfw = _card(device_index=0, max_concurrent=1, nsfw=False)
        nsfw = _card(device_index=1, max_concurrent=1, nsfw=True)
        also_nsfw = _card(device_index=2, max_concurrent=1, nsfw=True)

        assert advertised_capabilities({0: sfw, 1: nsfw}).nsfw is False
        assert advertised_capabilities({1: nsfw, 2: also_nsfw}).nsfw is True
        assert advertised_capabilities({0: sfw}).nsfw is False
        assert advertised_capabilities({1: nsfw}).nsfw is True

    def test_extended_offer_requires_every_server_extended_type(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A backend missing any extended type must not emit the protocol's all-extended bit.

        The backend map is read once and cached, so the gap is injected into hordelib's constants and the
        cache is cleared around the check; the restored map is re-read afterwards.
        """
        import hordelib.pipeline.constants as backend_constants

        from horde_worker_regen.process_management.gpu import gpu_eligibility

        without_color = {k: v for k, v in backend_constants.CONTROLNET_IMAGE_PREPROCESSOR_MAP.items() if k != "color"}
        monkeypatch.setattr(backend_constants, "CONTROLNET_IMAGE_PREPROCESSOR_MAP", without_color)
        gpu_eligibility._implementation_image_features.cache_clear()
        try:
            card = _card(
                device_index=0,
                max_concurrent=1,
                allow_img2img=True,
                allow_controlnet=True,
                allow_sdxl_controlnet=True,
            )

            assert advertised_capabilities({0: card}).allow_extended_controlnet is False
        finally:
            gpu_eligibility._implementation_image_features.cache_clear()

    def test_extended_offer_is_emitted_when_the_backend_serves_every_extended_type(self) -> None:
        """With every extended type served, the protocol's all-extended bit follows the ControlNet opt-in."""
        card = _card(
            device_index=0,
            max_concurrent=1,
            allow_img2img=True,
            allow_controlnet=True,
            allow_sdxl_controlnet=True,
        )

        assert advertised_capabilities({0: card}).allow_extended_controlnet is True

    def test_empty_card_plan_cannot_create_a_feature_offer(self) -> None:
        """An absent runtime plan is handled by the caller rather than represented as a fictitious profile."""
        with pytest.raises(ValueError, match="At least one card"):
            advertised_capabilities({})

    def test_heterogeneous_models_and_features_require_card_scoped_pops(self) -> None:
        """Do not flatten model-feature correlations into an unsafe Cartesian union."""
        plain = _card(
            device_index=0,
            max_concurrent=1,
            image_models_to_load=["plain-model"],
            allow_controlnet=False,
        )
        control = _card(
            device_index=1,
            max_concurrent=1,
            image_models_to_load=["control-model"],
            allow_img2img=True,
            allow_controlnet=True,
        )

        assert requires_card_scoped_pops({0: plain, 1: control}) is True

    def test_max_batch_is_the_largest_any_card_accepts(self) -> None:
        """The envelope's batch ceiling is the max across cards, like max_power."""
        small = _card(device_index=0, max_concurrent=1, image_models_to_load=["shared"], max_batch=1)
        large = _card(device_index=1, max_concurrent=1, image_models_to_load=["shared"], max_batch=6)

        assert advertised_capabilities({0: small, 1: large}).max_batch == 6
        assert advertised_capabilities({0: small}).max_batch == 1

    def test_differing_max_batch_requires_card_scoped_pops(self) -> None:
        """Batch size is a per-job field, so a union offering more than a card accepts must be scoped."""
        small = _card(device_index=0, max_concurrent=1, image_models_to_load=["shared"], max_batch=1)
        large = _card(device_index=1, max_concurrent=1, image_models_to_load=["shared"], max_batch=6)

        assert requires_card_scoped_pops({0: small, 1: large}) is True

    def test_equivalent_card_offers_remain_safe_to_union(self) -> None:
        """Thread and hardware differences do not force scoping when every returned-job field is equivalent."""
        first = _card(device_index=0, max_concurrent=1, image_models_to_load=["shared"], max_power=8)
        second = _card(device_index=1, max_concurrent=2, image_models_to_load=["shared"], max_power=8)

        assert requires_card_scoped_pops({0: first, 1: second}) is False


class TestUnderFedCard:
    """Adaptive targeting picks the card the local queue is starving past the balance threshold."""

    def test_targets_the_starved_card_when_queue_is_lopsided(self) -> None:
        """Three of four held jobs run only on card 0, so card 1 is under-fed (75% >= 0.5 threshold)."""
        eligible_sets = [{0}, {0}, {0}, {0, 1}]
        assert under_fed_cards(eligible_sets, [0, 1], balance_threshold=0.5) == {1}

    def test_no_target_when_queue_is_balanced(self) -> None:
        """When most work is servable by both cards, neither is starved past the threshold."""
        eligible_sets = [{0, 1}, {0, 1}, {0}, {1}]
        assert under_fed_cards(eligible_sets, [0, 1], balance_threshold=0.5) == set()

    def test_picks_the_most_starved_of_several(self) -> None:
        """Card 2 (served by none of the held jobs) is more under-fed than card 1."""
        eligible_sets = [{0}, {0}, {0, 1}, {0, 1}]
        assert under_fed_cards(eligible_sets, [0, 1, 2], balance_threshold=0.5) == {2}

    def test_single_card_and_empty_queue_never_target(self) -> None:
        """One card cannot be lopsided, and an empty queue gives nothing to balance against."""
        assert under_fed_cards([{0}, {0}], [0], balance_threshold=0.5) == set()
        assert under_fed_cards([], [0, 1], balance_threshold=0.5) == set()

    def test_ties_ignore_device_order_and_require_positive_imbalance(self) -> None:
        """With threshold zero, a fully shared queue still leaves the normal offer intact."""
        assert under_fed_cards([{0}], [2, 0, 1], balance_threshold=1.0) == {1, 2}
        assert under_fed_cards([{0, 1, 2}], [2, 0, 1], balance_threshold=0.0) == set()

    def test_threshold_gates_targeting(self) -> None:
        """Half the queue unservable by card 1 targets it at threshold 0.5 but not at 0.75."""
        eligible_sets = [{0}, {0}, {0, 1}, {0, 1}]
        assert under_fed_cards(eligible_sets, [0, 1], balance_threshold=0.5) == {1}
        assert under_fed_cards(eligible_sets, [0, 1], balance_threshold=0.75) == set()


_CARDS = st.integers(min_value=1, max_value=4)


@st.composite
def _held_jobs_and_budgets(
    draw: st.DrawFn, *, every_card_eligible: bool = False
) -> tuple[list[HeldJobIntake], dict[int, int]]:
    card_count = draw(_CARDS)
    cards = list(range(card_count))
    budgets = {card: draw(st.integers(min_value=1, max_value=4)) for card in cards}
    jobs: list[HeldJobIntake] = []
    for _ in range(draw(st.integers(min_value=0, max_value=10))):
        eligible = (
            frozenset(cards)
            if every_card_eligible
            else frozenset(draw(st.sets(st.sampled_from(cards), min_size=0, max_size=card_count)))
        )
        running_card = draw(st.one_of(st.none(), st.sampled_from(cards)))
        jobs.append(
            HeldJobIntake(
                eligible_cards=eligible,
                running_card=running_card,
                megapixelsteps=draw(st.integers(min_value=1, max_value=140)),
                dispatchable=draw(st.booleans()),
            ),
        )
    return jobs, budgets


class TestCardIntakeLoads:
    """Every held job is charged to one card, and to a card that can run it when one exists."""

    @given(_held_jobs_and_budgets(), st.integers(min_value=0, max_value=40))
    def test_the_card_loads_sum_to_the_worker_totals(
        self,
        held: tuple[list[HeldJobIntake], dict[int, int]],
        submit_charge: int,
    ) -> None:
        """No job is charged twice or dropped, so the worker's status totals are unchanged."""
        jobs, budgets = held
        loads = card_intake_loads(jobs, budgets, submit_megapixelsteps_by_card={0: submit_charge})

        assert set(loads) == set(budgets)
        assert sum(load.jobs for load in loads.values()) == len(jobs)
        assert sum(load.megapixelsteps for load in loads.values()) == (
            sum(job.megapixelsteps for job in jobs) + submit_charge
        )
        assert sum(load.standby_jobs for load in loads.values()) == sum(
            1 for job in jobs if job.dispatchable and job.running_card is None
        )

    @given(_held_jobs_and_budgets(every_card_eligible=True))
    def test_some_card_is_under_budget_whenever_the_summed_budget_has_room(
        self,
        held: tuple[list[HeldJobIntake], dict[int, int]],
    ) -> None:
        """Where every card can run every job, a card is under budget whenever the summed count is."""
        jobs, budgets = held
        loads = card_intake_loads(jobs, budgets)

        if len(jobs) < sum(budgets.values()):
            assert any(loads[card].jobs < budgets[card] for card in budgets)

    @given(_held_jobs_and_budgets())
    def test_a_waiting_job_is_charged_to_a_card_that_can_run_it(
        self,
        held: tuple[list[HeldJobIntake], dict[int, int]],
    ) -> None:
        """A card's load holds only running jobs on it and waiting jobs that it can run or that no card can run."""
        jobs, budgets = held
        loads = card_intake_loads(jobs, budgets)

        for card in budgets:
            chargeable = sum(
                1
                for job in jobs
                if job.running_card == card
                or (job.running_card is None and (card in job.eligible_cards or not job.eligible_cards))
            )
            assert loads[card].jobs <= chargeable

    def test_jobs_only_one_card_can_run_leave_the_other_card_empty(self) -> None:
        """Three waiting jobs and one running job for card 0 do not charge anything to card 1."""
        only_card_0 = frozenset({0})
        jobs = [
            HeldJobIntake(eligible_cards=only_card_0, running_card=0, megapixelsteps=25, dispatchable=False),
            HeldJobIntake(eligible_cards=only_card_0, running_card=None, megapixelsteps=25, dispatchable=True),
            HeldJobIntake(eligible_cards=only_card_0, running_card=None, megapixelsteps=25, dispatchable=True),
            HeldJobIntake(eligible_cards=only_card_0, running_card=None, megapixelsteps=25, dispatchable=False),
        ]

        loads = card_intake_loads(jobs, {0: 1, 1: 3})

        assert loads[0] == CardIntakeLoad(jobs=4, megapixelsteps=100, standby_jobs=2, waiting_jobs=3)
        assert loads[1] == CardIntakeLoad(jobs=0, megapixelsteps=0, standby_jobs=0)

    def test_shared_jobs_go_to_the_least_filled_card(self) -> None:
        """Shared jobs fill the cards in proportion to their budgets."""
        both = frozenset({0, 1})
        waiting = [
            HeldJobIntake(eligible_cards=both, running_card=None, megapixelsteps=10, dispatchable=True)
            for _ in range(4)
        ]

        loads = card_intake_loads(waiting, {0: 1, 1: 3})

        assert (loads[0].jobs, loads[1].jobs) == (1, 3)

    def test_one_card_holds_the_worker_totals(self) -> None:
        """On one card the load is the whole queue, the summed megapixelsteps and the submit charge."""
        jobs = [
            HeldJobIntake(eligible_cards=frozenset({0}), running_card=0, megapixelsteps=30, dispatchable=False),
            HeldJobIntake(eligible_cards=frozenset(), running_card=None, megapixelsteps=12, dispatchable=True),
        ]

        loads = card_intake_loads(jobs, {0: 2}, submit_megapixelsteps_by_card={0: 8})

        assert loads == {0: CardIntakeLoad(jobs=2, megapixelsteps=50, standby_jobs=1, waiting_jobs=1)}
