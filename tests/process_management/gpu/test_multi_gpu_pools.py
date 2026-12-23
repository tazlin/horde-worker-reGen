"""Tests for per-card process pools, semaphores, and masking gating (Phase A3, increment 2).

Built around the GPU-free process-manager harness: a faked multi-card device map drives the per-card
CardRuntime plan without any real GPU. The single-card path is asserted to stay identical to before
multi-GPU existed (one runtime, no masking, the same process count).
"""

from __future__ import annotations

import dataclasses

from horde_worker_regen.process_management.ipc.supervisor_channel import CardSnapshot, StatsSample
from horde_worker_regen.process_management.jobs.job_popper import CardIntakeStatus
from horde_worker_regen.process_management.process_manager import (
    SystemResources,
    _card_intake_samples,
    _card_intake_snapshot_fields,
)
from horde_worker_regen.process_management.resources.device_info import TorchDeviceInfo, TorchDeviceMap
from tests.process_management.conftest import (
    make_mock_bridge_data,
    make_test_mp_primitives,
    make_testable_process_manager,
)

_GB = 1024 * 1024 * 1024


def _system_resources(*cards: tuple[int, int, str]) -> SystemResources:
    """Build a SystemResources from (index, total_vram_gb, kind) tuples."""
    return SystemResources(
        total_ram_bytes=64 * _GB,
        device_map=TorchDeviceMap(
            root={
                index: TorchDeviceInfo(
                    device_name=f"GPU{index}",
                    device_index=index,
                    total_memory=vram_gb * _GB,
                    kind=kind,
                )
                for index, vram_gb, kind in cards
            },
        ),
    )


class TestSingleCardInvariance:
    """A single-GPU host behaves exactly as before: one runtime, no masking, same process count."""

    def test_one_card_one_runtime_unmasked(self) -> None:
        """The default single fake card yields one CardRuntime with masking disabled."""
        manager = make_testable_process_manager()
        assert sorted(manager._card_runtimes) == [0]
        assert manager._card_runtimes[0].mask_kind is None  # default single-GPU is never masked
        assert manager._card_runtimes[0].device_index == 0

    def test_explicit_single_selection_is_masked(self) -> None:
        """An explicit gpu_device_indices selection masks even a single card (so it pins the chosen slot)."""
        manager = make_testable_process_manager(gpu_device_indices=[0])
        assert manager._card_runtimes[0].mask_kind == "cuda"


class TestMultiCardPools:
    """Two cards yield two independently-sized, independently-gated pools."""

    def test_two_cards_build_two_runtimes(self) -> None:
        """A heterogeneous 24GB+8GB pair produces a runtime per card, keyed by stable index."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 24, "cuda"), (1, 8, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )
        assert sorted(manager._card_runtimes) == [0, 1]

    def test_process_count_is_summed_across_cards(self) -> None:
        """The total inference process count is the sum of every card's target (1 + 1 here)."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 24, "cuda"), (1, 8, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )
        expected = sum(card.target_process_count for card in manager._card_runtimes.values())
        assert manager.max_inference_processes == expected
        assert expected == 2  # each card: 1 model + max_threads 1 -> the single-model/thread collapse to 1

    def test_each_card_has_its_own_semaphores(self) -> None:
        """The two cards must not share a semaphore, so one card's sampling cannot block the other's."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 24, "cuda"), (1, 8, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )
        card0, card1 = manager._card_runtimes[0], manager._card_runtimes[1]
        assert card0.inference_semaphore is not card1.inference_semaphore
        assert card0.vae_decode_semaphore is not card1.vae_decode_semaphore

    def test_multi_card_enables_masking_with_each_card_kind(self) -> None:
        """Driving more than one card masks every process, each to its own backend kind."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 24, "cuda"), (1, 8, "rocm")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )
        assert manager._card_runtimes[0].mask_kind == "cuda"
        assert manager._card_runtimes[1].mask_kind == "rocm"

    def test_lifecycle_spawn_plan_matches_runtimes(self) -> None:
        """The lifecycle manager's total inference-process target equals the summed per-card plan."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 24, "cuda"), (1, 8, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )
        assert manager._process_lifecycle._max_inference_processes == manager.max_inference_processes


class TestProcessCountCapIntegration:
    """The plan-time RAM/VRAM cap is applied when the worker drives more than one card, but never to one card."""

    def test_two_16gb_cards_keep_two_contexts_each(self) -> None:
        """A 2x16GB host keeps its resolved two-process-per-card plan (four total).

        Two SDXL resident contexts fit a 16GB card; the post-processing upscale peak is charged at dispatch by
        the runtime reclaim machinery, not pre-reserved in the spawn plan, so offering post-processing no longer
        halves the per-card process count. This is the ``queue_size:2`` -> four-total invariant on this hardware.
        """
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 16, "cuda"), (1, 16, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
            image_models_to_load=["model_a", "model_b"],
        )
        assert all(card.target_process_count == 2 for card in manager._card_runtimes.values())
        assert manager.max_inference_processes == 4

    def test_single_16gb_card_is_not_capped(self) -> None:
        """A single 16GB card keeps its resolved two-process plan: the cap is multi-GPU only (byte-identical)."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 16, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0,)),
            image_models_to_load=["model_a", "model_b"],
        )
        assert manager._card_runtimes[0].target_process_count == 2
        assert manager.max_inference_processes == 2


class TestCardIntakeSnapshot:
    """A card snapshot includes the card's intake state only where intake is counted per card."""

    def test_cards_with_equal_profiles_report_no_per_card_intake(self) -> None:
        """Two cards with one config keep the summed gates, so their snapshots leave the intake fields unset."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 16, "cuda"), (1, 16, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )

        cards = manager._build_card_snapshots()

        assert manager._job_popper._per_card_intake is False
        assert [card.device_index for card in cards] == [0, 1]
        assert [card.intake_counted_per_card for card in cards] == [False, False]
        assert [card.intake_gate for card in cards] == [None, None]

    def test_a_card_status_fills_the_snapshot_fields(self) -> None:
        """Each figure of a popper status is copied to the matching snapshot field."""
        status = CardIntakeStatus(
            gate="megapixelstep_wait",
            jobs=2,
            job_budget=3,
            megapixelsteps=52,
            megapixelstep_budget=15,
            pause_remaining_seconds=12.5,
        )

        card = CardSnapshot(device_index=1).model_copy(update=_card_intake_snapshot_fields(status))

        assert card.intake_counted_per_card is True
        assert card.intake_gate == "megapixelstep_wait"
        assert (card.intake_jobs, card.intake_job_budget) == (2, 3)
        assert (card.intake_megapixelsteps, card.intake_megapixelstep_budget) == (52, 15)
        assert card.intake_pause_remaining_seconds == 12.5
        assert _card_intake_snapshot_fields(None) == {}

    def test_a_stats_sample_lists_each_card_status_in_card_order(self) -> None:
        """The stats stream gets one entry per card with the gate and the figures against their budgets."""
        paused = CardIntakeStatus(
            gate="megapixelstep_wait",
            jobs=2,
            job_budget=3,
            megapixelsteps=52,
            megapixelstep_budget=15,
            pause_remaining_seconds=12.5,
        )
        feeding = dataclasses.replace(
            paused, gate=None, standby_due=True, jobs=1, megapixelsteps=10, pause_remaining_seconds=None
        )

        sample = StatsSample(card_intake=_card_intake_samples({1: paused, 0: feeding}))

        assert sample.model_dump(mode="json")["card_intake"] == [
            {
                "device_index": 0,
                "gate": None,
                "standby_due": True,
                "jobs": 1,
                "job_budget": 3,
                "megapixelsteps": 10,
                "megapixelstep_budget": 15,
            },
            {
                "device_index": 1,
                "gate": "megapixelstep_wait",
                "standby_due": False,
                "jobs": 2,
                "job_budget": 3,
                "megapixelsteps": 52,
                "megapixelstep_budget": 15,
            },
        ]

    def test_a_stats_sample_has_no_card_entries_without_per_card_intake(self) -> None:
        """A worker that sums its intake gates writes an empty list, as a single-card worker does."""
        assert _card_intake_samples({}) == []
        assert StatsSample().card_intake == []


class TestMegapixelstepBudgetScaling:
    """The megapixelstep intake budget is per card, summed across the driven cards.

    The flat per-mode values were tuned when the worker was one card; on an N-card worker the same flat
    figure pauses intake while most cards idle. Each card contributes its own effective mode's budget, and
    a single card with no overrides keeps the original figure exactly.
    """

    def test_single_card_keeps_the_flat_normal_budget(self) -> None:
        """One card, normal mode: the original 15 MPS budget, unchanged."""
        manager = make_testable_process_manager()
        assert manager._job_tracker._max_pending_megapixelsteps == 15

    def test_single_card_keeps_the_flat_high_performance_budget(self) -> None:
        """One card, high performance mode: the original 80 MPS budget, unchanged."""
        manager = make_testable_process_manager(high_performance_mode=True)
        assert manager._job_tracker._max_pending_megapixelsteps == 80

    def test_four_cards_sum_their_budgets(self) -> None:
        """Four high-performance cards hold 4 x 80 MPS, so one card's backlog cannot pause the rest."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 12, "cuda"), (1, 12, "cuda"), (2, 12, "cuda"), (3, 12, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1, 2, 3)),
            high_performance_mode=True,
        )
        assert manager._job_tracker._max_pending_megapixelsteps == 320

    def test_each_card_contributes_the_budget_of_its_own_runtime_config(self) -> None:
        """A normal and a high-performance card contribute 15 and 80 megapixelsteps from their runtime configs."""
        manager = make_testable_process_manager(
            system_resources=_system_resources((0, 24, "cuda"), (1, 16, "cuda")),
            mp_primitives=make_test_mp_primitives(device_indices=(0, 1)),
        )
        assert manager._job_tracker._max_pending_megapixelsteps == 30

        high_performance = make_mock_bridge_data(high_performance_mode=True)
        manager._card_runtimes[1] = dataclasses.replace(
            manager._card_runtimes[1],
            config=high_performance,  # pyrefly: ignore - a mock stands in for reGenBridgeData
        )
        manager.enable_performance_mode()

        assert manager._job_tracker._max_pending_megapixelsteps == 95
