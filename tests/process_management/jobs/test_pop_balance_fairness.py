"""Multi-card pop balance under persistent ties and asymmetric demand."""

from unittest.mock import AsyncMock, Mock

import pytest
from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopRequest, ImageGenerateJobPopResponse

from horde_worker_regen.process_management.jobs.job_tracker import JobTracker
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.model_availability import ModelAvailability
from tests.process_management.conftest import (
    make_job_pop_response,
    make_mock_bridge_data,
    make_mock_model_reference_record,
    make_mock_process_info,
    make_test_card_runtimes,
    make_test_model_metadata,
)
from tests.process_management.jobs.test_job_popping import _make_popper, _no_job_answer


@pytest.mark.parametrize("reverse", [False, True], ids=["empty_first", "busy_first"])
@pytest.mark.parametrize("withheld", [False, True], ids=["empty_response", "local_hold"])
async def test_equal_imbalance_leaves_turns_for_each_open_card(reverse: bool, withheld: bool) -> None:
    """One exclusive long job leaves two siblings identically underfed for every attempt."""
    models = ["long", "empty", "demand"]
    if reverse:
        models[1:] = reversed(models[1:])
    tracker = JobTracker()
    tracker.set_performance_mode_thresholds(3000, dict.fromkeys(range(3), 1000))
    await tracker.increment_jobs_completed()
    long_job = make_job_pop_response(model="long")
    await tracker.record_popped_job(long_job)
    await tracker.mark_inference_started(long_job, device_index=0)
    availability = ModelAvailability()
    availability.update(
        present={"long", "demand"} if withheld else set(models),
        currently_downloading=None,
        failed=(),
        pending=(),
        safety_present=True,
    )
    attempts: list[str] = []

    async def respond(request: ImageGenerateJobPopRequest, response_type: object) -> ImageGenerateJobPopResponse:
        (scope,) = request.models
        attempts.append(scope)
        return make_job_pop_response(model="demand") if scope == "demand" else _no_job_answer()

    popper = _make_popper(
        job_tracker=tracker,
        bridge_data=make_mock_bridge_data(image_models_to_load=models, queue_size=2, max_threads=1),
        model_metadata=make_test_model_metadata(
            {
                model: make_mock_model_reference_record(
                    model, baseline=KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1
                )
                for model in models
            }
        ),
        model_availability=availability,
        card_runtimes={
            index: make_test_card_runtimes(
                device_indices=(index,),
                config=make_mock_bridge_data(image_models_to_load=[model], queue_size=2, max_threads=1),
            )[index]
            for index, model in enumerate(models)
        },
        process_map=ProcessMap(
            {
                **{index: make_mock_process_info(index, model_name=None, device_index=index) for index in range(3)},
                10: make_mock_process_info(10, model_name=None, process_type=HordeProcessType.SAFETY, device_index=1),
            }
        ),
        horde_client_session=Mock(submit_request=AsyncMock(side_effect=respond)),
    )
    assert popper._eligible_cards_of_held_jobs() == [{0}]
    submitted = []
    for cycle in range(6):
        await popper.api_job_pop(urgent=True)
        # Simulate immediate service to keep exactly the same imbalance between pops.
        for job in tracker.jobs_pending_inference:
            if job.model == "demand":
                info = tracker.jobs_lookup[job]
                await tracker.mark_inference_started(job, device_index=models.index("demand"))
                info.state = GENERATION_STATE.ok
                await tracker.queue_for_submit(info)
                await tracker.finalize_submitted(info)
                submitted.append(cycle)
    expected = models[1:] * 3
    assert attempts == [model for model in expected if not (withheld and model == "empty")]
    assert submitted == [i for i, model in enumerate(expected) if model == "demand"]
    assert tracker.jobs_pending_inference == (long_job,)


def test_only_real_ties_advance_rotation() -> None:
    """A held card or a previously prioritized standby cannot use a sibling's imbalance turn."""
    runtimes = make_test_card_runtimes(device_indices=(0, 1, 2), config=make_mock_bridge_data())
    config = make_mock_bridge_data(gpu_pop_balance_threshold=0.5)
    popper = _make_popper(card_runtimes=runtimes, bridge_data=config, model_metadata=make_test_model_metadata({}))
    choose = popper._targeted_under_fed_card
    # Card 2 has the worse imbalance, even though the cursor would pick 1 first.
    assert choose(config, [{0}, {0, 1}], {1, 2}) == 2
    assert choose(config, [{0}], {2}) == 2
    assert choose(config, [{0}], {0}) is None
    popper._standby_prioritized.add(1)
    assert choose(config, [{0}], {1, 2}) == 2
    popper._standby_prioritized.clear()
    assert choose(config, [{0}], {1, 2}) == 1
    assert choose(config, [{0}], {1, 2}) == 2
