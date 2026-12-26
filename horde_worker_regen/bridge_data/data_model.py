"""The config model and initializers for the reGen configuration model."""

from __future__ import annotations

import os
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_model_reference.text_backend_names import TEXT_BACKENDS, validate_not_backend_prefixed
from horde_sdk.generation_parameters.alchemy.consts import KNOWN_ALCHEMY_FORMS
from horde_sdk.worker.dispatch.ai_horde.bridge_data import CombinedHordeBridgeData
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from ruamel.yaml import YAML

from horde_worker_regen.alchemy_forms import AuxiliaryFetchNeeds, configured_alchemy_forms
from horde_worker_regen.bridge_data.custom_models import (
    CustomModelDefinition,
    CustomModelPreparation,
    prepare_custom_models,
)
from horde_worker_regen.compute_mode import TextBackendAccelerator
from horde_worker_regen.consts import TOTAL_LORA_DOWNLOAD_TIMEOUT, WORKER_KNOWN_EXTRA_ALCHEMY_FORMS
from horde_worker_regen.locale_info.regen_bridge_data_fields import BRIDGE_DATA_FIELD_DESCRIPTIONS
from horde_worker_regen.process_management.models.download_scheduler import DownloadPriorityPolicy
from horde_worker_regen.process_management.scheduling.governance.whole_card import WholeCardClaimPolicy


@dataclass(frozen=True)
class ExtraSlowClamps:
    """Represents the concurrency/timeout clamps an extra-slow worker forces, each None when unchanged.

    Produced by :func:`compute_extra_slow_clamps` and applied by :func:`apply_extra_slow_clamps`. A field
    is non-None only when extra-slow mode must override the operator's value, so the apply step touches
    exactly the changed fields (and the producer logs exactly those). A typed view rather than a
    field-name->value dict, so both the global validator and the per-card resolver apply the clamps through
    attributes a type checker can follow, not string key literals.
    """

    high_performance_mode: bool | None = None
    moderate_performance_mode: bool | None = None
    queue_size: int | None = None
    max_threads: int | None = None
    preload_timeout: int | None = None


def compute_extra_slow_clamps(
    *,
    high_performance_mode: bool,
    moderate_performance_mode: bool,
    queue_size: int,
    max_threads: int,
    preload_timeout: int,
    log: bool = False,
) -> ExtraSlowClamps:
    """Return the clamps an extra-slow worker forces on the given concurrency/timeout values.

    Each returned field is None unless extra-slow mode requires changing it (so an unchanged value is never
    re-applied or re-logged). When ``log`` is True, a warning is emitted for each clamp actually applied.
    """
    high_clamp: bool | None = None
    moderate_clamp: bool | None = None
    queue_clamp: int | None = None
    threads_clamp: int | None = None
    preload_clamp: int | None = None

    if high_performance_mode:
        high_clamp = False
        if log:
            logger.warning("Extra slow worker is enabled, so high_performance_mode has been set to False.")
    if moderate_performance_mode:
        moderate_clamp = False
        if log:
            logger.warning("Extra slow worker is enabled, so moderate_performance_mode has been set to False.")
    if queue_size > 0:
        queue_clamp = 0
        if log:
            logger.warning(
                "Extra slow worker is enabled, so queue_size has been set to 0. "
                "This behavior may change in the future.",
            )
    if max_threads > 1:
        threads_clamp = 1
        if log:
            logger.warning(
                "Extra slow worker is enabled, so max_threads has been set to 1. "
                "This behavior may change in the future.",
            )
    if preload_timeout < 150:
        preload_clamp = 150
        if log:
            logger.warning(
                "Extra slow worker is enabled, so preload_timeout has been set to 150. "
                "This behavior may change in the future.",
            )

    return ExtraSlowClamps(
        high_performance_mode=high_clamp,
        moderate_performance_mode=moderate_clamp,
        queue_size=queue_clamp,
        max_threads=threads_clamp,
        preload_timeout=preload_clamp,
    )


def apply_extra_slow_clamps(config: reGenBridgeData, clamps: ExtraSlowClamps) -> None:
    """Mutate *config* in place, applying each clamp that is set (None fields are left untouched)."""
    if clamps.high_performance_mode is not None:
        config.high_performance_mode = clamps.high_performance_mode
    if clamps.moderate_performance_mode is not None:
        config.moderate_performance_mode = clamps.moderate_performance_mode
    if clamps.queue_size is not None:
        config.queue_size = clamps.queue_size
    if clamps.max_threads is not None:
        config.max_threads = clamps.max_threads
    if clamps.preload_timeout is not None:
        config.preload_timeout = clamps.preload_timeout


_DISAGGREGATION_OPTIMIZED_BUNDLE: dict[str, object] = {
    "enable_pipeline_disaggregation": True,
    "pp_overlap_margin_mb_disaggregated": 512.0,
    "component_cache_budget_mb": 12288,
}
"""The tuning bundle ``disaggregation_optimized_mode`` applies to fields the operator left at their default.

The values are the ones validated on the reference 16GB card: pipeline disaggregation on, a 512MB
post-processing overlap margin (which ran gate-clean over a multi-hour soak), and a 12288MB (~12GB) component
cache. The cache figure is deliberate: a larger budget (24576MB) measured ~23% slower sampling on that card
because multi-UNet residency competes with the sampling working set. Lanes, not extra resident UNets, are the
win, so the bundle keeps the smaller budget. Raise it only against measured host-RAM headroom, never on the
assumption that more cache is faster."""


def apply_disaggregation_optimized_mode(
    config: reGenBridgeData,
    *,
    explicitly_set_fields: Collection[str],
    log: bool = False,
) -> None:
    """Apply the disaggregation-optimized bundle to ``config``, honouring explicit operator values.

    For each bundled field, the operator's explicit value always wins: it is applied only where the field was
    left at its default (absent from ``explicitly_set_fields``). Every field is accounted for out loud when
    ``log`` is set: an application, or the reason a value was kept. The one contradiction worth a warning is an
    explicit ``enable_pipeline_disaggregation=False`` under this mode, which leaves the worker running the mode
    with disaggregation off (so nothing is disaggregated).

    Args:
        config: The config to mutate in place.
        explicitly_set_fields: The names the operator set explicitly (a snapshot of ``model_fields_set`` taken
            before any mutation), used to tell an explicit value from a left-at-default one.
        log: Whether to emit a log line for each application or kept value.
    """
    for field_name, bundle_value in _DISAGGREGATION_OPTIMIZED_BUNDLE.items():
        if field_name in explicitly_set_fields:
            current = getattr(config, field_name)
            if field_name == "enable_pipeline_disaggregation" and current is False:
                if log:
                    logger.warning(
                        "disaggregation_optimized_mode is enabled but enable_pipeline_disaggregation is "
                        "explicitly false; the explicit value wins, so no jobs will be disaggregated.",
                    )
            elif log:
                logger.info(
                    f"disaggregation_optimized_mode: keeping explicit {field_name}={current!r} instead of the "
                    f"optimized default {bundle_value!r}.",
                )
            continue
        setattr(config, field_name, bundle_value)
        if log:
            logger.info(
                f"disaggregation_optimized_mode: set {field_name}={bundle_value!r} (was left at its default).",
            )


_MAX_THROUGHPUT_MODE_BUNDLE: dict[str, object] = {
    "enabled": True,
    "ranker_enabled": True,
    "download_budget_gb": 50.0,
}
"""The ``model_pool`` sub-field bundle ``max_throughput_mode`` applies where the operator left the field default.

The preset turns the fixed model pool on with its demand ranker and a 50GB declared-size download admission
budget. It is an aggressive demand-following convenience bundle that may reduce model-swap churn when its
seats stay resident; it does not guarantee maximum throughput. Each value maps to a ``ModelPoolConfig``
sub-field rather than a top-level field, so the apply step reads the operator's explicit choices from the
nested model's own ``model_fields_set``."""


def apply_max_throughput_mode(
    config: reGenBridgeData,
    *,
    explicitly_set_pool_fields: Collection[str],
    log: bool = False,
) -> None:
    """Apply the max-throughput bundle to ``config.model_pool``, honouring explicit operator sub-field values.

    Each bundled ``model_pool`` sub-field is applied only where the operator left it at its default (absent
    from ``explicitly_set_pool_fields``); an explicit value always wins and is logged rather than silently
    dropped. The one contradiction worth a warning is an explicit ``model_pool.enabled=False`` under this
    mode, which leaves the pool off so the mode does nothing.

    Args:
        config: The config to mutate in place.
        explicitly_set_pool_fields: The ``model_pool`` sub-field names the operator set explicitly (a snapshot
            of ``config.model_pool.model_fields_set`` taken before any mutation).
        log: Whether to emit a log line for each application or kept value.
    """
    for field_name, bundle_value in _MAX_THROUGHPUT_MODE_BUNDLE.items():
        if field_name in explicitly_set_pool_fields:
            current = getattr(config.model_pool, field_name)
            if field_name == "enabled" and current is False:
                if log:
                    logger.warning(
                        "max_throughput_mode is enabled but model_pool.enabled is explicitly false; the "
                        "explicit value wins, so the fixed model pool stays off and the mode does nothing.",
                    )
            elif log:
                logger.info(
                    f"max_throughput_mode: keeping explicit model_pool.{field_name}={current!r} instead of the "
                    f"throughput default {bundle_value!r}.",
                )
            continue
        setattr(config.model_pool, field_name, bundle_value)
        if log:
            logger.info(
                f"max_throughput_mode: set model_pool.{field_name}={bundle_value!r} (was left at its default).",
            )


_STICKINESS_POOL_MIGRATION_BUNDLE: dict[str, object] = {
    "enabled": True,
    "ranker_enabled": True,
    "rotation_minutes": 30.0,
}
"""The ``model_pool`` sub-field bundle a deprecated positive ``model_stickiness`` maps onto when the pool is off.

The fixed model pool supersedes ``model_stickiness``: committing to a small, slowly-rotating resident set is
what the per-pop stickiness bias only approximated. A worker still carrying a positive ``model_stickiness`` and
no enabled pool is migrated onto a modest pool (enabled, ranker on, a 30-minute rotation) wherever it left
those pool fields at their default, so the standing-residency behaviour it wanted is delivered by the mechanism
that replaced the knob."""


_DEPRECATED_CONFIG_KEY_POINTERS: dict[str, str] = {
    "horde_model_stickiness": (
        "`model_stickiness` is deprecated: the fixed model pool (`model_pool`) replaces it by committing the "
        "worker to a small, slowly-rotating resident set instead of a per-pop bias. It is being mapped onto a "
        "modest pool for you (ranker on, a 30-minute rotation) wherever the `model_pool` fields were left at "
        "their defaults; set `model_pool` explicitly to take control, and remove `model_stickiness` to silence "
        "this notice."
    ),
    "dynamic_models": (
        "`dynamic_models` is inert in reGen and has no effect. The fixed model pool (`model_pool`) with its "
        "demand ranker is the supported way to serve a demand-following model set; see the `model_pool` section "
        "of bridgeData.yaml."
    ),
    "number_of_dynamic_models_to_load": (
        "`number_of_dynamic_models` is inert in reGen and has no effect. Use `model_pool.seats` to size the "
        "served set; see the `model_pool` section of bridgeData.yaml."
    ),
    "max_dynamic_models_to_download": (
        "`max_models_to_download` is inert in reGen and has no effect. Use `model_pool.download_budget_gb` to "
        "let the pool fetch high-demand models within a session budget; see the `model_pool` section of "
        "bridgeData.yaml."
    ),
    "comfy_smart_memory": (
        "`comfy_smart_memory` is deprecated and has no effect. VRAM residency is now decided per dispatch "
        "by the scheduler on device evidence, and inference children evict explicitly at the end of every "
        "ungranted job, so there is no worker-wide memory mode left to select. Remove the key to silence "
        "this notice; set `legacy_comfy_vram_unload: true` if you need the old flag-based regime back."
    ),
}
"""Deprecation pointers keyed by model field name, each redirecting a legacy key at what replaced it."""


_warned_deprecated_config_keys: set[str] = set()
"""Field names whose deprecation pointer has already been logged this process, so each fires at most once.

Config reloads re-validate the model on every on-disk edit, so a plain per-validation warning would repeat on
every reload. This guard keeps each pointer to a single line for the life of the process; it re-arms only on
restart."""


def _warn_deprecated_config_key_once(field_name: str) -> None:
    """Emit the deprecation pointer for ``field_name`` at most once per worker process.

    A no-op for a field with no registered pointer or one already warned this process.
    """
    if field_name in _warned_deprecated_config_keys:
        return
    pointer = _DEPRECATED_CONFIG_KEY_POINTERS.get(field_name)
    if pointer is None:
        return
    _warned_deprecated_config_keys.add(field_name)
    logger.warning(pointer)


def apply_stickiness_pool_migration(
    config: reGenBridgeData,
    *,
    explicitly_set_pool_fields: Collection[str],
    log: bool = False,
) -> None:
    """Map a deprecated positive ``model_stickiness`` onto ``config.model_pool``, honouring explicit pool values.

    Applies :data:`_STICKINESS_POOL_MIGRATION_BUNDLE` to each ``model_pool`` sub-field the operator left at its
    default (absent from ``explicitly_set_pool_fields``), so an explicit pool value always wins. A pool the
    operator explicitly disabled therefore stays disabled and the map leaves it inert. Mutates ``config`` in
    place; the caller owns the one-time deprecation pointer and the guard on stickiness being positive with the
    pool off.

    Args:
        config: The config to mutate in place.
        explicitly_set_pool_fields: The ``model_pool`` sub-field names the operator set explicitly (a snapshot
            of ``config.model_pool.model_fields_set`` taken before any mutation).
        log: Whether to emit a log line for each mapped sub-field.
    """
    for field_name, bundle_value in _STICKINESS_POOL_MIGRATION_BUNDLE.items():
        if field_name in explicitly_set_pool_fields:
            continue
        setattr(config.model_pool, field_name, bundle_value)
        if log:
            logger.info(
                f"model_stickiness migration: set model_pool.{field_name}={bundle_value!r} (was left at its default).",
            )


def compute_performance_timeout(
    *,
    high_performance_mode: bool,
    moderate_performance_mode: bool,
    default_timeout: int,
    current_timeout: int,
    log: bool = False,
) -> int:
    """Compute process_timeout based on the active performance mode.

    Returns:
        The adjusted process timeout value.
    """
    if high_performance_mode:
        adjusted = default_timeout // 3
        if log:
            msg = f"High performance mode: process_timeout set to {adjusted} (1/3 of default)."
            if current_timeout == default_timeout:
                logger.debug(msg)
            else:
                logger.warning(msg)
        return adjusted

    if moderate_performance_mode:
        adjusted = default_timeout // 2
        if log:
            msg = f"Moderate performance mode: process_timeout set to {adjusted} (1/2 of default)."
            if current_timeout == default_timeout:
                logger.debug(msg)
            else:
                logger.warning(msg)
        return adjusted

    return current_timeout


def cap_queue_size(*, max_threads: int, queue_size: int, log: bool = False) -> int:
    """Cap queue_size to 3 when max_threads >= 2.

    Returns:
        The (possibly capped) queue_size.
    """
    if max_threads >= 2 and queue_size > 3:
        if log:
            logger.warning("queue_size has been set to 3 because max_threads is >= 2.")
        return 3
    return queue_size


TEXT_GENERATION_TOKENS_PER_SECOND_FLOOR = 2.0
"""Tokens per second a text backend is assumed to manage at worst, for deriving a generation deadline.

Two tokens a second is far below what any machine an operator would run a scribe on produces; it is a
floor for the slowest case (a large quantised model on a small card, sharing the box with image
inference), because a deadline that is too generous only delays a fault while one that is too tight
faults work the backend would have finished.
"""

TEXT_GENERATION_TIMEOUT_OVERHEAD_SECONDS = 10.0
"""Fixed seconds added to a derived text-generation deadline for prompt processing and request overhead.

Independent of the token count: the backend has to read and tokenise the prompt and answer the HTTP
request whatever length it is asked to generate.
"""


def derive_text_generation_timeout_seconds(max_length: int) -> float:
    """Return the per-generation deadline implied by a generation-length cap.

    The generated token count is the only thing known about a text job's cost ahead of running it, so
    the deadline is that cap divided by a deliberately slow tokens-per-second floor
    (:data:`TEXT_GENERATION_TOKENS_PER_SECOND_FLOOR`) plus a fixed overhead
    (:data:`TEXT_GENERATION_TIMEOUT_OVERHEAD_SECONDS`). At those values this is ``max_length / 2 + 10``,
    the convention the legacy scribe bridge used, preserved so an operator moving over sees the same
    patience they had before.

    Args:
        max_length: The largest number of tokens one generation may produce.

    Returns:
        The deadline in seconds.
    """
    return (max_length / TEXT_GENERATION_TOKENS_PER_SECOND_FLOOR) + TEXT_GENERATION_TIMEOUT_OVERHEAD_SECONDS


def _warn_lease_without_residency(
    *,
    gpu_sampling_lease_enabled: bool,
    unload_models_from_vram_often: bool,
    log: bool = False,
) -> bool:
    """Detect (and optionally warn about) enabling the GPU sampling lease without model residency.

    The lease brackets the diffusion model's RAM->VRAM load together with the denoise loop so a spare
    process can stage its next pipeline while another samples. With ``unload_models_from_vram_often`` the
    model is fully evicted between jobs, so there is no staged residency to overlap and the lease serializes
    the reload behind sampling instead, which is usually a throughput loss rather than a gain.

    Returns:
        True if the lease is enabled in a non-resident (counterproductive) configuration.
    """
    if not gpu_sampling_lease_enabled:
        return False
    non_resident = unload_models_from_vram_often
    if non_resident and log:
        logger.warning(
            "gpu_sampling_lease_enabled is set with unload_models_from_vram_often=true, which fully evicts "
            "the model between jobs. The lease brackets the model's RAM->VRAM load as well as the denoise "
            "loop, so without residency it serializes reloads behind sampling and typically reduces throughput.",
        )
    return non_resident


def _warn_lease_slots_above_threads(
    *,
    gpu_sampling_lease_enabled: bool,
    gpu_sampling_lease_slots: int | None,
    max_threads: int,
    log: bool = False,
) -> bool:
    """Detect (and optionally warn about) more denoise slots than the worker admits jobs.

    ``max_threads`` is the job-admission gate, so a denoise slot beyond it never has a job to run. The
    runtime clamps the slot count to ``max_threads``; the warning tells the operator which value is in
    force.

    Returns:
        True if an explicit slot count sits above the concurrency cap.
    """
    if not gpu_sampling_lease_enabled or gpu_sampling_lease_slots is None:
        return False
    above = gpu_sampling_lease_slots > max_threads
    if above and log:
        logger.warning(
            f"gpu_sampling_lease_slots={gpu_sampling_lease_slots} is above max_threads={max_threads}; "
            f"{max_threads} slots are used because the lease cannot sample more jobs than the worker admits. "
            "Raise max_threads to run more concurrent denoise loops.",
        )
    return above


def _warn_lease_slots_below_threads(
    *,
    gpu_sampling_lease_enabled: bool,
    gpu_sampling_lease_slots: int | None,
    max_threads: int,
    log: bool = False,
) -> bool:
    """Detect (and optionally warn about) pinning fewer denoise slots than the concurrency cap.

    With the lease enabled the slot count is the active-denoise gate, so an explicit value below
    ``max_threads`` samples fewer jobs at once than the worker admits. That is the correct trade only
    where concurrent denoise loops cannot truly parallelize (no CUDA MPS, e.g. Windows WDDM), where it
    overlaps the next job's staging behind the current denoise without paying for time-sliced sampling;
    elsewhere it leaves requested concurrency unused. The default (``None``) tracks ``max_threads`` and
    never trips this.

    Returns:
        True if an explicit slot count sits below the concurrency cap.
    """
    if not gpu_sampling_lease_enabled or gpu_sampling_lease_slots is None:
        return False
    below = gpu_sampling_lease_slots < max_threads
    if below and log:
        logger.warning(
            f"gpu_sampling_lease_slots={gpu_sampling_lease_slots} is below max_threads={max_threads}, so the "
            "lease will sample fewer jobs at once than the worker runs concurrently. Leave it unset to track "
            "max_threads; an explicit lower value only helps where concurrent denoise loops time-slice rather "
            "than parallelize (no CUDA MPS, e.g. Windows WDDM).",
        )
    return below


class GpuOverride(BaseModel):
    """A per-card delta over the global config: every field optional, ``None`` meaning inherit.

    Lives on :attr:`reGenBridgeData.gpu_overrides`, keyed by stable (PCI-bus) device index. Only the fields
    meaningful to gate per card are present (concurrency, the served model set, feature flags, and the VRAM
    budget). ``extra="forbid"`` makes a typo, or an attempt to override a global-only field (e.g. ``api_key``),
    a validation error. Without it the key would be ignored. Constraints mirror the corresponding fields
    on :class:`reGenBridgeData`. The orchestrator resolves these into a per-card :class:`reGenBridgeData`
    via :func:`horde_worker_regen.bridge_data.gpu_config.resolve_effective_gpu_config`.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # -- Concurrency --
    max_threads: int | None = Field(default=None, ge=1, le=16)
    queue_size: int | None = Field(default=None, ge=0, le=4)
    high_performance_mode: bool | None = None
    moderate_performance_mode: bool | None = None
    extra_slow_worker: bool | None = None
    preload_timeout: int | None = Field(default=None, ge=15)

    # -- Models & baselines --
    image_models_to_load: list[str] | None = Field(default=None, alias="models_to_load")
    image_models_to_skip: list[str] | None = Field(default=None, alias="models_to_skip")
    dynamic_models: bool | None = None

    # -- Feature flags --
    allow_lora: bool | None = None
    allow_controlnet: bool | None = None
    allow_sdxl_controlnet: bool | None = None
    allow_post_processing: bool | None = None
    allow_inpainting: bool | None = Field(default=None, alias="allow_painting")
    allow_img2img: bool | None = None
    nsfw: bool | None = None
    max_power: int | None = Field(default=None, ge=1, le=512)
    max_batch: int | None = Field(default=None, ge=1, le=20)

    # -- Safety --
    safety_on_gpu: bool | None = None
    """Whether this card may host the on-GPU safety process. Setting it does not place safety here.

    Safety is a single process occupying one card, so the worker places it on a card that permits it (the one
    with the most measured headroom) and runs it off-GPU when no card does."""

    # -- VRAM / memory budget --
    enable_vram_budget: bool | None = None
    vram_reserve_mb: int | None = Field(default=None, ge=0)
    vram_to_leave_free: str | None = Field(default=None, pattern=r"^\d+%$|^\d+$")
    """Accepted so older configs still load. Nothing in the worker reads it, so it has no effect."""
    whole_card_exclusive_residency: bool | None = None
    vram_admission_noise_mb: int | None = Field(default=None, ge=0)
    measured_load_probe_seconds: int | None = Field(default=None, ge=0, le=600)
    starved_head_lane_reclaim: bool | None = None
    starved_head_utilities_pause: bool | None = None
    whole_card_models: list[str] | None = None


class PinnedModelEntry(BaseModel):
    """A model the operator pins into the fixed model pool, with a persistent seating bias.

    The affinity is a bias. It orders which pins claim seats first (highest first) and makes a pinned model
    harder to rotate out. A sufficiently stronger candidate can still take the seat, and the pin can re-seat
    later. 1.0 is the strongest bias; values approach (but never reach) 0 for a pin the
    pool should hold only when nothing else wants the seat.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    """The model name to pin, as it appears in the served model reference."""

    affinity: float = Field(default=1.0, gt=0.0, le=1.0)
    """The persistent seating bias in the half-open range (0, 1]; higher is stickier. Defaults to 1.0."""


class ModelPoolConfig(BaseModel):
    """Operator configuration for the fixed model pool: a bounded set of persistently-served model seats.

    The pool commits the worker to serving a small, slowly-rotating set of models so the horde returns work
    the card can run without a per-job model swap. Seats fill first from ``pinned`` (in affinity order) and
    then, when ``ranker_enabled``, from a demand ranker. A free (non-pool) advertising lane still reaches cold
    and rare-model demand alongside the pool, so pinning a model biases what the worker holds without hiding
    everything else. All timing knobs are operator-facing minutes.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    """Whether the fixed model pool is active. Off by default, leaving model selection unchanged."""

    seats: int = Field(default=0, ge=0, le=64)
    """How many pool seats to hold. 0 (the default) means auto: one seat per inference process, resolved at
    wiring time from the running concurrency."""

    pinned: list[PinnedModelEntry] = Field(default_factory=list)
    """Models the operator pins into seats, each with a persistent affinity bias. Empty by default."""

    ranker_enabled: bool = True
    """Whether the demand ranker may fill seats the pins do not claim. On by default."""

    rotation_minutes: float = Field(default=60.0, gt=0.0)
    """How long a seat serves before it becomes eligible for a timed re-contest against a stronger candidate.
    A pin's affinity extends its rotation window on top of this base."""

    min_dwell_minutes: float = Field(default=10.0, ge=0.0)
    """The minimum time a freshly-seated model is held before any demotion or rotation may unseat it."""

    rescue_enabled: bool = False
    """Whether a starved, high-wait model may briefly claim the weakest ranker seat. Off by default."""

    rescue_eta_seconds: float = Field(default=10000.0, gt=0.0)
    """The requester wait (in seconds) at or above which a model counts as starved enough to warrant a rescue
    seat. Only consulted when ``rescue_enabled``."""

    rescue_window_minutes: float = Field(default=15.0, gt=0.0)
    """How long a rescued model holds its borrowed seat before it is released back to the ranker. Only
    consulted when ``rescue_enabled``."""

    demand_poll_seconds: float = Field(default=90.0, ge=60.0)
    """How often the pool refreshes its demand ranking. The minimum is 60 seconds, to limit load on the
    horde's demand endpoint."""

    download_budget_gb: float = Field(default=0.0, ge=0.0)
    """Session admission budget for pool-initiated model downloads, in declared-size gigabytes.

    A request is charged its reference-declared total size when it starts. The charge is not measured disk
    occupancy or transferred bandwidth and is not refunded after failure. 0 (the default) prevents the ranker
    from initiating a download, so ranker-selected seats only use models already on disk.
    """


class reGenBridgeData(CombinedHordeBridgeData):
    """The config model for reGen. Extra fields added here are specific to this worker implementation.

    See `CombinedHordeBridgeData` from the SDK for more information.
    """

    _loaded_from_env_vars: bool = False
    _custom_model_records: dict[str, ImageGenerationModelRecord] = PrivateAttr(default_factory=dict)
    _custom_model_issue_summaries: tuple[str, ...] = PrivateAttr(default=())
    _custom_model_registry_path: Path | None = PrivateAttr(default=None)
    _custom_model_configured_count: int = PrivateAttr(default=0)
    _models_to_load_configured: bool = PrivateAttr(default=True)
    # Keep the operator's literal overrides intact when a reference or disk pass rejects some names.
    _excluded_override_models: frozenset[str] = PrivateAttr(default_factory=frozenset)

    gpu_device_indices: list[int] | None = Field(default=None)
    """Which accelerator indices (stable PCI-bus order) this one worker drives.

    ``None`` (the default) auto-detects and uses *every* accelerator-kind device on the machine under a
    single horde identity. Set an explicit list (e.g. ``[0]`` or ``[0, 2]``) to opt a multi-GPU box out of
    driving all cards, or to pin which cards this worker owns. Indices key into :attr:`gpu_overrides` and
    are resolved against ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` so they map to fixed physical slots across reboots.
    A single-GPU box can ignore this entirely.
    """

    gpu_overrides: dict[int, GpuOverride] = Field(default_factory=dict)
    """Optional per-card config deltas, keyed by stable (PCI-bus) device index.

    Each value overrides only the fields it sets (everything else inherits the global config), letting a
    heterogeneous box give each card its own concurrency, served models, feature flags, and VRAM budget
    without standing up separate worker instances. A device with no entry here inherits the global config
    wholesale, so the single-GPU and homogeneous cases need no entries at all.
    """

    standby_job_when_busy: bool = True
    """Whether a busy card may request one more job shortly before a running job finishes.

    While every inference process of a card runs a job and the card does not have a job waiting, the worker
    requests one more job from the horde when the job closest to finishing is expected to end within a pop
    request's round trip plus the pop interval. The card then starts its next job when the process frees, with
    the request already made. Set to False to request the next job only after a process is free.
    """

    gpu_pop_balance_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    """Local-queue imbalance fraction that prioritizes the next pop for one under-fed card.

    Heterogeneous cards always rotate complete card-scoped offers because independent capability unions can
    describe jobs no card serves. When at least this fraction of held/in-flight work is unservable by one
    card, that card is selected ahead of the normal rotation. Equivalent cards may share one combined offer.
    0 prioritizes any observed imbalance; 1 disables imbalance prioritization. No effect on a single-GPU worker.
    """

    disable_terminal_ui: bool = Field(
        default=True,
    )

    safety_on_gpu: bool = Field(
        default=False,
    )
    """If true, the safety model will be run on the GPU."""

    dedicated_post_processing: Literal["auto", "on", "off"] = Field(
        default="auto",
    )
    """Whether to run a dedicated post-processing process.

    The dedicated process keeps the post-processing models (upscalers, face-fixers) resident and runs
    every post-processing phase there, converting the transient per-job post-processing VRAM spike into
    one fixed, budgetable footprint.

    - "auto": run the lane whenever any of its work is served (post-processing allowed, or an
      alchemist worker whose graph forms run on the lane).
    - "on": always run the lane.
    - "off": do not run the lane; the worker will not offer post-processing at all.
    """

    @property
    def post_processing_lane_enabled(self) -> bool:
        """Whether the dedicated post-processing lane should be running.

        The lane is the only place post-processing and graph alchemy forms (upscale/facefix) run;
        "off" therefore also implies the worker does not offer post-processing.
        "auto" ties the lane to whether any of its work is served: embedded job post-processing
        (``allow_post_processing``) or graph alchemy forms (``alchemist``).
        """
        if self.dedicated_post_processing == "off":
            return False
        if self.dedicated_post_processing == "on":
            return True
        return bool(self.allow_post_processing) or bool(self.alchemist)

    @property
    def post_processing_lane_available(self) -> bool:
        """Whether a post-processing lane exists for this configuration.

        Pipeline disaggregation forces the lane on regardless of ``dedicated_post_processing``: a
        disaggregated job's requested post-processing has nowhere else to run.
        """
        return self.post_processing_lane_enabled or self.enable_pipeline_disaggregation

    @property
    def auxiliary_fetch_needs(self) -> AuxiliaryFetchNeeds:
        """Which auxiliary model groups this configuration needs the download process to fetch.

        Upscalers and face fixers are needed when embedded post-processing is allowed or an alchemist
        offers the post-processing forms, and only if a lane exists to run them. Background removal has the
        same triggers but runs on the image-utilities lane, so it follows that lane's switch instead.
        Caption needs BLIP whenever an alchemist has opted into the caption form.
        """
        forms = configured_alchemy_forms(self.forms) if self.alchemist else frozenset()
        post_processing_served = bool(self.allow_post_processing) or KNOWN_ALCHEMY_FORMS.post_process in forms
        return AuxiliaryFetchNeeds(
            post_processing=post_processing_served and self.post_processing_lane_available,
            strip_background=post_processing_served and self.enable_image_utilities,
            caption=self.alchemy_caption_enabled and KNOWN_ALCHEMY_FORMS.caption in forms,
        )

    _yaml_loader: YAML | None = None

    cycle_process_on_model_change: bool = Field(
        default=False,
    )
    """If true, an inference process holding one model is replaced when it has to load a different model.

    The process is ended and a new one started in its place, which returns all of its RAM and VRAM to the
    system. Every model switch then waits for a process to start, which causes substantial delays.
    """

    CIVIT_API_TOKEN: str | None = Field(
        default=None,
        alias="civitai_api_token",
    )
    """The API token for CivitAI, used for downloading LoRas and login-required models."""

    min_lora_disk_free_gb: float = Field(default=1.0, ge=0.0)
    """Keep at least this many gigabytes free on the LoRA cache volume.

    The ad-hoc LoRA cache is downloaded on demand and bounded by ``max_lora_cache_size``, but a
    mis-set budget or a volume shared with other data can still drive it toward a full disk (where
    every weight write fails with ENOSPC). Below this free-space floor the worker shrinks the
    effective cache to fit and evicts least-recently-used ad-hoc LoRAs to make room; if even that
    cannot clear the floor it stops offering LoRAs (see ``effective_allow_lora``). Set to 0 to
    disable the floor. Propagated to the LoRA manager as ``AIWORKER_LORA_MIN_DISK_FREE_MB``."""

    unload_models_from_vram_often: bool = Field(default=True)
    """If true, models will be unloaded from VRAM more often."""

    process_timeout: int = Field(default=300)
    """The maximum amount of time to allow a job to run before it is killed"""

    post_process_timeout: int = Field(default=120, ge=15)
    """The maximum time (seconds) for post-processing (upscaling, face-fixing) before the job is killed."""

    download_timeout: int = Field(default=TOTAL_LORA_DOWNLOAD_TIMEOUT + 1)
    """How long a popped job waits for its LoRAs and textual inversions to download, in seconds.

    A transfer still moving when the wait expires gets up to two more waits of this length. After that the
    job is dispatched without the files that did not arrive. The job is not faulted, no process is killed,
    and the download continues for later jobs. The wait also ends once 35% of the job's horde time limit
    has passed."""

    download_rate_limit_kbps: int | None = Field(default=None, ge=0)
    """Cap background model downloads to this many KB/s (None or 0 means unlimited).

    Applied by the background download process and honored on config reload. Approximate: enforced at
    16MB-chunk granularity, so very low limits are coarse. With parallel downloads the cap is the
    aggregate: it is divided across the downloads in flight."""
    download_max_parallel_downloads: int = Field(default=4, ge=1)
    """How many model downloads may run at once across all source hosts (1 = fully sequential).

    Downloads are parallelized across distinct hosts (e.g. civitai.com / huggingface.co), so a fresh
    install fetches generation, clip/blip, controlnet and post-processing models concurrently rather than
    one at a time. Honored at startup and on config reload."""
    download_per_host_concurrency: int = Field(default=1, ge=1)
    """How many downloads to the *same* host may run at once (default 1 = one connection per host).

    Raise above 1 to also allow several concurrent downloads from a single host; left at 1, a host is
    never hit by more than one download at a time. Honored at startup and on config reload."""
    download_connections_per_file: int = Field(default=4, ge=1)
    """How many concurrent connections to use for a single large model file (default 4; 1 = single stream).

    A single TCP stream to a CDN is often window/RTT-limited well below the link, so a large checkpoint is
    fetched over this many ranged connections at once to raise its download rate. Only large files on
    range-capable hosts are segmented; small files and servers that ignore Range fall back to one stream.
    Honored at startup and on config reload.

    TRADE-OFF: a segmented (multi-connection) download CANNOT be resumed. If it is interrupted (worker
    restart, network drop, crash), the partial file is discarded and the whole file is re-fetched from the
    start on the next attempt. Only ``1`` keeps the resumable single-stream behaviour, where an interrupted
    download continues from where it left off. Set this to ``1`` on a slow or unreliable connection where
    re-fetching a large checkpoint from scratch is worse than a lower steady-state rate."""
    download_priority_policy: DownloadPriorityPolicy = Field(default=DownloadPriorityPolicy.SERVE_FIRST)
    """How queued model downloads are ordered.

    ``serve_first`` (the default) fetches what the worker needs to start serving before anything else: the
    safety models, then the first configured image model on its own, and only then the remaining image
    models, feature models (ControlNet, post-processing, background removal, caption) and the default LoRAs,
    in that order of preference. ``parallel`` is first come, first served under the concurrency limits
    alone. Honoured at startup, on config reload, and switchable live from the Downloads tab; transfers
    already in flight finish either way."""
    downloads_paused: bool = Field(default=False)
    """If true, background model downloads are held (the current chunk loop blocks) until resumed.

    Honored on config reload and overridable live from the TUI; the worker keeps serving models that
    are already on disk while downloads are paused."""

    extra_model_directories: list[str] = Field(default_factory=list)
    """Additional model weights-root directories to search for already-downloaded files.

    Each entry is a directory laid out like the primary model folder (containing ``compvis``, ``lora``,
    etc.); presence checks search the primary root and then these, so model files can be spread across
    disks. New downloads always target the primary root. Also settable via the
    ``AIWORKER_EXTRA_MODEL_DIRECTORIES`` environment variable (``os.pathsep``-separated)."""

    preload_timeout: int = Field(default=150, ge=15)
    """The maximum amount of time to allow a model to load before it is killed"""
    inference_step_timeout: int = Field(default=20, ge=15, le=60)
    """The maximum wall-clock time a single sampling step may make no progress before the slot is killed
    as hung. Kept short so a true hang is caught quickly, but not so short that a momentarily slow step
    on a busy device is mistaken for one."""
    inference_first_step_timeout: int = Field(default=90, ge=15, le=600)
    """The grace for a job's *first* sampling step, which also covers the cold work that precedes it.

    Before the first step a slot may be streaming a large combined checkpoint's components through VRAM
    (loading and running the text encoder, then loading the diffusion weights) and doing the initial
    prompt encode, none of which emit a step. That one-time work is legitimately far longer than a
    steady-state step, so the pre-first-step window uses this generous timeout and only falls back to the
    tighter ``inference_step_timeout`` once sampling progress has been observed. The watchdog floors the
    effective first-step grace at ``inference_step_timeout``, so a value below it has no effect."""
    inference_stuck_step_repeat_limit: int = Field(default=20, ge=3, le=100)
    """How many times a slot may report the *same* sampling step without advancing before it is reaped.

    Guards a wedge the time-based ``inference_step_timeout`` cannot see: when the underlying ComfyUI
    generation loops on a single step, the child keeps receiving identical progress callbacks and keeps
    emitting heartbeats, so the slot never goes silent and the hang watchdog never fires. It would
    otherwise sit in ``INFERENCE_STARTING`` indefinitely, holding VRAM and a queue slot. This limit
    governs repeats reported *below* the final step, where a fixed schedule has no reason to revisit a
    step it has already done.

    Repeats at the final step are different and are judged against a wider ceiling the worker derives
    itself (twice the job's step count): an adaptive solver chooses its own iteration count, routinely
    runs past the nominal schedule, and has its reported position clamped at the total, so a healthy job
    of that kind reports its last step many times over while doing real work. Lower this for faster
    recovery from a mid-run repeat loop, raise it if a legitimate pipeline on your hardware re-reports an
    earlier step several times before advancing."""
    contended_step_timeout: int = Field(default=120, ge=15, le=600)
    """Per-step hang timeout (seconds) for a slot doing legitimate but heartbeat-silent heavy work.

    The flat ``inference_step_timeout`` suits a light job on an uncontended device. On a multi-process
    worker two healthy cases legitimately exceed it with no step heartbeat: a single sampling step
    stretched by co-residence contention, and a feature phase that emits no sampling step for its
    duration (the hires-fix second pass, VAE decode, post-processing setup, a ControlNet graph). Neither
    is a hang. The watchdog widens the per-step grace up to this value (floored at
    ``inference_step_timeout``) when there is positive evidence of such work: a non-step pipeline phase is
    running, the slot has been graded contention-slowed, or the job's features (ControlNet, hires-fix,
    batching, large resolution) make it heavy; otherwise the grace scales with the job's expected sampling
    time. A genuinely wedged slot is still reaped once it has been continuously silent past this bound, so
    raise it if heavy/contended jobs are still being false-killed and lower it for faster hang recovery."""

    max_inference_attempts: int = Field(default=2, ge=1, le=5)
    """How many times a single job may be dispatched to inference before it is reported faulted.

    1 disables retry (one shot, then fault: the pre-resiliency behaviour). The default of 2 grants one
    bounded retry, so a job whose slot crashed, hung, or failed to receive its dispatch is requeued for a
    fresh attempt rather than faulted outright. A resource (out-of-memory) failure spends its retry in a
    degraded, isolated dispatch. Once attempts are exhausted the job is reported faulted with diagnostics."""

    minutes_allowed_without_jobs: int = Field(default=0, ge=0, lt=60 * 60)
    """After this many minutes of accumulated idle time in a session, log a low-demand advisory.

    This is purely an advisory threshold: the worker never exits or shuts down when idle, it simply
    notes that it has spent a while without jobs (usually low demand) and suggests offering more models
    or raising max_power. 0 (the default) disables the advisory, which suits a worker deliberately left
    running to wait for demand. Consumed only by the status reporter.
    """

    horde_model_stickiness: float = Field(default=0.0, le=1.0, ge=0.0, alias="model_stickiness")
    """Deprecated per-pop bias toward the currently-loaded models, superseded by ``model_pool``.

    A percent chance (expressed as a decimal between 0 and 1) that the currently loaded models will be favored
    when popping a job. The fixed model pool delivers the same standing-residency intent as a committed seat set
    rather than a per-pop gamble, so a positive value here with the pool off is migrated onto a modest pool (see
    :func:`apply_stickiness_pool_migration`); with the pool enabled this field is ignored entirely.
    """

    high_performance_mode: bool = Field(default=False)
    """If you have a 4090 or better, set this to true to enable high performance mode."""

    moderate_performance_mode: bool = Field(default=False)
    """If you have a 3080 or better, set this to true to enable moderate performance mode."""

    very_fast_disk_mode: bool = Field(default=False)
    """If you have a very fast disk, set this to true to concurrently load more models at a time from disk."""

    gpu_sampling_lease_enabled: bool = Field(default=False)
    """Coordinate the GPU denoising loop across inference processes with a shared lease.

    When true, at most `gpu_sampling_lease_slots` inference processes run the denoising loop at
    once; any extra processes stage their next pipeline (model load, prompt encode) concurrently,
    so when a sampling process finishes the next starts immediately, keeping the GPU busy
    between jobs instead of idling during per-job warm-up. Trades extra resident memory (each
    process keeps its model staged) for higher GPU utilization, and is counterproductive with
    `unload_models_from_vram_often: true`: the lease brackets the diffusion model's RAM->VRAM load
    as well as the denoise loop, so when the model is fully evicted between jobs it serializes the
    reload behind sampling rather than overlapping it."""

    gpu_sampling_lease_slots: int | None = Field(default=None, ge=1)
    """Maximum inference processes allowed to denoise at once when `gpu_sampling_lease_enabled` is true.

    Leave unset to use `max_threads`. An explicit value is capped at `max_threads`, since the worker
    cannot sample more jobs than it admits. The supervisor and resource governor can lower the live
    concurrency cap further.

    Set 1 to serialize denoising while other processes load and encode their next job. On hardware
    without CUDA MPS, such as Windows WDDM, concurrent denoise loops time-slice the GPU. A value below
    `max_threads` can improve throughput there by overlapping preparation with sampling. Higher values
    permit more concurrent denoise loops, up to `max_threads`.

    This field has no effect unless `gpu_sampling_lease_enabled` is true."""

    gpu_sampling_lease_tail_overlap: bool = Field(default=True)
    """Admit the next job's sampling window during the current one's tail so the GPU never idles between
    sampling windows. Only meaningful when `gpu_sampling_lease_enabled` is true.

    The lease brackets each job's diffusion-model VRAM load and its denoise loop, so at one slot the
    incoming job's VRAM load serializes behind the outgoing job's denoise and the GPU idles through the
    handoff. With tail overlap the lease carries one extra permit the parent holds, so processes still see
    exactly `gpu_sampling_lease_slots` denoise slots in steady state. When the outgoing sampler nears the end
    of its denoise loop and a staged sibling is primed and waiting, and the card measurably has room with the
    driver not demand-paging, the parent hands the extra permit over for one handoff window: the sibling
    begins sampling while the outgoing job finishes, then the parent takes the permit back once the outgoing
    sampler leaves its loop. Leave enabled to keep the GPU busy across job boundaries; disable to restore the
    strict per-slot denoise gate with no handoff overlap."""

    gpu_sampling_lease_two_phase: bool = Field(default=True)
    """Clear each job in two steps: upload its diffusion weights while another job samples, then start its
    denoise once the room for its activation is free. Only meaningful when `gpu_sampling_lease_enabled` is true.

    The single clearance prices a job's whole sampling peak, weights and activation together, so where two peaks
    do not fit the card the next job waits for the running one to end and then uploads its weights with the GPU
    idle. With two-phase clearance the parent grants the waiting job's weight upload as soon as the weights alone
    fit beside the running job's measured peak, and grants the denoise priced at the activation. A card where the
    weights do not fit is cleared once, as before. While this is on the tail-overlap handoff does not run."""

    capture_kudos_training_data: bool = Field(default=False)

    kudos_training_data_file: str | None = Field(default=None)

    exit_on_unhandled_faults: bool = Field(default=False)
    """If true, the worker will exit if an unhandled fault occurs instead of attempting to recover."""

    purge_loras_on_download: bool = Field(default=False)

    remove_maintenance_on_init: bool = Field(default=False)

    load_large_models: bool = Field(default=False)

    only_models_on_disk: bool = Field(default=False)
    """If true, the worker only offers models whose files are already on disk.

    Any model the load rules resolve to (a literal name or a meta command like ``top 5``) that is not
    already present is dropped from ``image_models_to_load`` rather than downloaded. Lets an operator
    pin the served set to what they have without curating an explicit list, and guarantees a config
    change never kicks off a large download.
    """

    custom_models: list[CustomModelDefinition] = Field(
        default_factory=list,
    )

    limited_console_messages: bool = Field(default=False)
    """If true, the worker will only log for submit and the status message.

    Set stats_output_frequency (in seconds) for control over the status message.
    """

    log_purge_max_age_days: float = Field(default=30.0, ge=0.0)
    """Delete on-disk worker logs older than this many days at startup (0 disables the age-out).

    The worker's ``logs/`` directory accumulates rotated, zipped ``bridge*.log`` and ``trace*.log``
    archives plus one-per-run ``stdout``/``stderr``, startup-crash, console-redirect and ``faulthandler``
    files. The loguru sinks bound the *count* of each rotated family, but nothing ages files out or bounds
    the directory as a whole, so a long-lived install grows it without limit. At startup the worker deletes
    any log file last modified more than this many days ago. Generous by default so recent history stays
    available for investigating an incident; set 0 to keep logs until only ``log_purge_max_total_gb`` trims
    them."""

    log_purge_max_total_gb: float = Field(default=5.0, ge=0.0)
    """Cap the total size of the ``logs/`` directory in gigabytes (0 disables the size cap).

    After the age-out (``log_purge_max_age_days``), if the directory still exceeds this many gigabytes the
    worker deletes the oldest log files first until it fits, so a burst of churn cannot fill the disk
    between age-outs. The currently active sinks are the newest files and are trimmed last. Set 0 to rely
    only on the age-out."""

    stats_export_enabled: bool = Field(default=False)
    """If true, the worker exports structured per-session stats JSONL for every run without a manual toggle.

    The worker can write a machine-readable ``stats-v*.jsonl`` stream (session boundaries, per-job records,
    periodic samples, and resource/decision events) under ``.horde_worker_regen/stats`` for offline
    analysis. That export is normally opt-in per session from the dashboard; set this true to have it
    enabled automatically on every start. Off by default so upgrading never begins writing extra files
    unprompted. The dashboard toggle still works and overrides this for the running session."""

    stats_purge_max_age_days: float = Field(default=30.0, ge=0.0)
    """Delete exported stats files older than this many days at startup (0 disables the age-out).

    Mirrors ``log_purge_max_age_days`` for the ``.horde_worker_regen/stats`` directory: at startup the
    worker deletes any recognized ``stats-v*.jsonl``/``.jsonl.gz`` file last modified more than this many
    days ago. Only files the exporter itself writes are ever eligible; anything else in the directory is
    left untouched. Set 0 to keep stats until only ``stats_purge_max_total_gb`` trims them."""

    stats_purge_max_total_gb: float = Field(default=5.0, ge=0.0)
    """Cap the total size of the ``.horde_worker_regen/stats`` directory in gigabytes (0 disables the cap).

    After the age-out (``stats_purge_max_age_days``), if the directory still exceeds this many gigabytes the
    worker deletes the oldest recognized stats files first until it fits. The active session file is the
    newest and is trimmed last. Set 0 to rely only on the age-out."""

    stats_autozip_enabled: bool = Field(default=True)
    """If true, compress inactive exported stats files to ``.jsonl.gz`` at startup before purging.

    At startup the worker gzip-compresses every retained ``stats-v*.jsonl`` except the newest (the file it
    is about to write to), so prior-session exports occupy far less disk before the age-out and size-cap
    run over them. Only recognized stats files are touched, via an atomic temp-then-replace compression."""

    dashboard_web_host: str = Field(default="127.0.0.1")
    """Address the browser dashboard's web server binds, when it is launched without ``--host``.

    Read by the dashboard launcher (``horde-worker-web``), never by the worker itself; it lives here so
    the address survives between launches and is editable from the config editor. Loopback keeps the
    dashboard reachable only from this machine. Any other address (``0.0.0.0`` binds every interface)
    serves an **unauthenticated** dashboard to anyone who can route to the port: they can start and stop
    the worker, edit this configuration, and read the worker's logs. The launcher withholds the secret
    fields from the config editor in that case and prints what that does not cover."""

    dashboard_web_port: int = Field(default=8000, ge=1, le=65535)
    """Port the browser dashboard's web server binds, when it is launched without ``--port``.

    Read by the dashboard launcher rather than the worker, as with ``dashboard_web_host``."""

    dreamer: bool = Field(default=True)
    """If true, this worker pops and processes image-generation jobs (the dreamer role).

    Defaults on, so a plain worker is a dreamer. Set it false to deliberately deselect image generation
    on a GPU box while keeping another role. The three roles are independent switches, each adding one
    workload, and every combination of them is valid:

    - ``dreamer`` -> image generation (on by default; this is the historical worker).
    - ``alchemist`` -> alchemy forms (upscale, face-fix, interrogation, caption).
    - ``scribe`` -> text generation, through an external text backend.

    With all three false the worker has nothing to serve and a warning is logged. A CPU-only install
    cannot serve image generation regardless of this flag, so only the other roles run there. The single
    source of truth deriving served workloads from these flags is
    :func:`horde_worker_regen.capabilities.enabled_workloads`.
    """

    alchemist: bool = Field(default=False)
    """If true, this worker also pops and processes alchemy jobs (/v2/interrogate/pop).

    Graph forms (upscalers, facefixers) run on the dedicated post-processing lane, shared with
    embedded image-job post-processing; strip_background runs on the image-utilities lane; CLIP
    forms (interrogation, nsfw) run on the safety process. Image jobs always win contention for
    the post-processing lane; alchemy only uses it when image work does not currently need it
    (see `alchemy_allow_concurrent`). The forms offered are controlled by the `forms` field (see
    `CombinedHordeBridgeData`).
    """

    alchemy_caption_enabled: bool = Field(default=False)
    """Opt in to caption alchemy forms.

    Captioning loads BLIP into the safety process on first use, which costs significant
    additional RAM/VRAM, so it is off by default.
    """

    aesthetic_scoring_enabled: bool = Field(default=True)
    """Attach a LAION aesthetic score to every image generation as ``gen_metadata``.

    The safety pass already embeds each generated image with CLIP, which is exactly the input the
    aesthetic head consumes, so the score is near-free to produce. On by default; set false to skip the
    scoring (and the one-time predictor-weight download). This is independent of offering the
    ``aesthetic`` alchemy form, which is controlled by ``forms``.
    """

    alchemy_allow_concurrent: bool = Field(default=True)
    """Allow alchemy to run alongside image generation instead of only as backfill.

    When true, alchemy may pop while image jobs are queued, but only when a process lane is
    spare (no waiting image job needs it) and there is VRAM headroom for a typical alchemy
    form. When false, the legacy behavior applies: alchemy pops only when the image queue is
    empty.
    """

    alchemy_max_concurrency: int = Field(default=1, ge=1)
    """Maximum number of alchemy forms allowed in flight (dispatched, awaiting result) at once.

    Bounds how much of the worker alchemy can occupy concurrently with image work. Raise it
    on machines with spare compute/VRAM headroom.
    """

    alchemy_vram_headroom_mb: int = Field(default=2000, ge=0)
    """The lowest VRAM cost (MB) the worker assumes for one alchemy form.

    Alchemy admission shares the same committed-reserve accounting as image generation: a form is
    popped only when the device's *effective* free VRAM (measured free minus VRAM already committed by
    in-flight image and alchemy work) covers the form's predicted cost. The prediction is the larger of
    this value and the median measured cost of recent forms, so this value applies alone until forms
    have been measured. Free VRAM is read from worker memory reports;
    when unavailable, alchemy falls back to backfill-only behavior.
    """

    alchemy_ram_headroom_mb: int = Field(default=2048, ge=0)
    """Minimum effective available system RAM (MB) required before popping an alchemy form.

    The RAM analogue of `alchemy_vram_headroom_mb`: graph alchemy forms load weights into system RAM too,
    so alchemy is held back when available RAM (minus RAM already committed by in-flight work) falls below
    this floor, keeping it from pushing a memory-resident worker into paging. Read from the live system RAM
    figure; when unavailable, alchemy does not gate on RAM.
    """

    scribe: bool = Field(default=False)
    """If true, this worker also pops and processes text-generation jobs (/v2/generate/text/pop).

    Text generation runs in a separate program, the text backend (koboldcpp today; sonar and others
    planned). The worker launches and supervises it when `text_backend_managed` is true (the default),
    and otherwise reaches one the operator runs over HTTP at `kai_url`. Text jobs do not run in the
    worker's inference processes, so a scribe can be combined with any other role or run alone. What the
    worker advertises comes from `text_model`, `text_threads`, `max_length` and `max_context_length`,
    each limited to what the backend reports it accepts.
    """

    text_model: str | None = Field(default=None)
    """Which text model the managed backend loads: a catalogued model's name, or a path to your own file.

    Required when `scribe` and `text_backend_managed` are both true. A name is looked up in the text
    model reference (`meta-llama/Meta-Llama-3.1-8B-Instruct-Q4_K_M`); when the record declares a file,
    the worker fetches it into `text_models_dir` once and verifies it against the declared digest, and
    the advertised name is the record's. A path is taken as the artefact itself, is never fetched, and is
    advertised under its file stem unless `text_model_name` overrides that. An attached backend
    (`text_backend_managed: false`) loads whatever its operator gave it, so this is unused there.
    """

    text_models_dir: Path | None = Field(default=None)
    """Where text model files the worker fetches are kept. Unset puts them in
    `<AIWORKER_CACHE_HOME>/text_models`.

    A `text_model` naming a path is read where it sits and never copied here. The model reference
    publishes no on-disk folder for text model files, so the worker chooses this location and it is not
    part of the shared model-cache layout.
    """

    text_model_name: str | None = Field(default=None)
    """Override the advertised model name, spelled as the text model reference spells it (`author/Model`).

    A catalogued model already uses the reference's spelling, so this is for a file of your own whose
    stem is not the name the horde knows it by, and for an attached backend that reports a name the horde
    does not recognise. Unset follows the resolved model: the record's name, the file's stem, or (for an
    attached backend) whatever model it reports having loaded. A quantisation suffix
    (`...-Instruct-Q4_K_M`) is part of the name and is kept. Give the canonical name without a backend
    prefix: the horde expects the name prefixed with the backend serving it, and which prefix that is
    (and whether the author segment survives it) differs per backend, so the worker derives it and a
    prefix here would be applied twice.
    """

    text_threads: int = Field(default=1, ge=1, le=16)
    """How many text generations the backend can run at once.

    Also the flow's in-flight ceiling and the thread count advertised on a text pop, so the horde sizes
    this worker's share of text work by it. Separate from `max_threads`, which sizes GPU inference lanes
    in this worker's child processes. The two settings are independent.
    """

    text_generation_timeout_seconds: float | None = Field(default=None, gt=0)
    """Seconds to wait for one text generation before abandoning it and faulting the job.

    Leave it unset to derive the deadline from `max_length` at a slow-hardware floor (see
    :func:`derive_text_generation_timeout_seconds`). Set it explicitly when the backend is slower than
    that floor (a large model on a small card) or when jobs should be given up on sooner.
    """

    text_stall_seconds: float = Field(default=30.0, gt=0)
    """Seconds without a single token arriving before a text generation is abandoned and the job faulted.

    The backend streams its answer, so a healthy generation produces text continuously and a gap this
    long is a backend that stopped rather than one that is slow. Separate from
    `text_generation_timeout_seconds`, which bounds the whole generation and stays the outer limit: a
    long generation on a slow card is legitimate, a silent one is not. The first token of the first
    generation after the backend starts is exempt, because a cold backend spends seconds warming its
    kernels before it produces anything.
    """

    text_backend_kind: TEXT_BACKENDS = Field(default=TEXT_BACKENDS.koboldcpp)
    """Which text backend program serves this worker's text jobs.

    The value uses the horde's backend names, so it also chooses how the backend is launched, which
    driver talks to it, and how the advertised model name is prefixed. koboldcpp is the default and the
    first supported backend. For a backend the worker cannot launch yet, no backend is started and the
    worker logs an error listing the ones it can launch.
    """

    text_backend_managed: bool = Field(default=True)
    """If true, the worker launches and supervises the text backend itself.

    The worker obtains the backend's executable (downloading a pinned release for backends distributed
    that way, unless `text_backend_executable` points at one), obtains the model named by `text_model`,
    starts it on `text_backend_port`, waits for it to report a loaded model, relaunches it if it exits,
    and stops it on shutdown. Set false to attach to a backend you run yourself at `kai_url` instead.
    """

    text_backend_executable: Path | None = Field(default=None)
    """A backend program to launch instead of the one the worker would provision.

    Leave unset to let the worker obtain the pinned release for `text_backend_kind`. Set it to run a
    build of your own, a newer upstream release, or a backend the worker cannot yet provision. A `.py`
    path is a source checkout's entry script (koboldcpp's `koboldcpp.py` beside its compiled library) and
    is run by the worker's Python interpreter.
    """

    text_backend_password: str | None = Field(default=None)
    """The password an attached backend (`text_backend_managed: false`) requires, sent with every request.

    Unset sends none. A backend that refuses the worker's credential is reported as a credential error
    rather than as a backend that is not up yet, because waiting cannot fix it.
    """

    text_backend_accelerator: TextBackendAccelerator = Field(default=TextBackendAccelerator.AUTO)
    """Which compute path the managed backend runs on: `auto`, `cuda`, `vulkan` or `cpu`.

    `auto` follows the backend this install was set up for (`HORDE_WORKER_BACKEND`, then `bin/backend`):
    an NVIDIA build runs text on CUDA, an AMD build on Vulkan, a CPU build on the CPU, and an install
    that recorded nothing is detected. Set it explicitly when text should differ from the install, as on
    a text-only worker installed with the CPU build whose card should still serve text.
    """

    text_backend_port: int = Field(default=5001, ge=1, le=65535)
    """Loopback port the managed backend listens on. The worker refuses to launch onto a port something
    else still holds, because a backend that survived a previous run is the usual holder."""

    text_gpu_layers: int = Field(default=99, ge=0)
    """How much of the model the managed backend places on the card, in the backend's unit (layers
    for llama.cpp-based backends). A large value means the whole model; 0 keeps it on the CPU."""

    text_gpu_device_index: int | None = Field(default=None, ge=0)
    """The stable device index of the card the managed backend uses.

    Unset means the driven card with the most free VRAM at launch (a card not hosting the safety process
    wins a tie), shared with image generation; the choice is logged. Naming a card on a multi-GPU host
    dedicates it to text: it is removed from the image device map, so image work never competes with the
    backend for its VRAM. On a single-card host the card stays shared whatever is set here.
    """

    enable_vram_budget: bool = Field(default=True)
    """Gate model preloads and concurrent dispatch on a measured VRAM budget.

    When true (the default), the scheduler refuses to preload a model or stage another concurrent
    job unless the device's measured free VRAM covers the job's estimated peak plus
    `vram_reserve_mb`, and it evicts the coldest idle resident model under pressure. This is the
    proactive guard against the multi-process over-commit that OOMs a shared GPU. Set false to
    restore the prior availability-only behavior (not recommended on a shared/consumer GPU).

    Turning the budget off removes deferral only. A post-processing chain the arbiter would not admit still
    takes the cheapest reclaim rung that acts, then dispatches on the same tick."""

    enable_pipeline_disaggregation: bool = Field(default=False)
    """Route eligible jobs through the disaggregated stage pipeline instead of the monolithic path.

    Experimental. When true, an eligible job is split into stages that run in separate processes exchanging
    small activations rather than one process running the whole job: a dedicated text-encode service process
    produces the conditioning, the inference processes run UNet-only sampling to produce latents, a dedicated
    VAE lane handles the encode and decode, and post-processing is forced onto the dedicated post-processing
    lane. Because a sampler holds only the UNet, its VRAM peak is a fraction of the whole job's, which keeps
    two samplers co-resident on a card the whole-job footprint would collapse to one, and moves the VAE spike
    off the sampler.

    A job is disaggregated only when every condition holds: this flag is on; its source processing is
    txt2img, img2img, or remix; it requests no control_type; its model's baseline is an SD1.5 or SDXL family
    (resolved from the loaded model reference, the only v1 families supported); and both the encode-service
    (component) process and the image lane are live and healthy. Any condition failing leaves the job on the
    monolithic path, where it is charged and dispatched whole; that IS the fallback (there is no
    re-queue-on-stall), so a stage-service outage, an ineligible family, or a control/inpaint job simply runs
    monolithically. A role dying after a job is claimed is backstopped by the pipeline's per-stage patience,
    which faults the job for horde reissue rather than parking it forever."""

    pp_overlap_margin_mb_disaggregated: float | None = Field(default=None, ge=0)
    """Override (MB) for the post-processing co-residency measured second-say margin, disaggregation jobs only.

    Experimental tuning lever. The post-processing/sampling co-residency gate, on a static-accounting miss,
    gives the parent's measured device-free reading a second say and admits only when the free (net of the
    reserve, the sampling peak, and any pending chain reserve) clears a fixed margin (1024MB by default). A
    disaggregation-class-eligible job holds only its UNet-only sampler peak, so its true overlap headroom
    differs from a monolithic whole-job dispatch; setting a positive value here applies that margin in place of
    the default *only* when the candidate job is disaggregation-class-eligible. Monolithic-path jobs always
    keep the 1024MB default regardless of this setting. None (the default) leaves the behavior unchanged. Only
    used when `enable_pipeline_disaggregation` and `enable_vram_budget` are true."""

    disaggregation_optimized_mode: bool = Field(default=False)
    """One-switch operator preset for a disaggregation-tuned worker on a small-VRAM card.

    Off by default. When true, the worker applies a bundle of measured-good disaggregation settings to any of
    the bundled fields the operator left at their default: it enables `enable_pipeline_disaggregation`, sets
    `pp_overlap_margin_mb_disaggregated` to 512, and sets `component_cache_budget_mb` to 12288 (~12GB). Each
    application is logged.

    An explicit operator value always wins over the bundle, and the override is logged rather than silently
    dropped; in particular, setting this mode true while `enable_pipeline_disaggregation` is explicitly false
    keeps disaggregation off (a warning is emitted, since the mode then does nothing). The 12288 cache figure
    is deliberate: a larger budget measured meaningfully slower sampling on the reference 16GB card because
    keeping several UNets resident competes with the sampling working set, and the throughput win comes from
    the stage lanes rather than extra resident models. Pair this preset with the `disagg_optimized N` model
    rule to serve the models that share a VAE lane most effectively."""

    model_pool: ModelPoolConfig = Field(default_factory=ModelPoolConfig)
    """Fixed model pool configuration: a bounded set of persistently-served model seats.

    Off by default (``model_pool.enabled: false``), leaving model selection unchanged. When enabled, the
    worker commits to serving a small, slowly-rotating set of models so the horde returns work the card can
    run without a per-job model swap. See :class:`ModelPoolConfig` for the individual knobs."""

    max_throughput_mode: bool = Field(default=False)
    """One-switch operator preset for an aggressive demand-following fixed model pool.

    Off by default. When true, the worker applies a bundle of pool settings to any of the bundled
    ``model_pool`` sub-fields the operator left at their default: it enables the pool, enables its demand
    ranker, and permits 50GB of declared-size automatic-download admission per session. This can reduce model
    swaps when the selected seats stay resident, but it does not guarantee maximum throughput. Each application
    is logged.

    An explicit operator value always wins over the bundle, and the override is logged rather than silently
    dropped; in particular, setting this mode true while ``model_pool.enabled`` is explicitly false keeps the
    pool off (a warning is emitted, since the mode then does nothing)."""

    enable_image_utilities: bool = Field(default=True)
    """Run the dedicated image-utilities lane (the ``horde_image_utilities`` capability service).

    The lane runs from its own virtual environment as a loopback HTTP service, so the native,
    accelerator-gated stack behind ControlNet annotation and background removal never enters the worker's
    main environment. When true, the worker starts and supervises that subprocess as an ordinary child.
    Defaults to true; startup remains guarded until the utilities venv is provisioned."""

    extended_controlnet: bool = Field(default=True)
    """Operator opt-in to the extended controlnet control types (everything beyond the classic set).

    Advertising extended controlnet is a per-pop decision, not a static capability: the worker only offers
    it once the annotators for the extended types are actually servable (the image-utilities lane reports
    them, or their weight files are on disk for in-graph annotation). This flag is the operator's disk-space
    opt-out; setting it false keeps the worker on the classic controlnet set even after the extended
    annotators are available. The effective per-pop value is this flag AND that readiness, so a fresh
    install advertises extended only after its annotators finish downloading, without a restart."""

    vram_reserve_mb: int = Field(default=2048, ge=0)
    """Free VRAM (MB) the budget keeps in reserve on top of a job's estimated peak.

    Covers transient spikes the steady-state estimate misses, most notably tiled VAE decode. Larger
    values trade throughput for safety. Only used when `enable_vram_budget` is true."""

    ram_reserve_mb: int = Field(default=4096, ge=0)
    """Host RAM (MB) kept available after every modeled allocation, admitted or incoming, has landed.

    The reserve overlaps the absolute danger floor, so their maximum is protected once. It never sets
    the soft pop-hold band or estimates the size of a context. Only used when `enable_vram_budget` is true."""

    ram_pressure_pause_percent: float = Field(default=85.0, ge=0, le=100)
    """System-RAM usage percentage at or above which the worker degrades to protect against an OS OOM kill.

    Distinct from `ram_reserve_mb` (a marginal, per-job admission reserve): this is an *absolute* danger
    floor on the whole host. When system RAM usage reaches this percentage (equivalently, available RAM
    falls below `100 - this` percent of total) the worker stops admitting new model loads, sheds idle
    resident inference processes, and pauses job pops until RAM recovers, rather than loading a model's
    weights through an out-of-RAM host and being killed by the kernel OOM-killer. The effective floor is
    the *more conservative* of this percentage and `ram_pressure_min_free_mb`, so a large-RAM host is
    protected by the percentage and a small-RAM host by the absolute floor. A resident inference process
    can allocate several GB in a single step (a batch decode, or a fresh checkpoint routed through RAM),
    so the headroom this leaves must exceed one such step; the default keeps ~15% of RAM free for that
    reason. Only used when `enable_vram_budget` is true."""

    ram_pressure_min_free_mb: int = Field(default=1024, ge=0)
    """Minimum free system RAM (MB) below which the worker degrades, regardless of `ram_pressure_pause_percent`.

    The absolute companion to the percentage floor: on a small-RAM host `100 - ram_pressure_pause_percent`
    percent of total can still be too few megabytes to load safely, so the worker also degrades whenever
    free RAM drops below this many MB. The effective danger floor is `max((100 -
    ram_pressure_pause_percent)% of total RAM, this)`. Only used when `enable_vram_budget` is true."""

    ram_per_process_max_mb: int = Field(default=18432, ge=0)
    """Private working-set RAM ceiling (MB) for an inference process, protected by the offered model's context seed.

    A worker that keeps model weights resident for fast reload accumulates them in each process's address
    space, and the allocator does not return those pages to the OS without a respawn. On a multi-process /
    multi-GPU host a single process's footprint can balloon past what the shared RAM pool can hold beside its
    siblings and any co-tenants (an alchemist, a scribe), which is the shape that drives an OS OOM kill.

    The effective ceiling is at least the largest offered context seed plus ten percent and a cold-child
    allowance. Config load warns when the configured ceiling is below that seed. Unique/private bytes are
    used when reported, with RSS as a fallback on platforms without that reading. The same ceiling gates
    idle creep reclaim, so a healthy fp8 checkpoint does not trigger cold reloads merely for its mapped pages.

    When the host is below its RAM danger floor, a process whose private RAM is at or above this ceiling is
    reclaimed: if idle it is recycled immediately (returning its retained pages), and if busy it is drained
    (fed no new work) and recycled once its in-flight job finishes. This bounds the per-process balloon so the
    summed resident set stays within RAM, rather than relying only on shedding idle siblings (which cannot help
    when every process is busy). The ceiling is only consulted while the host is under the danger floor, so a
    roomy host never recycles needlessly. Set to 0 to disable. Only used when `enable_vram_budget` is true."""

    component_cache_budget_mb: int | None = Field(default=None, ge=0)
    """Approximate host-RAM budget (MB) for each GPU child's in-process model-component cache, or None for legacy.

    When set, each inference process and the VAE/component lanes keep as many loaded model components (whole
    checkpoints and bare unet/clip/vae parts) resident in RAM as fit within this many megabytes, evicting the
    least-recently-used first, so a swapped-away model reloads from a warm RAM copy instead of from disk. This
    is the lever that lets a small-VRAM card serve diverse traffic without paying a full disk reload on every
    model switch. None (the default) leaves the legacy single-slot behaviour (one component resident at a
    time), so an existing worker is unchanged until an operator opts in. 0 is equivalent to legacy. 12288
    (~12GB) was validated in testing on a 16GB card. Size yours against the host RAM left beside the
    per-process ceiling and the other programs on the host. Consumed by the child
    processes via the ``HORDE_COMPONENT_CACHE_MB`` environment variable this worker exports on their behalf."""

    post_processing_fault_breaker_enabled: bool = Field(default=True)
    """Let the worker automatically stop advertising post-processing when a card cannot host its VRAM peak.

    A post-processing peak that cannot be hosted (a single-process worker on a tiny card, or a card a job
    over-commits) faults the job. The horde reassigns it, but a worker that keeps faulting trips the horde's
    forced maintenance. When true (the default), post-processing over-commit faults (the planner's
    unhostable-peak faults and watchdog-reaped post-processing stalls) are counted in a rolling window. Once
    they exceed `post_processing_fault_threshold` within `post_processing_fault_window_seconds` the worker
    stops advertising post-processing. It advertises it again once the window passes with no further
    over-commit fault and a driven card can host the post-processing peak. A host with no device VRAM reading
    re-enables on the quiet window alone. Set false to opt out and manage post-processing advertising by
    hand."""

    post_processing_fault_threshold: int = Field(default=4, ge=1)
    """The breaker trips when *more than* this many post-processing-over-commit faults occur within
    `post_processing_fault_window_seconds` (so the default tolerates 4 and trips on the 5th).

    Only used when `post_processing_fault_breaker_enabled` is true."""

    post_processing_fault_window_seconds: int = Field(default=1800, ge=60)
    """Rolling window (seconds) over which `post_processing_fault_threshold` is counted.

    Only used when `post_processing_fault_breaker_enabled` is true."""

    vram_per_process_overhead_mb: int = Field(default=0, ge=0)
    """Per-process VRAM (MB) one inference process consumes for its torch/CUDA context with no model loaded.

    The streaming forecast subtracts this from total VRAM to estimate the free achievable under sole
    residency (so it can tell a model that only streams because of co-resident siblings from one that
    streams even alone). 0 (the default) auto-detects the value via the startup accelerator probe; set a
    positive value to override the measurement. Only used when `enable_vram_budget` is true."""

    overbudget_exclusive_mode: bool = Field(default=True)
    """Run a model admitted *against* the VRAM budget (a best-effort head-of-queue admit) with the device
    to itself.

    When the budget cannot fit a head-of-queue model even after reclaiming every idle resident copy, the
    scheduler admits it best-effort rather than wedging the queue. On a small-VRAM card a heavy model
    (e.g. a Flux combined checkpoint) admitted this way only fits if nothing else is resident: a second
    process loading another model concurrently pushes free VRAM to ~0 and the heavy model's weights spill
    to system RAM over PCIe, collapsing its step rate (~50-80x) until the step-timeout watchdog kills it.
    When true (the default), such a job evicts every other resident model first and suppresses concurrent
    pre-staging/dispatch for its duration, so it runs on an un-contended device. The isolation only
    attaches when the streaming forecast shows the model's footprint actually dominates the card: a
    card-light model that reaches the best-effort admit through reserve arithmetic alone (free VRAM
    depressed by retained sibling contexts) shares the device, since isolating it would cap a
    multi-thread card at one job for the admit's whole lifetime. Only used when `enable_vram_budget`
    is true."""

    whole_card_exclusive_residency: bool = Field(default=True)
    """Give a model whose weights need most of the device sole residency *before* it streams, not after a fault.

    The streaming forecast (weights vs ComfyUI's inference reserve) flags a model that would offload weights
    to host RAM if loaded alongside the currently-resident models but fits cleanly with the card to itself.
    When true (the default), the scheduler proactively evicts the other processes' resident models, returns
    their freed VRAM to the driver, and suppresses prefetch into sibling slots for its duration, so the model
    loads fully resident and samples at full speed instead of streaming weights and being hang-graded. This
    is the preventative form of `overbudget_exclusive_mode`, which only reacts once a model has already been
    admitted over budget. Only used when `enable_vram_budget` is true.

    This flag governs steady-state preference only. It does not gate the emergency starvation teardown: a
    weight-dominant head starved behind the worker's own idle sibling contexts still tears them down to admit
    even when this is false. See the VRAM arbiter explanation doc for that unconditional liveness path."""

    whole_card_residency_safety_off_gpu: bool = Field(default=True)
    """Move the safety process off-GPU while a whole-card model holds the device.

    A model that needs near-sole residency (e.g. Flux on a 16GB card) only fits without streaming if the
    safety process's CUDA context (~1GB, reclaimable only by the process exiting) is also freed. When true
    (the default), the scheduler pauses safety-on-GPU for the duration of a whole-card job and restores it
    after. Costs a brief safety-process restart at each end of a whole-card residency burst (batched by
    `whole_card_residency_cooldown_seconds`). Only used when `enable_vram_budget` and `safety_on_gpu` are
    both true. When false, safety stays on the GPU through a residency whose jobs can be admitted beside it. A
    residency whose job cannot be (a LoRA job of a model too large to seat partially, for one) still moves it off
    for that residency, at once, since clearance would otherwise hold the job with the card idle."""

    vram_admission_noise_mb: int | None = Field(default=None, ge=0)
    """The VRAM admission margin (MB) subtracted from the measured device-free reading before a load or
    dispatch is judged to fit; None derives it from the card (5 % of the total on Windows/WDDM, 2.5 % where the
    NVML reading is device-wide, never below 512 MB).

    The one margin the admission arithmetic keeps, so a whole-card model on a card at its edge is refused by
    exactly this much. An operator who has watched a model load and run with the card to itself can lower it
    (or set 0) to admit that model without waiting on the measured-load probe; raising it buys headroom
    against transient spikes. Does not move the device-free governor's pressure floors. Overridable per card
    under `gpu_overrides`."""

    measured_load_probe_seconds: int = Field(default=10, ge=0, le=600)
    """How long (seconds) the head of queue must have starved at a card with nothing left to reclaim before
    the worker admits one real load to see whether it fits.

    The reclaim rungs and the idle-context teardown run first. Once they have nothing left this is the only
    wait that remains. 0 probes as soon as the ladder is empty. A job already sent to its process does not wait
    for this delay when its model holds the card's whole-card reservation, that process is the card's only
    inference process, other work on the card and reclaim steps taken for the job cannot still free room, and
    the driver is not paging the worker's memory. Waiting cannot change the reading on such a card. A job not
    yet sent to a process waits at least 60 seconds whatever is set here when it misses the free-VRAM reading
    by more than 1024 MB, unless the worker has already measured that job's peak. A miss that large on a card
    counted as empty by the worker usually means that something untracked by the worker is holding VRAM, so a
    real load is unlikely to fit. Overridable per card under `gpu_overrides`."""

    starved_head_lane_reclaim: bool = Field(default=True)
    """Whether a head of queue that has starved past the teardown grace, with every cheaper reclaim exhausted,
    may stop an idle service lane (the post-processing lane, the safety process off-GPU, the image-utilities
    lane) to make room, cheapest first and one at a time. The lanes are restarted once the card has room
    again. False keeps every lane on the card and leaves such a head to the measured-load probe. Overridable
    per card under `gpu_overrides`."""

    starved_head_utilities_pause: bool = Field(default=True)
    """Whether the image-utilities lane is among the lanes a starved head may stop (see
    `starved_head_lane_reclaim`). It is the last lane stopped, and it has to be restarted afterwards. False
    keeps it on the card while the other lanes stay eligible. Overridable per card under `gpu_overrides`."""

    whole_card_models: list[str] = Field(default_factory=list)
    """Models the worker must treat as needing the card to itself regardless of what its footprint store has
    measured, by reference name or by baseline id (e.g. `qwen_image`).

    The measured-footprint rule retires a whole-card claim when the model looks to leave room for a sibling
    context; for a model the operator knows runs several times slower beside anything, that retirement is
    wrong and this pin keeps the claim. Overridable per card under `gpu_overrides`."""

    whole_card_residency_cooldown_seconds: int = Field(default=45, ge=0, le=600)
    """How long to hold a whole-card residency in place after its last heavy job drains, before restoring
    the torn-down sibling processes and the safety process to the GPU.

    A whole-card residency event is disruptive (it stops idle inference processes and cycles the safety
    process), so back-to-back heavy jobs should reuse one residency rather than each triggering a fresh
    teardown/restore. During the cooldown the worker stays in single-residency mode, so a subsequent
    whole-card job runs immediately with no churn and refreshes the cooldown. Only after this many seconds
    without a pending or in-progress whole-card job does the worker restore full concurrency. On a single-card
    host a queued job for another model ends the wait, so the card does not sit idle with accepted work waiting.
    It ends the wait at once when the residency has run a job, and otherwise 90 seconds after the residency took
    the card. On a host with more than one card only a job whose model is already loaded on that card ends the
    wait, and not before those 90 seconds. 0 restores immediately (maximum responsiveness, maximum churn). Only
    used when `enable_vram_budget` is true."""

    whole_card_residency_max_hold_seconds: int = Field(default=180, ge=0, le=1800)
    """Longest a whole-card residency may claim the pop offer and be retained, measured from its grant.

    While a residency is held the worker advertises only the resident model, so the horde stops sending work
    that would force the resident weights back out to host RAM or off the card entirely. That claim has to
    end: a multi-model worker must return to its full pool, and a card whose model is in demand could
    otherwise hold the offer for as long as that demand lasts. Past this cap the offer widens and the cooldown
    stops holding the residency. The cap is not a ceiling on the residency itself, which stays held while a
    job for its model is pending or in progress, including jobs the widened offer brings in. A burst that
    dries up still releases early on the empty-pop evidence, and a drained residency still releases at its
    cooldown.

    Kept a few minutes so a residency covers a genuine burst (a multi-gigabyte load plus several heavy jobs)
    while a job queued for another model just before the residency began still drains inside its deadline. 0
    disables both the cap and the pop claim, leaving residency duration governed by the cooldown alone. Only
    used when `enable_vram_budget` is true."""

    whole_card_claim_policy: WholeCardClaimPolicy = Field(default=WholeCardClaimPolicy.WHEN_IT_PAYS)
    """Whether the worker asks the horde only for a whole-card model that earns less than the rest of the card.

    While a model holds the card to itself, the worker normally asks the horde only for that model, so jobs for
    other models do not push its weights off the card. The worker measures what each model earns per second of
    the card's time. With `when_it_pays` (the default), a model that earns clearly less than the rest of the
    card's work does not get this. The worker asks for the other models while it holds the card, and asks for it
    again `whole_card_low_earning_return_seconds` after its jobs finish. This is written to the log and shown on the
    dashboard. A model with too few jobs measured is asked for alone as usual.
    `always` asks only for the model that holds the card, whatever it earns.

    The cost of `when_it_pays` is that a job for another model can arrive while the low-earning model holds the
    card, and it waits for that model's jobs to finish, or the model's weights have to leave the card. The cost
    of `always` is the kudos given up while the card serves the low-earning model alone. Changing it restarts the
    measured earning figures. Only used on a host with one card, and only while
    `whole_card_residency_max_hold_seconds` is above 0."""

    whole_card_claim_always_models: list[str] = Field(default_factory=list)
    """Models, by reference name, for which the worker asks the horde only for that model while it holds the
    card, whatever it earns.

    Use it for a model you serve on purpose even though it pays less than your other models. It has the effect of
    `whole_card_claim_policy: always` for the listed models alone. A model pinned to a seat of the enabled model
    pool, and a model the card fits only at a reduced size, are treated as listed. Empty by default."""

    whole_card_low_earning_return_seconds: int = Field(default=180, ge=1)
    """Seconds a whole-card model that earns less than the rest of the card is not asked for after its jobs finish.

    When `whole_card_claim_policy` does not hold the card for such a model, the worker stops asking the horde for
    it while it holds the card. The jobs for it already taken finish, and the worker asks for it again this many
    seconds after the last one finishes. It is asked for sooner when the horde has no work for the other models,
    or when the worker has no work at all.

    A longer value gives more of the card's time to the better-paid models, and serves fewer jobs for the
    low-earning model. A shorter value serves that model more often, and each return can make jobs for other
    models wait behind its jobs again. Only used on a host with one card."""

    large_model_switch_min_seconds: int = Field(default=0, ge=0, le=600)
    """Minimum seconds between accepting jobs for *different* very-large models (the switch throttle).

    A queue that alternates distinct very-large models (Flux -> Z-Image -> Flux) forces a fresh whole-card
    teardown and a multi-GB checkpoint reload on every switch. When set above 0, once a very-large model (the
    EXTRA_LARGE tier: Flux/Cascade/Qwen/Z-Image and the named VRAM-heavy checkpoints) is loaded or queued, the
    worker stops *offering* a different very-large model in its horde pop request until this many seconds have
    elapsed since the last distinct large model was introduced. Jobs for the large model already in play are
    unaffected; only churning to a new one is throttled, and no job is dropped (it is simply not requested). If
    the worker goes fully idle with an empty local queue it offers large models again regardless, so this never
    leaves the worker idle. 0 disables the throttle (the default)."""

    large_model_reentry_cooldown_seconds: int = Field(default=-1, ge=-1, le=600)
    """Seconds to avoid *any* very-large model after the last one drains (the re-entry cooldown).

    Once the whole-card residency lease is up and no very-large model remains loaded or queued, the worker
    stops offering *any* very-large model for this long, so it does ordinary work in between instead of
    reloading large models back to back. On a single-card host, a model whose whole-card residency was just
    released does not count as loaded while a job for it would stop the other processes again, so the cooldown
    starts at that release. -1 (the default) inherits
    `whole_card_residency_cooldown_seconds`, tying it to the residency lease it complements; 0 disables it; a
    positive value overrides. As with the switch throttle, an idle worker with an empty local queue offers
    large models again regardless, so it never sits idle. Independent of `whole_card_exclusive_residency`."""

    overbudget_step_timeout: int = Field(default=120, ge=15, le=600)
    """Per-step hang timeout (seconds) granted to a job admitted *against* the VRAM budget.

    A best-effort over-budget admit of a heavy model can stream weights through VRAM each step, so even
    on an un-contended device its steps are legitimately far slower than `inference_step_timeout`. Killing
    such a slow but progressing job drops work the card would have finished, so this wider per-step grace
    lets it complete. Applied to every step of an over-budget job (not
    only its first), floored at `inference_step_timeout`. Only used when `enable_vram_budget` is true."""

    unservable_model_fault_threshold: int = Field(default=3, ge=0, le=20)
    """Consecutive over-budget terminal faults for one model before it is treated as locally unservable.

    A model the device genuinely cannot run will fault every attempt no matter how it is isolated; left
    unchecked the worker keeps popping and dropping it, and the horde server forces the worker into
    maintenance for "dropping too many jobs". After this many consecutive over-budget faults for a model,
    the worker stops popping and best-effort-admitting it for `unservable_model_cooldown_seconds`, so it
    stops dropping those jobs. A successful generation of the model resets its counter. 0 disables the breaker."""

    unservable_model_cooldown_seconds: int = Field(default=900, ge=0)
    """How long a model flagged locally unservable is held back before the worker tries it again."""

    aux_model_download_line_skip_threshold_seconds: int | None = Field(default=3, ge=0)
    """Accepted for configuration compatibility and has no effect.

    Auxiliary (LoRa/TI) files are placed on disk by the dedicated download process before a job is
    dispatchable, so inference children never block on an auxiliary download and there is no aux-download
    line-skip breaker to tune. Existing bridgeData files that set this key continue to load unchanged."""

    idle_fill_threshold_seconds: int | None = Field(default=5, ge=0)
    """Seconds the queue head may sit on an idle device (its model still downloading/loading) with a free
    inference sibling before the worker over-pops a small no-LoRA "fill" job to keep the GPU busy.

    The fill is drawn up a smallest-fastest-first ladder (small sd15 -> larger sd15 -> small sdxl -> larger
    sdxl, skipping baselines the worker has no model for), advancing a rung each time the horde has no job at
    the current rung, so the card is fed the quickest-to-start work available instead of idling while a
    download finishes. LoRA jobs are never offered for the fill (they would themselves block on a download).
    Only ever fires when a head is genuinely starved with a free sibling, so it is inert in steady state.
    Keep unset to disable."""

    self_maintenance_fault_threshold: int = Field(default=6, ge=0)
    """Terminal resource/OOM faults within `self_maintenance_window_seconds` before the worker
    self-throttles.

    A backstop above the per-model breaker: if resource faults across *all* models accumulate fast enough
    to risk the horde's server-side "dropping too many jobs" guard, the worker proactively enters a local
    pop-pause for `self_maintenance_cooldown_seconds` (in-flight jobs finish) so it stops dropping jobs
    before the server forces maintenance. 0 disables the backstop."""

    self_maintenance_window_seconds: int = Field(default=600, ge=1)
    """Rolling window (seconds) over which resource/OOM faults are counted for the self-throttle backstop."""

    self_maintenance_cooldown_seconds: int = Field(default=300, ge=0)
    """How long the worker holds its self-imposed local pop-pause before resuming after a self-throttle."""

    auto_clear_server_maintenance: bool = Field(default=True)
    """Let the worker clear *horde-forced* maintenance itself once it is fit to serve again.

    The horde force-sets maintenance on a worker that drops too many jobs, and nothing on the horde side
    lifts it again: without this the worker sits rejected indefinitely, even after the local remedy (a model
    quarantine, a fault-rate pause) has removed the cause. When enabled the worker retries the clear on a
    widening backoff, and only while a healthy pool, no pop pause, and no recent terminal fault say it can
    serve. It never touches maintenance an operator or a supervisor guard set deliberately, and it never
    gives up: the attempts settle to a long interval rather than stopping.

    Turn it off only to keep a forced pause in place until a human intervenes."""

    comfy_smart_memory: bool = Field(default=False)
    """Deprecated and inert: whichever value this carries, it no longer affects any child process.

    It used to select ComfyUI's memory mode for every ComfyUI-running child, which decided cross-job VRAM
    residency wholesale. Retention actuation superseded it: the scheduler grants residency per dispatch on
    device evidence, hordelib evicts explicitly at the end of every ungranted job, and inference children
    no longer carry ComfyUI's aggressive-offload flag at all. Setting it logs a one-time notice pointing to
    ``legacy_comfy_vram_unload``, which restores the old flag-based regime."""

    legacy_comfy_vram_unload: bool = Field(default=False)
    """Restore the pre-retention memory regime on inference children by launching them with ComfyUI's
    ``--disable-smart-memory``.

    Under that flag ComfyUI unloads every model at the end of each prompt and frees everything on any
    memory pressure, below anything the worker can suppress, so the scheduler's retention grants become
    inert and a same-model streak re-uploads its weights from RAM every job. It exists as a rollback for
    one release, for an operator who needs the old behaviour while the retention regime is being validated
    on their hardware; expect it to be removed.

    Component-lane, VAE-lane, and safety children always run with the flag regardless of this setting:
    they take no retention grants and return the card at the end of every job."""

    dry_run_skip_inference: bool = Field(default=False)
    """Skip real GPU inference and return a dummy 1x1 image instead."""

    dry_run_skip_safety: bool = Field(default=False)
    """Skip the safety (NSFW/CSAM) evaluation model."""

    dry_run_skip_post_processing: bool = Field(default=False)
    """Skip real post-processing on the dedicated post-processing process and echo images back."""

    dry_run_skip_api: bool = Field(default=False)
    """Skip API calls (job pop and submit) and use canned scenarios."""

    dry_run_inference_delay: float = Field(default=1.0, ge=0.0)
    """Seconds to sleep when dry-run inference is active, simulating work."""

    @model_validator(mode="after")
    def validate_performance_modes(self) -> Self:
        """Validate and adjust performance mode settings based on cross-field constraints."""
        # Extra slow worker takes priority over all performance/memory settings
        if self.extra_slow_worker:
            apply_extra_slow_clamps(
                self,
                compute_extra_slow_clamps(
                    high_performance_mode=self.high_performance_mode,
                    moderate_performance_mode=self.moderate_performance_mode,
                    queue_size=self.queue_size,
                    max_threads=self.max_threads,
                    preload_timeout=self.preload_timeout,
                    log=True,
                ),
            )

        self.process_timeout = compute_performance_timeout(
            high_performance_mode=self.high_performance_mode,
            moderate_performance_mode=self.moderate_performance_mode,
            default_timeout=reGenBridgeData.model_fields["process_timeout"].default,
            current_timeout=self.process_timeout,
            log=True,
        )

        self.queue_size = cap_queue_size(
            max_threads=self.max_threads,
            queue_size=self.queue_size,
            log=True,
        )

        _warn_lease_without_residency(
            gpu_sampling_lease_enabled=self.gpu_sampling_lease_enabled,
            unload_models_from_vram_often=self.unload_models_from_vram_often,
            log=True,
        )

        _warn_lease_slots_below_threads(
            gpu_sampling_lease_enabled=self.gpu_sampling_lease_enabled,
            gpu_sampling_lease_slots=self.gpu_sampling_lease_slots,
            max_threads=self.max_threads,
            log=True,
        )
        _warn_lease_slots_above_threads(
            gpu_sampling_lease_enabled=self.gpu_sampling_lease_enabled,
            gpu_sampling_lease_slots=self.gpu_sampling_lease_slots,
            max_threads=self.max_threads,
            log=True,
        )

        return self

    @model_validator(mode="after")
    def validate_workload_roles(self) -> Self:
        """Warn when no role is selected, so a worker that would serve nothing is not silent.

        A CPU-only install still has alchemy and text generation to serve, so this only fires when every
        role is deselected. The authoritative derivation of served workloads (which also accounts for the
        CPU install) lives in :func:`horde_worker_regen.capabilities.enabled_workloads`.
        """
        if not self.dreamer and not self.alchemist and not self.scribe:
            logger.warning(
                "`dreamer`, `alchemist` and `scribe` are all false, so this worker has nothing to serve. "
                "Enable `dreamer` for image generation, `alchemist` for alchemy forms, or `scribe` for "
                "text generation in bridgeData.yaml.",
            )
        return self

    @model_validator(mode="after")
    def record_models_to_load_presence(self) -> Self:
        """Record whether the operator set ``models_to_load``, globally or for any card.

        Meta-instruction resolution and custom-model preparation assign ``image_models_to_load`` after
        validation, which adds it to ``model_fields_set``, so the key's presence can only be read here.
        """
        self._models_to_load_configured = "image_models_to_load" in self.model_fields_set or any(
            override.image_models_to_load is not None for override in self.gpu_overrides.values()
        )
        return self

    @property
    def models_to_load_configured(self) -> bool:
        """Whether ``models_to_load`` was present in the loaded config, globally or for any card.

        The config loader passes it to :func:`horde_worker_regen.capabilities.image_models_unconfigured`.
        """
        return self._models_to_load_configured

    @model_validator(mode="after")
    def validate_managed_text_backend(self) -> Self:
        """Require a model for a text backend the worker launches itself.

        A managed backend without a model cannot start, and the failure would otherwise surface as a
        relaunch loop minutes after start-up rather than as a configuration error. An attached backend
        (`text_backend_managed: false`) loads whatever its operator gave it, so nothing is required there.

        Raises:
            ValueError: `scribe` and `text_backend_managed` are on and `text_model` is unset.
        """
        if self.scribe and self.text_backend_managed and self.text_model is None:
            raise ValueError(
                "`scribe` is on and `text_backend_managed` is true, but `text_model` is unset. Set it to a "
                "catalogued model's name or to the path of a model file the backend should load, or set "
                "`text_backend_managed: false` and run the backend yourself at `kai_url`.",
            )
        return self

    @model_validator(mode="after")
    def apply_disaggregation_optimized_mode_defaults(self) -> Self:
        """Apply the disaggregation-optimized bundle when the operator opted into the preset.

        The snapshot of ``model_fields_set`` is taken before the bundle mutates anything, so an explicit
        operator value is distinguished from a left-at-default one and always wins. See
        :func:`apply_disaggregation_optimized_mode` for the per-field rules.
        """
        if self.disaggregation_optimized_mode is True:
            apply_disaggregation_optimized_mode(
                self,
                explicitly_set_fields=set(self.model_fields_set),
                log=True,
            )
        return self

    @model_validator(mode="after")
    def apply_max_throughput_mode_defaults(self) -> Self:
        """Apply the max-throughput bundle to ``model_pool`` when the operator opted into the preset.

        The snapshot of ``model_pool.model_fields_set`` is taken before the bundle mutates anything, so an
        explicit operator sub-field value is distinguished from a left-at-default one and always wins. See
        :func:`apply_max_throughput_mode` for the per-sub-field rules.
        """
        if self.max_throughput_mode is True:
            apply_max_throughput_mode(
                self,
                explicitly_set_pool_fields=set(self.model_pool.model_fields_set),
                log=True,
            )
        return self

    @model_validator(mode="after")
    def apply_stickiness_pool_migration_defaults(self) -> Self:
        """Map a deprecated positive ``model_stickiness`` onto the fixed model pool when the pool is off.

        Runs after ``max_throughput_mode`` so a pool that mode already enabled is seen as enabled here. When the
        operator still has a positive ``model_stickiness`` and no enabled pool (neither explicit nor via
        that mode), the pool-residency mechanism that replaced stickiness is turned on for them, honouring any
        explicit ``model_pool`` values. When the pool is already enabled, stickiness is ignored entirely and
        nothing is mapped. The deprecation pointer is logged once per process. See
        :func:`apply_stickiness_pool_migration` for the per-sub-field rules.
        """
        if self.horde_model_stickiness <= 0.0 or self.model_pool.enabled:
            return self
        _warn_deprecated_config_key_once("horde_model_stickiness")
        apply_stickiness_pool_migration(
            self,
            explicitly_set_pool_fields=set(self.model_pool.model_fields_set),
            log=True,
        )
        return self

    @model_validator(mode="after")
    def warn_deprecated_inert_model_keys(self) -> Self:
        """Point any set legacy dynamic-model key at the fixed model pool that replaces it.

        ``dynamic_models``, ``number_of_dynamic_models``, and ``max_models_to_download`` are inert in reGen.
        Setting any of them is accepted (an existing bridgeData keeps loading) and draws a one-time pointer at
        the ``model_pool`` section, which is the supported way to serve a demand-following model set. Membership
        is tested against ``model_fields_set``, which records the field name even when the key was supplied
        under its config alias, so an alias-only key still triggers the pointer.
        """
        for field_name in ("dynamic_models", "number_of_dynamic_models_to_load", "max_dynamic_models_to_download"):
            if field_name in self.model_fields_set:
                _warn_deprecated_config_key_once(field_name)
        return self

    @model_validator(mode="after")
    def warn_deprecated_comfy_smart_memory(self) -> Self:
        """Point an explicitly-set ``comfy_smart_memory`` at the retention actuation that replaced it.

        The key is accepted with either value and ignored, so an existing bridgeData keeps loading and keeps
        behaving the same as one that omits it. The pointer is logged once per process.
        """
        if "comfy_smart_memory" in self.model_fields_set:
            _warn_deprecated_config_key_once("comfy_smart_memory")
        return self

    @field_validator("dreamer_worker_name", mode="after")
    def validate_dreamer_worker_name(cls, value: str) -> str:
        """Apply the environment variable override for the `dreamer_worker_name` field."""
        AIWORKER_DREAMER_WORKER_NAME = os.getenv("AIWORKER_DREAMER_WORKER_NAME")
        if AIWORKER_DREAMER_WORKER_NAME:
            logger.warning(
                "AIWORKER_DREAMER_WORKER_NAME environment variable is set. This will override the value for "
                "`dreamer_worker_name` in the config file.",
            )
            return AIWORKER_DREAMER_WORKER_NAME

        return value

    @field_validator("text_model_name", mode="after")
    def validate_text_model_name(cls, value: str | None) -> str | None:
        """Validate that the advertised text model name carries no backend prefix.

        The prefixed spelling the horde expects is derived from the canonical name, so a name that
        already has a backend prefix would be prefixed a second time and would match nothing the
        horde has work for. An author segment (`meta-llama/Llama-3.2-3B-Instruct`) is not a prefix and
        is kept.

        Raises:
            ValueError: The name begins with a text backend prefix.
        """
        if value is None:
            return None
        validate_not_backend_prefixed(value)
        return value

    @field_validator("forms")
    def validate_alchemy_forms(cls, v: list[str]) -> list[str]:
        """Validate alchemy forms against the SDK enum plus this worker's extra known forms.

        Overrides the SDK's stricter validator (which rejects any form not in its ``KNOWN_ALCHEMY_FORMS``
        enum) so the worker can offer forms it serves ahead of an SDK release: the SDK's pop/async wire
        models already accept unknown form names as plain strings, but its bridge-data validator does not,
        which would otherwise make the config un-loadable. Real typos still raise; only the explicitly
        worker-known extras (see :data:`WORKER_KNOWN_EXTRA_ALCHEMY_FORMS`) are additionally accepted.
        """
        if not isinstance(v, list):
            raise ValueError("forms must be a list")
        validated_forms: list[str] = []
        known_forms = set(KNOWN_ALCHEMY_FORMS.__members__) | set(WORKER_KNOWN_EXTRA_ALCHEMY_FORMS)
        for form in v:
            normalized = str(form).lower().replace("-", "_")
            if normalized not in known_forms:
                raise ValueError(f"Invalid form: {normalized}")
            validated_forms.append(normalized)
        return validated_forms

    def prepare_custom_models(
        self,
        *,
        known_model_names: set[str] | None = None,
        working_directory: Path | None = None,
    ) -> CustomModelPreparation:
        """Materialize and activate only custom models that are safe for children to load.

        Args:
            known_model_names: Canonical/beta Horde names custom definitions must not shadow.
            working_directory: Optional registry directory override, primarily for tests.

        Returns:
            The readiness result shared with parent-side scheduling metadata.
        """
        configured_offer = set(self.image_models_to_load)
        result = prepare_custom_models(
            self.custom_models,
            known_model_names=known_model_names or set(),
            working_directory=working_directory,
        )
        self._custom_model_records = dict(result.records)
        self._custom_model_issue_summaries = tuple(issue.summary() for issue in result.issues)
        self._custom_model_registry_path = result.registry_path
        self._custom_model_configured_count = len(self.custom_models)

        declared_names = {definition.name for definition in self.custom_models}
        non_custom_models = [name for name in self.image_models_to_load if name not in declared_names]
        ready_offered = sorted(result.ready_names.intersection(configured_offer))
        self.image_models_to_load = non_custom_models + ready_offered
        return result

    def inherit_custom_model_runtime(self, previous: reGenBridgeData) -> None:
        """Keep the active custom registry unchanged across a restart-only config hot reload."""
        self._custom_model_records = dict(previous._custom_model_records)
        self._custom_model_issue_summaries = previous._custom_model_issue_summaries
        self._custom_model_registry_path = previous._custom_model_registry_path
        self._custom_model_configured_count = previous._custom_model_configured_count

        new_declared_names = {definition.name for definition in self.custom_models}
        non_custom_models = [name for name in self.image_models_to_load if name not in new_declared_names]
        active_offered = sorted(previous.custom_model_ready_names.intersection(previous.image_models_to_load))
        self.image_models_to_load = non_custom_models + active_offered

    @property
    def custom_model_records(self) -> dict[str, ImageGenerationModelRecord]:
        """Return the ready custom records used by parent-side scheduling."""
        return dict(self._custom_model_records)

    @property
    def custom_model_ready_names(self) -> frozenset[str]:
        """Return custom names confirmed usable when this worker process started."""
        return frozenset(self._custom_model_records)

    @property
    def custom_model_issue_summaries(self) -> tuple[str, ...]:
        """Return operator-facing reasons configured custom models were withheld."""
        return self._custom_model_issue_summaries

    @property
    def custom_model_configured_count(self) -> int:
        """Return the number of custom definitions evaluated for this running worker."""
        return self._custom_model_configured_count

    @staticmethod
    def load_custom_models() -> None:
        """Load the custom models from the `custom_models.json` file."""
        cwd = os.getcwd()
        if not os.getenv("HORDELIB_CUSTOM_MODELS") and os.path.exists(f"{cwd}/custom_models.json"):
            os.environ["HORDELIB_CUSTOM_MODELS"] = f"{cwd}/custom_models.json"
            logger.debug(f"HORDELIB_CUSTOM_MODELS: {cwd}/custom_models.json")

    def load_env_vars(self) -> None:
        """Load the environment variables into the config model."""
        from horde_worker_regen.load_env_vars import apply_huggingface_cache_isolation

        # See load_env_vars.py's `def load_env_vars(self) -> None:`
        if self.models_folder_parent and os.getenv("AIWORKER_CACHE_HOME") is None:
            os.environ["AIWORKER_CACHE_HOME"] = self.models_folder_parent
        apply_huggingface_cache_isolation()
        if self.extra_model_directories and os.getenv("AIWORKER_EXTRA_MODEL_DIRECTORIES") is None:
            os.environ["AIWORKER_EXTRA_MODEL_DIRECTORIES"] = os.pathsep.join(self.extra_model_directories)
        if self.horde_url:
            if os.environ.get("AI_HORDE_URL"):
                logger.warning(
                    "AI_HORDE_URL environment variable already set. This will override the value for `horde_url` in "
                    "the config file.",
                )
            else:
                if os.environ.get("AI_HORDE_DEV_URL"):
                    logger.warning(
                        "AI_HORDE_DEV_URL environment variable already set. This will override the value for "
                        "`horde_url` in the config file.",
                    )
                if os.environ.get("AI_HORDE_URL") is None:
                    os.environ["AI_HORDE_URL"] = self.horde_url
                else:
                    logger.warning(
                        "AI_HORDE_URL environment variable already set. This will override the value for `horde_url` "
                        "in the config file.",
                    )

        if self.CIVIT_API_TOKEN is not None:
            os.environ["CIVIT_API_TOKEN"] = self.CIVIT_API_TOKEN

        # AIWORKER_LORA_CACHE_SIZE is consumed by hordelib in megabytes; max_lora_cache_size is gigabytes.
        if self.max_lora_cache_size and os.getenv("AIWORKER_LORA_CACHE_SIZE") is None:
            os.environ["AIWORKER_LORA_CACHE_SIZE"] = str(self.max_lora_cache_size * 1024)

        # The LoRA disk-space floor reaches the manager (in any worker subprocess) in megabytes.
        if os.getenv("AIWORKER_LORA_MIN_DISK_FREE_MB") is None:
            os.environ["AIWORKER_LORA_MIN_DISK_FREE_MB"] = str(round(self.min_lora_disk_free_gb * 1024))

        # The config field is authoritative for large-model loading: the env var is only the transport to
        # the SDK resolver. Because the env var is read process-wide and is never otherwise cleared, setting
        # it only on True would let a stale value (an earlier True run in this process, a TUI reload after
        # True, or an exported shell/Docker value) silently defeat a later `load_large_models: false`. Clear
        # it on False so the config always wins, and surface when a pre-existing value is being overridden.
        if self.load_large_models:
            os.environ["AI_HORDE_MODEL_META_LARGE_MODELS"] = "1"
        elif os.environ.pop("AI_HORDE_MODEL_META_LARGE_MODELS", None) is not None:
            logger.warning(
                "AI_HORDE_MODEL_META_LARGE_MODELS was set but `load_large_models` is false; clearing it so "
                "large models (e.g. Flux, Stable Cascade) are not loaded.",
            )

        # The component-cache budget reaches each GPU child (inference, VAE lane, component lane) through this
        # env var, which they inherit at spawn. Only set it when the operator opted in: None leaves the var
        # unset so hordelib keeps its legacy single-slot cache. An explicit shell/Docker value is left to win.
        if self.component_cache_budget_mb is not None and os.getenv("HORDE_COMPONENT_CACHE_MB") is None:
            os.environ["HORDE_COMPONENT_CACHE_MB"] = str(self.component_cache_budget_mb)

    def save(self, file_path: str) -> None:
        """Save the config model to a file.

        Args:
            file_path (str): The path to the file to save the config model to.
        """
        if self._yaml_loader is None:
            self._yaml_loader = YAML()

        with open(file_path, "w", encoding="utf-8") as f:
            self._yaml_loader.dump(self.model_dump(), f)


# Dynamically add descriptions to the fields of the model
for field_name, field in reGenBridgeData.model_fields.items():
    if field_name in BRIDGE_DATA_FIELD_DESCRIPTIONS:
        field.description = BRIDGE_DATA_FIELD_DESCRIPTIONS[field_name]
