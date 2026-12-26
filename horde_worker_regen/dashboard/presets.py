"""Hardware-aware contribution presets shared by the native and Textual setup flows."""

from __future__ import annotations

import dataclasses
import enum
import os
from typing import TYPE_CHECKING

from horde_worker_regen.tui.formatters import human_bytes, human_mb
from horde_worker_regen.tui.model_catalog import MetaKind, build_meta_instruction
from horde_worker_regen.tui.model_resolution import resolve_effective_models

if TYPE_CHECKING:
    from collections.abc import Mapping

    from horde_model_reference.model_reference_records import GenericModelRecord

    from horde_worker_regen.model_download_plan import DownloadPlan
    from horde_worker_regen.tui.model_catalog import ModelInfo

_SHOWCASE_SDXL_VRAM_MB = 20_000
"""Above this much VRAM the showcase preset offers a second SDXL model rather than one."""


_probed_vram_mb: tuple[int | None] | None = None
"""The probe's answer once it has been asked, wrapped so that a ``None`` reading is still "asked"."""


def _detect_total_vram_mb() -> int | None:
    """Best-effort read of the primary device's total VRAM in MB, or None when unavailable.

    Routes through the out-of-process accelerator probe (backend-agnostic across CUDA/ROCm/XPU/MPS/CPU,
    not NVML) so non-NVIDIA cards size the presets correctly. The probe runs the torch-loading
    enumeration in a subprocess, keeping the TUI process itself torch-free. Any failure or a zero
    reading yields None so the caller falls back to a safe default rather than erroring.

    Spawning that subprocess costs seconds, and the installed VRAM does not change while the dashboard
    runs, so the answer is kept for the life of the process. Callers must still treat this as blocking:
    the first ask pays the full cost. Under the test harness the probe is skipped entirely, matching how
    the other out-of-process work here behaves.
    """
    global _probed_vram_mb
    if _testing_mode():
        return None
    if _probed_vram_mb is not None:
        return _probed_vram_mb[0]
    total_mb: int | None = None
    try:
        from horde_worker_regen.utils.accelerator_probe import probe_accelerators

        accelerators = probe_accelerators()
    except Exception:  # noqa: BLE001 - "no GPU telemetry" is expected, not a crash
        accelerators = []
    if accelerators:
        total_mb = accelerators[0].total_vram_mb or None
    _probed_vram_mb = (total_mb,)
    return total_mb


def _top_n_for_vram(total_mb: int | None) -> int:
    """The default ``top N`` size for a card with *total_mb* of VRAM (None when unknown).

    Bigger cards can comfortably hold more resident models, so they get a larger N; without telemetry we
    cannot tell, so we pick a conservative middle ground the user can change by picking their own models.
    """
    if total_mb is None:
        return 3
    if total_mb >= 20_000:
        return 5
    if total_mb >= 10_000:
        return 3
    return 1


def suggested_default_models() -> list[str]:
    """A VRAM-aware initial model selection, defaulting to a safe ``top N`` popularity meta."""
    return [build_meta_instruction(MetaKind.TOP_N, _top_n_for_vram(_detect_total_vram_mb()))]


def recommendation_note(total_vram_mb: int | None) -> str:
    """Explain the popularity selection without promising that a particular model will fit."""
    if total_vram_mb is None:
        return "Graphics memory is unknown. Recommended uses the default of three popular models."
    count = _top_n_for_vram(total_vram_mb)
    return (
        f"The first graphics device reports {human_mb(total_vram_mb)} of memory. "
        f"Recommended uses that to select {count} popular image model{'s' if count != 1 else ''}. "
        "Individual models may still need more memory."
    )


def _detect_installed_torch_build() -> str | None:
    """The local build tag of the installed torch wheel (e.g. ``cu128``, ``cpu``, ``rocm6.4``).

    Read from package metadata so we never import torch itself, which is slow and would pull a CUDA
    context into the lightweight TUI process. Returns None when torch or its version is not findable.
    """
    try:
        from importlib.metadata import version

        raw = version("torch")
    except Exception:  # noqa: BLE001 - "cannot tell which build" is expected, not a crash
        return None
    _, _, local = raw.partition("+")
    return local or None


def _backend_mismatch_warning(total_vram_mb: int | None) -> str:
    """Explain a CPU-only installation without inferring a graphics card vendor from its memory."""
    if total_vram_mb is None:
        return ""
    build = _detect_installed_torch_build()
    if build is not None and build.startswith("cpu"):
        return (
            "The CPU build of PyTorch is installed. To generate images, rerun the installer and "
            "choose support for your graphics card."
        )
    return ""


def _testing_mode() -> bool:
    """Whether we are running under the test harness, where network-touching work is skipped."""
    return bool(os.environ.get("AI_HORDE_TESTING"))


class PresetKind(enum.StrEnum):
    """The three offered starting points, from smallest footprint to largest."""

    ESSENTIALS = "essentials"
    RECOMMENDED = "recommended"
    SHOWCASE = "showcase"


@dataclasses.dataclass(frozen=True)
class Preset:
    """One offered starting point: what it serves, and the feature stance that goes with it."""

    kind: PresetKind
    title: str
    offer: str
    """One sentence on what choosing this gives the people asking for images."""
    stance: str
    """Plain wording for the kinds of work this preset accepts."""
    features: dict[str, bool]
    """bridgeData feature keys this preset writes."""


PRESETS: tuple[Preset, ...] = (
    Preset(
        kind=PresetKind.ESSENTIALS,
        title="Essentials",
        offer="Start with one popular image model to limit the number of downloads.",
        stance="Accepts plain image requests and finishing touches (upscaling, face fixing).",
        features={"allow_post_processing": True, "allow_lora": False, "allow_controlnet": False},
    ),
    Preset(
        kind=PresetKind.RECOMMENDED,
        title="Recommended",
        offer="Uses recent demand to choose popular image models.",
        stance=(
            "Accepts image requests and finishing touches. A Civitai token also enables LoRA styles, "
            "which download on demand into a separate cache."
        ),
        features={"allow_post_processing": True, "allow_lora": True, "allow_controlnet": False},
    ),
    Preset(
        kind=PresetKind.SHOWCASE,
        title="Showcase",
        offer="Adds the larger SDXL models and the guided (ControlNet) requests that fewer workers accept.",
        stance="Accepts everything the recommended preset does, plus ControlNet work.",
        features={"allow_post_processing": True, "allow_lora": True, "allow_controlnet": True},
    ),
)

PRESETS_BY_KIND: dict[PresetKind, Preset] = {preset.kind: preset for preset in PRESETS}

SUGGESTED_PRESET = PresetKind.RECOMMENDED
"""The preset offered as the default choice."""

FEATURE_KEYS: tuple[str, ...] = ("allow_post_processing", "allow_lora", "allow_controlnet")
"""Every feature key a preset can write, so an unselected stance is written as False rather than left."""


@dataclasses.dataclass(frozen=True)
class PresetPlan:
    """A preset resolved against the catalog and the disk it would need."""

    kind: PresetKind
    entries: list[str]
    """What would be written to ``models_to_load`` (literal names and/or meta commands)."""
    model_names: list[str]
    """The concrete models the entries resolve to, empty when they could not be resolved."""
    resolved: bool
    """Whether the entries could be turned into a concrete model list at all."""
    plan: DownloadPlan | None
    """The disk picture for the resolved models, or None when sizes are unavailable."""

    @property
    def selectable(self) -> bool:
        """Whether this preset can be chosen: its entries are known and nothing proves it will not fit.

        A preset whose preview could not be resolved is still choosable as long as its entries are
        known: the meta-command presets are expanded by the worker itself at startup, so a missing
        catalog only costs the preview, never the choice. Only a preset whose entries are unknown, or
        whose computed download does not fit the volume, is withheld.
        """
        if not self.entries:
            return False
        return self.plan is None or self.plan.fits

    def disk_sentence(self) -> str:
        """A one-line statement of what this preset costs on disk, honest about what is unknown."""
        if not self.resolved:
            return "The model list for this preset is not available yet."
        if self.plan is None:
            return "Download sizes are unavailable until the model list loads."
        free = "an unknown amount" if self.plan.free_disk_bytes is None else human_bytes(self.plan.free_disk_bytes)
        qualifier = "at least " if not self.plan.sizes_complete else "about "
        sentence = (
            f"Needs {qualifier}{human_bytes(self.plan.to_download_bytes)} downloaded. The models drive has {free} free"
        )
        if not self.plan.fits:
            return f"{sentence}, {human_bytes(self.plan.shortfall_bytes)} too little."
        return f"{sentence}."


def _catalog_state() -> tuple[list[ModelInfo] | None, dict[str, int] | None]:
    """Return the cached model catalog and usage stats without ever touching the network."""
    from horde_worker_regen.tui.catalog_cache import CATALOG_CACHE

    snapshot = CATALOG_CACHE.snapshot()
    return snapshot.catalog, snapshot.popularity


def _catalog_records() -> Mapping[str, GenericModelRecord] | None:
    """Return the loaded model reference records, or None when nothing is loaded yet."""
    from horde_worker_regen.tui.model_catalog import cached_image_records

    try:
        return cached_image_records()
    except Exception:  # noqa: BLE001 - sizing is enrichment; a page without it is still usable
        return None


def _download_plan(model_names: list[str], records: Mapping[str, GenericModelRecord]) -> DownloadPlan:
    """Price a concrete model list against the model volume."""
    from horde_worker_regen.model_download_plan import compute_download_plan

    return compute_download_plan(model_names, records)


def _most_used_sdxl(catalog: list[ModelInfo], popularity: dict[str, int], count: int) -> list[str]:
    """The ``count`` most-requested SDXL models in the catalog, in popularity order."""
    sdxl = {model.name for model in catalog if model.baseline == "stable_diffusion_xl"}
    ranked = sorted(popularity.items(), key=lambda item: item[1], reverse=True)
    return [name for name, _uses in ranked if name in sdxl][:count]


def preset_entries(
    kind: PresetKind,
    catalog: list[ModelInfo] | None,
    popularity: dict[str, int] | None,
    total_vram_mb: int | None,
) -> list[str] | None:
    """The ``models_to_load`` entries a preset would write, or None when they cannot be determined.

    Essentials and Recommended are popularity meta commands, the same instruction the worker expands at
    startup, so they stay correct as the horde's model usage moves. Showcase names its SDXL models
    literally because no meta command expresses "the most-requested SDXL models"; that literal choice
    needs the catalog and the usage stats, so it is the one preset that can be undeterminable.
    """
    top_n = _top_n_for_vram(total_vram_mb)
    if kind is PresetKind.ESSENTIALS:
        return [build_meta_instruction(MetaKind.TOP_N, 1)]
    if kind is PresetKind.RECOMMENDED:
        return [build_meta_instruction(MetaKind.TOP_N, top_n)]
    if catalog is None or popularity is None:
        return None
    wanted = 2 if (total_vram_mb or 0) >= _SHOWCASE_SDXL_VRAM_MB else 1
    sdxl = _most_used_sdxl(catalog, popularity, wanted)
    if not sdxl:
        return None
    return [build_meta_instruction(MetaKind.TOP_N, top_n), *sdxl]


def build_preset_plans(
    catalog: list[ModelInfo] | None,
    popularity: dict[str, int] | None,
    records: Mapping[str, GenericModelRecord] | None,
    *,
    total_vram_mb: int | None,
) -> dict[PresetKind, PresetPlan]:
    """Resolve every preset and price it, degrading to "unknown" rather than failing.

    Args:
        catalog: The image-model catalog, or None when it has not loaded.
        popularity: Model-name to last-month usage count, or None when the stats have not loaded.
        records: The model reference records used for sizing, or None when unavailable.
        total_vram_mb: The detected VRAM, which sizes the recommended and showcase selections.

    Returns:
        A plan per preset. A plan with ``resolved`` False could not name its models; one with a None
        ``plan`` named them but could not price them.
    """
    plans: dict[PresetKind, PresetPlan] = {}
    for preset in PRESETS:
        entries = preset_entries(preset.kind, catalog, popularity, total_vram_mb)
        if entries is None:
            plans[preset.kind] = PresetPlan(preset.kind, [], [], resolved=False, plan=None)
            continue
        names = resolve_preset_models(entries, catalog, popularity)
        if names is None:
            plans[preset.kind] = PresetPlan(preset.kind, entries, [], resolved=False, plan=None)
            continue
        download_plan = None
        if records is not None:
            try:
                download_plan = _download_plan(names, records)
            except Exception:  # noqa: BLE001 - an unpriceable preset is still a choosable one
                download_plan = None
        plans[preset.kind] = PresetPlan(preset.kind, entries, names, resolved=True, plan=download_plan)
    return plans


def resolve_preset_models(
    entries: list[str],
    catalog: list[ModelInfo] | None,
    popularity: dict[str, int] | None,
) -> list[str] | None:
    """Expand preset entries to the concrete models the worker would load, or None when it cannot.

    Uses the same expansion the Config tab shows, so the page's model list and its disk figure describe
    what the worker will really do with the entries being written.
    """
    result = resolve_effective_models(entries, [], catalog, load_large_models=False, popularity=popularity)
    if not result.catalog_loaded or result.needs_resolve:
        return None
    return [row.name for row in result.included]


def image_settings(preset: Preset, entries: list[str], *, has_token: bool) -> dict[str, object]:
    """Return image-only edits, withholding LoRA until a token is available."""
    settings: dict[str, object] = {key: preset.features.get(key, False) for key in FEATURE_KEYS}
    if not has_token:
        settings["allow_lora"] = False
    settings["models_to_load"] = entries
    return settings
