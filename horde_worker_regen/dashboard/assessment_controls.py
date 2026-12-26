"""Shared benchmark selections and explanations for the terminal and local browser."""

import typing

from horde_worker_regen.benchmark.capabilities.capability import CapabilityKind
from horde_worker_regen.benchmark.enums import BenchTier


class _TierToggle(typing.NamedTuple):
    """One selectable model tier as presented in the primary controls."""

    tier: BenchTier
    label: str
    help_text: str
    default: bool


TIER_TOGGLES: tuple[_TierToggle, ...] = (
    _TierToggle(BenchTier.SD15, "SD 1.5", "The smallest and fastest tier. Start with it.", True),
    _TierToggle(BenchTier.SDXL, "SDXL", "Larger checkpoints that need more VRAM than SD 1.5.", True),
    _TierToggle(
        BenchTier.FLUX, "Flux", "Very large (17-20 GB download, 13-16 GB VRAM). Skipped if it does not fit.", False
    ),
    _TierToggle(BenchTier.QWEN, "Qwen", "Very large model. Skipped if it is not downloaded.", False),
    _TierToggle(
        BenchTier.ZIMAGE,
        "Z-Image",
        "Model of about 19 GB. Runs at a fixed 9 steps without hires-fix. Skipped if it is not downloaded.",
        False,
    ),
)
"""The model tiers an operator can select. flux/qwen/zimage default off: they are large and opt-in,
and the ramp pre-flight auto-skips them when the machine cannot hold them."""


class _AxisToggle(typing.NamedTuple):
    """One individually selectable ramp axis as presented in the Advanced panel."""

    axis: CapabilityKind
    label: str
    help_text: str


AXIS_GROUPS: tuple[tuple[str, tuple[_AxisToggle, ...]], ...] = (
    (
        "Concurrency",
        (
            _AxisToggle(
                CapabilityKind.QUEUE_SIZE, "Queue depth", "Preload the next job while one samples (queue_size)."
            ),
            _AxisToggle(CapabilityKind.THREADS, "Thread count", "Run two inference jobs at once (max_threads)."),
            _AxisToggle(CapabilityKind.BATCH, "Batch size", "Sample several images per step (n_iter / max_batch)."),
        ),
    ),
    (
        "Features",
        (
            _AxisToggle(CapabilityKind.HIRES_FIX, "Hires-fix", "A second, upscaled sampling pass."),
            _AxisToggle(
                CapabilityKind.POST_PROCESSING, "Post-processing", "Upscalers and face-fixers on generated images."
            ),
            _AxisToggle(CapabilityKind.CONTROLNET, "Controlnet", "Classic preprocessor controlnet (SD1.5)."),
            _AxisToggle(
                CapabilityKind.QR_CODE, "QR-code controlnet", "The QR-code workflow (the SDXL controlnet path)."
            ),
        ),
    ),
    (
        "Alchemy",
        (
            _AxisToggle(
                CapabilityKind.ALCHEMY_CLIP,
                "CLIP forms",
                "Caption, interrogation and NSFW forms, which run in the safety process.",
            ),
            _AxisToggle(
                CapabilityKind.ALCHEMY_GRAPH,
                "Image forms",
                "Upscale, face-fix and strip-background forms.",
            ),
            _AxisToggle(
                CapabilityKind.ALCHEMY_CONCURRENT, "With image jobs", "Alchemy forms run while image jobs run."
            ),
        ),
    ),
)
"""The per-axis toggles shown in the Advanced panel, grouped by stage for a clear visual hierarchy.

Each axis is independently selectable: deselecting one drops only its levels (see
`LadderOptions.excluded_axes`), so an operator can benchmark, say, post-processing without controlnet."""
