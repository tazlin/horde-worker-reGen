"""Import-light save-time validation for the TUI config editor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from horde_worker_regen.tui.config_form import CONFIG_FIELDS


class ConfigValidationSeverity(StrEnum):
    """How strongly a config validation finding should affect save."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class ConfigValidationIssue:
    """One config validation finding tied to a field key."""

    field_key: str
    message: str
    severity: ConfigValidationSeverity


_META_PREFIXES = ("top", "bottom", "all")


def blocks_save(issue: ConfigValidationIssue, saved_issues: frozenset[ConfigValidationIssue]) -> bool:
    """Whether an interlock finding blocks the save: an error the pending edits introduce.

    An error the file already has is not made worse by this save, and refusing the save would strand an
    operator who cannot fix it from here, such as a missing Civitai token on a remote dashboard, which
    withholds the token field. Such an error is reported beside the warnings instead.
    """
    return issue.severity is ConfigValidationSeverity.ERROR and issue not in saved_issues


def _field_default(key: str) -> Any:  # noqa: ANN401 - defaults are heterogeneous by field kind
    """The value a form field takes when the key is absent from the file, read from the field's own row."""
    return next(field for field in CONFIG_FIELDS if field.key == key).default()


def _bool(config: dict[str, Any], key: str) -> bool:
    """Return a config boolean, treating absent/None as false."""
    return bool(config.get(key))


def _int(config: dict[str, Any], key: str, default: int = 0) -> int:
    """Return a config integer, falling back when the value is not parseable."""
    try:
        return int(config.get(key, default))
    except (TypeError, ValueError):
        return default


def _str(config: dict[str, Any], key: str) -> str:
    """Return a config string with whitespace trimmed."""
    return str(config.get(key) or "").strip()


def _list(config: dict[str, Any], key: str) -> list[str]:
    """Return a normalized list of strings from a list-like config value."""
    value = config.get(key)
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _uses_meta_command(entries: list[str]) -> bool:
    """Whether any model entry uses a TOP/BOTTOM/ALL meta selector."""
    for entry in entries:
        lowered = entry.strip().lower()
        if any(lowered == prefix or lowered.startswith(prefix + " ") for prefix in _META_PREFIXES):
            return True
    return False


def _pinned_names(config: dict[str, Any]) -> list[str]:
    """Return non-empty model names from the structured model-pool pin list."""
    value = config.get("model_pool_pinned")
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if name:
            names.append(name)
    return names


def validate_config_interlocks(config: dict[str, Any]) -> list[ConfigValidationIssue]:
    """Return config interlock errors and warnings for the raw TUI state."""
    issues: list[ConfigValidationIssue] = []

    def error(field_key: str, message: str) -> None:
        issues.append(ConfigValidationIssue(field_key, message, ConfigValidationSeverity.ERROR))

    def warning(field_key: str, message: str) -> None:
        issues.append(ConfigValidationIssue(field_key, message, ConfigValidationSeverity.WARNING))

    if _bool(config, "allow_painting") and not _bool(config, "allow_img2img"):
        error("allow_painting", "Allow inpainting requires Allow img2img.")

    if _bool(config, "allow_sdxl_controlnet") and not _bool(config, "allow_controlnet"):
        error("allow_sdxl_controlnet", "Allow SDXL ControlNet requires Allow ControlNet.")

    if _str(config, "dedicated_post_processing") == "off" and _bool(config, "allow_post_processing"):
        error("dedicated_post_processing", "Post-processing lane mode 'off' also disables offered post-processing.")

    models_to_load = _list(config, "models_to_load")
    civitai_token = _str(config, "civitai_api_token")
    # LoRA jobs and the image model list serve only image generation; the worker clears the model list when
    # the dreamer role is off, so a text- or alchemy-only worker is never asked for a token it cannot use.
    if _bool(config, "dreamer") and not civitai_token:
        if _bool(config, "allow_lora"):
            error("allow_lora", "Offering LoRA jobs requires a CivitAI API token.")
        # A warning, not an error: the worker downloads without a token, and only a selected model hosted
        # on Civitai behind a login fails. Which models a popularity rule picks changes with the horde's usage.
        if _uses_meta_command(models_to_load):
            warning(
                "models_to_load",
                "TOP/BOTTOM/ALL model load rules can pick Civitai-hosted models. Those that require a login "
                "will not download without a CivitAI API token.",
            )

    if not _bool(config, "dreamer") and not _bool(config, "alchemist") and not _bool(config, "scribe"):
        error(
            "dreamer",
            "Enable Dreamer image generation, Alchemist or Scribe. The worker cannot serve jobs with all roles off.",
        )

    # The horde routes a text request only to a worker whose advertised context holds it, and a request
    # that fits no worker is accepted and left waiting rather than refused. The bridge default is small
    # enough that a scribe left on it is passed over by most text work, which the operator only ever sees
    # as a worker that pops nothing.
    context_default = _field_default("max_context_length")
    if _bool(config, "scribe") and _int(config, "max_context_length", context_default) <= context_default:
        warning(
            "max_context_length",
            f"Max context length is the default of {context_default}. The horde only sends this worker "
            "requests that fit the advertised context, so it will receive little text work. Raise it to what the "
            "model and card can hold.",
        )

    if _bool(config, "extra_slow_worker"):
        if _bool(config, "high_performance_mode"):
            error("extra_slow_worker", "Extra slow worker forces High performance mode off.")
        if _bool(config, "moderate_performance_mode"):
            error("extra_slow_worker", "Extra slow worker forces Moderate performance mode off.")
        if _int(config, "queue_size") > 0:
            error("extra_slow_worker", "Extra slow worker forces Preload queue slots to 0.")
        if _int(config, "max_threads", 1) > 1:
            error("extra_slow_worker", "Extra slow worker forces Concurrent image jobs to 1.")
        if _int(config, "preload_timeout", 150) < 150:
            error("extra_slow_worker", "Extra slow worker forces Preload timeout to at least 150 seconds.")

    skipped = {entry.casefold() for entry in _list(config, "models_to_skip")}
    duplicated = [entry for entry in models_to_load if entry.casefold() in skipped]
    if duplicated:
        error("models_to_skip", f"Models to load also appears in Models to skip: {', '.join(duplicated)}.")

    pinned = _pinned_names(config)
    pinned_by_lower = {name.casefold(): name for name in pinned}
    skipped_pins = [name for lowered, name in pinned_by_lower.items() if lowered in skipped]
    if skipped_pins:
        error(
            "model_pool_pinned",
            f"Pinned models also appear in Models to skip: {', '.join(skipped_pins)}.",
        )
    if models_to_load and not _uses_meta_command(models_to_load):
        load_names = {name.casefold() for name in models_to_load}
        ineligible_pins = [name for lowered, name in pinned_by_lower.items() if lowered not in load_names]
        if ineligible_pins:
            error(
                "model_pool_pinned",
                "Pinned models must also be present in the explicit Models to load list: "
                f"{', '.join(ineligible_pins)}.",
            )

    pool_enabled = _bool(config, "model_pool_enabled")
    if _bool(config, "max_throughput_mode") and not pool_enabled:
        warning(
            "model_pool_enabled",
            "The demand-following pool preset is on, but Enable model pool is explicitly off. The explicit "
            "setting wins, so the preset cannot seat models.",
        )
    if pinned and not pool_enabled:
        warning("model_pool_pinned", "Pinned models have no effect while Enable model pool is off.")
    if pool_enabled and not _bool(config, "model_pool_ranker_enabled") and not pinned:
        warning(
            "model_pool_ranker_enabled",
            "The model pool cannot select models without a demand ranker or pinned models.",
        )
    seats = _int(config, "model_pool_seats")
    if seats > 0 and len(pinned) > seats:
        warning(
            "model_pool_pinned",
            f"There are {len(pinned)} pinned models for {seats} seat(s). Models with higher affinity get seats first.",
        )

    if _bool(config, "gpu_sampling_lease_enabled") and _bool(config, "unload_models_from_vram_often"):
        warning(
            "gpu_sampling_lease_enabled",
            "GPU sampling lease is counterproductive with Unload VRAM often because there is no staged residency.",
        )

    slots = config.get("gpu_sampling_lease_slots")
    if _bool(config, "gpu_sampling_lease_enabled") and slots is not None:
        try:
            if int(slots) < _int(config, "max_threads", 1):
                warning(
                    "gpu_sampling_lease_slots",
                    "Sampling lease slots below concurrent jobs leaves configured concurrency unused.",
                )
            elif int(slots) > _int(config, "max_threads", 1):
                warning(
                    "gpu_sampling_lease_slots",
                    "Sampling lease slots above concurrent jobs are clamped to Max threads at runtime.",
                )
        except (TypeError, ValueError):
            pass

    if not _bool(config, "enable_vram_budget"):
        budget_defaults = {
            "vram_reserve_mb": 2048,
            "ram_reserve_mb": 4096,
            "whole_card_exclusive_residency": True,
            "post_processing_fault_breaker_enabled": True,
        }
        for key, default in budget_defaults.items():
            if key in config and config.get(key) != default:
                warning(key, "This setting has no effect while Enable VRAM budget is off.")

    if not _bool(config, "alchemist"):
        alchemy_defaults = {
            "forms": [],
            "alchemy_caption_enabled": False,
            "alchemy_allow_concurrent": True,
            "alchemy_max_concurrency": 1,
            "alchemy_vram_headroom_mb": 2000,
            "alchemy_ram_headroom_mb": 2048,
        }
        for key, default in alchemy_defaults.items():
            if key in config and config.get(key) != default:
                warning(key, "This alchemy setting has no effect while Enable alchemist is off.")

    if _bool(config, "load_large_models") and _bool(config, "safety_on_gpu"):
        warning(
            "safety_on_gpu",
            "Very large models often need Safety on GPU disabled to free its CUDA context.",
        )

    return issues
