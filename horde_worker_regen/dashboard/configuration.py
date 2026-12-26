"""Shared setup rules and revision-checked dashboard configuration changes.

The native adapter calls these functions off its event loop. The Textual forms share the
field catalogue, identity rules, preset policy, interlocks and versioned YAML writer.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from horde_worker_regen.bridge_data.custom_models import CUSTOM_MODEL_BASELINES, CustomModelDefinition
from horde_worker_regen.dashboard import presets
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerConfigSummary
from horde_worker_regen.tui import config_form as form
from horde_worker_regen.tui.config_form import ConfigField, FieldKind
from horde_worker_regen.tui.config_presets import BUILT_IN_PRESETS, diff_preset, initially_selected
from horde_worker_regen.tui.config_validation import blocks_save, validate_config_interlocks
from horde_worker_regen.tui.model_catalog import ModelInfo, TextModelInfo, friendly_baseline, load_text_models

DEFAULT_API_KEY = "0000000000"
SIMULATION_CONFIG = (
    "api_key: demo-only\ndreamer: true\nnsfw: false\ndreamer_name: Demo Images\n"
    "alchemist_name: Demo Processing\nscribe_name: Demo Text\n"
)
PROCESSING_LABELS = {
    "caption": "Write captions (downloads an extra model)",
    "nsfw": "Check whether an image is adult content",
    "interrogation": "Name objects and tags in an image",
    "post-process": "Upscale and improve images",
    "vectorize": "Turn images into vector graphics",
    "palette": "Extract an image's colours",
    "describe": "Describe an image's properties",
    "aesthetic": "Score how an image looks",
    "annotation": "Annotate images",
}
_PLACEHOLDERS = {
    "api_key": DEFAULT_API_KEY,
    "dreamer_name": form.DREAMER_NAME_RESERVED_DEFAULT,
    "alchemist_name": form.ALCHEMIST_NAME_RESERVED_DEFAULT,
    "scribe_name": form.SCRIBE_NAME_RESERVED_DEFAULT,
}
_SETUP_KEYS = {
    *_PLACEHOLDERS,
    "nsfw",
    "civitai_api_token",
    "dreamer",
    "alchemist",
    "scribe",
    "forms",
    "alchemy_caption_enabled",
    "text_model",
    "max_context_length",
    "max_length",
    "text_backend_managed",
}
_GROUPS = dict(form.CONFIG_SUBTABS) | {"Multi-GPU": ("Multi-GPU",), "Dashboard": ("Dashboard",)}
_SECTIONS = {section for sections in _GROUPS.values() for section in sections}
_SIMPLE_SECTIONS = {
    section for label, sections in form.CONFIG_SUBTABS if label in form.SIMPLE_SUBTABS for section in sections
} | {"Dashboard"}
_FIELDS = {field.key: field for field in form.CONFIG_FIELDS if not field.hidden and field.section in _SECTIONS}
_FIELDS.update({field.key: field for field in form.GPU_GLOBAL_FIELDS})
_FIELDS[form.GPU_OVERRIDES_KEY] = ConfigField(
    form.GPU_OVERRIDES_KEY,
    "Per-card overrides",
    FieldKind.YAML,
    "Multi-GPU",
    "A YAML mapping keyed by card number. For example, 0: {max_threads: 2}. Leave blank to inherit all settings.",
    requires_restart=True,
    risk_level="advanced",
    explicit_default={},
)


def editable_fields() -> Mapping[str, ConfigField]:
    """Return the native editor's key allowlist and common field definitions."""
    return _FIELDS


def setting_aliases(key: str) -> str:
    """Return the same familiar search terms in both settings editors."""
    return _ALIASES.get(key, "")


def reported_settings(config: WorkerConfigSummary) -> dict[str, object]:
    """Expose only nonsecret editable fields actually supplied by the worker."""
    raw = config.model_dump(exclude_unset=True, exclude_none=True)
    raw.pop("custom_models", None)
    if "effective_allow_lora" in raw:
        raw["allow_lora"] = raw["effective_allow_lora"]
    for source, key in (("alchemy_forms", "forms"), ("alchemy_concurrent", "alchemy_allow_concurrent")):
        if source in raw:
            raw[key] = raw[source]
    return {key: raw[key] for key, field in editable_fields().items() if not field.secret and key in raw}


def name_errors(data: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Validate only the names that are sent to the Horde."""
    return form.validate_identity_names(
        str(data.get("dreamer_name") or ""),
        dreamer_enabled=bool(data.get("dreamer", True)),
        alchemist_enabled=bool(data.get("alchemist")),
        alchemist_name=str(data.get("alchemist_name") or ""),
        scribe_enabled=bool(data.get("scribe")),
        scribe_name=str(data.get("scribe_name") or ""),
    )


def _incomplete(data: Mapping[str, Any]) -> bool:
    key = str(data.get("api_key") or "").strip()
    return (
        not key
        or key == DEFAULT_API_KEY
        or not (data.get("dreamer", True) or data.get("alchemist") or data.get("scribe"))
        or bool(name_errors(data))
    )


def can_keep_image_settings(data: Mapping[str, Any]) -> bool:
    """Distinguish a saved image selection from the untouched installer defaults on first launch."""
    models = data.get("models_to_load")
    if not models:
        return False
    if not _incomplete(data) or models != ["top 2"]:
        return True
    template = presets.PRESETS_BY_KIND[presets.PresetKind.ESSENTIALS].features
    return any(data.get(key, default) != default for key, default in template.items())


def is_setup_incomplete(config_path: Path = form.DEFAULT_CONFIG_PATH) -> bool:
    """Return whether the API key, the roles or a worker name still need configuring.

    A missing or unreadable file counts as incomplete.
    """
    try:
        return _incomplete(form.load_config(config_path))
    except (ValueError, OSError, YAMLError):
        return True


_ALIASES = {
    "api_key": "account login credentials key",
    "max_threads": "parallel jobs concurrency threads simultaneous images",
    "max_length": "response generation tokens output length",
    "max_context_length": "prompt tokens input window",
    "queue_size": "pending backlog prefetched jobs",
    "nsfw": "adult mature content safe for work sfw",
    "dreamer": "image generation pictures",
    "alchemist": "process images upscaling interrogation",
    "scribe": "language model llm writing",
    "gpu_device_indices": "device graphics cards gpu selection",
    "allow_lora": "styles adapters",
    "cache_home": "storage downloads directory folder",
    "models_to_load": "offer checkpoints",
    "models_to_skip": "exclude blocklist checkpoints",
    "civitai_api_token": "civitai credentials api key",
    "text_backend_managed": "koboldcpp automatic launch",
}


def _dependency(key: str) -> str | None:
    dependencies = {
        "allow_painting": "allow_img2img",
        "allow_sdxl_controlnet": "allow_controlnet",
        "allow_lora": "civitai_api_token",
        "dreamer_name": "dreamer",
        "alchemist_name": "alchemist",
        "scribe_name": "scribe",
        "forms": "alchemist",
        "alchemy_caption_enabled": "alchemist",
        "text_model": "text_backend_managed",
        "max_context_length": "scribe",
        "max_length": "scribe",
        "models_to_load": "dreamer",
        "models_to_skip": "dreamer",
    }
    return dependencies.get(key)


def _field(field: ConfigField, data: Mapping[str, Any], *, setup: bool) -> dict[str, Any]:
    value = form.current_value(field, data)
    if field.key in _PLACEHOLDERS and value == _PLACEHOLDERS[field.key]:
        value = ""
    configured = bool(value)
    if field.secret:
        value = ""
    elif field.kind == FieldKind.YAML:
        value = form.format_yaml_value(value)
    elif field.key == "nsfw" and setup and str(data.get("api_key") or "").strip() in ("", DEFAULT_API_KEY):
        value = False
    elif field.key == form.GPU_DEVICE_INDICES_KEY:
        value = [str(index) for index in form.read_gpu_device_indices(data)]
    default = field.default()
    if field.kind == FieldKind.YAML:
        default = form.format_yaml_value(default)
    return {
        "default": None if field.secret else default,
        "aliases": setting_aliases(field.key),
        "dependency": _dependency(field.key),
        "key": field.key,
        "yaml_path": ".".join(form.field_yaml_path(field)),
        "label": field.label,
        "kind": field.kind.value,
        "section": field.section,
        "simple": field.section in _SIMPLE_SECTIONS,
        "help": field.help,
        "requires_restart": field.requires_restart,
        "secret": field.secret,
        "configured": configured,
        "minimum": field.minimum,
        "maximum": field.maximum,
        "exclusive_minimum": field.exclusive_minimum,
        "unit": field.unit,
        "choices": list(field.choices),
        "choice_labels": [PROCESSING_LABELS.get(task, task) for task in field.choices]
        if setup and field.key == "forms"
        else list(field.choice_labels),
        "optional": field.optional,
        "risk_level": field.risk_level,
        "value": value,
    }


def _ensure_catalogue() -> None:
    from horde_worker_regen.tui.catalog_cache import CATALOG_CACHE

    if not presets._testing_mode():
        try:
            CATALOG_CACHE.ensure_loaded(want_popularity=True)
        except Exception as error:
            logger.debug("Preset catalogue unavailable ({})", type(error).__name__)


_DEMO_IMAGES = [
    ModelInfo("Demo Landscape", "stable_diffusion_1", False, False, size_on_disk_bytes=2_000_000_000),
    ModelInfo("Demo Portrait XL", "stable_diffusion_xl", False, False, size_on_disk_bytes=6_000_000_000),
    ModelInfo("Demo Illustration XL", "stable_diffusion_xl", False, False, size_on_disk_bytes=6_500_000_000),
]
_DEMO_POPULARITY = {model.name: 100 - index for index, model in enumerate(_DEMO_IMAGES)}
_DEMO_TEXT = [TextModelInfo("Demo Writer", True, size_bytes=3_000_000_000, footprint_mb=4096, context=4096)]


def _plans(*, demo: bool, total_vram_mb: int | None) -> dict[presets.PresetKind, presets.PresetPlan]:
    if demo:
        return presets.build_preset_plans(_DEMO_IMAGES, _DEMO_POPULARITY, None, total_vram_mb=8192)
    _ensure_catalogue()
    catalog, popularity = presets._catalog_state()
    return presets.build_preset_plans(catalog, popularity, presets._catalog_records(), total_vram_mb=total_vram_mb)


def _models(data: Mapping[str, Any]) -> list[TextModelInfo]:
    if presets._testing_mode():
        return []
    try:
        directory = data.get("text_models_dir")
        return [model for model in load_text_models(Path(str(directory)) if directory else None) if model.has_file]
    except Exception as error:
        logger.debug("Text catalogue unavailable ({})", type(error).__name__)
        return []


def text_choices(path: Path, *, demo: bool = False) -> list[str]:
    """Fetch text suggestions only when an operator opens the model field."""
    models = _DEMO_TEXT if demo else _models(form.load_config(path))
    return [model.name for model in models]


def describe(path: Path, *, setup: bool, demo: bool = False) -> dict[str, Any]:
    """Project the selected editor, returning presence flags in place of saved credentials."""
    data, revision = form.load_revision(path)
    cpu_only = not demo and (presets._detect_installed_torch_build() or "").startswith("cpu")
    total_vram_mb = presets._detect_total_vram_mb() if setup and not (demo or cpu_only) else None
    plans = _plans(demo=demo, total_vram_mb=total_vram_mb) if setup else {}
    models = (_DEMO_TEXT if demo else _models(data)) if setup else []
    return {
        "revision": revision,
        "draft_scope": sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:20],
        "incomplete": _incomplete(data),
        "demo": demo,
        "cpu_only": cpu_only,
        "image_recommendation": presets.recommendation_note(total_vram_mb) if setup and not (demo or cpu_only) else "",
        "keep_images": setup and can_keep_image_settings(data),
        "groups": {} if setup else _GROUPS,
        "fields": [
            _field(field, data, setup=setup) for field in _FIELDS.values() if not setup or field.key in _SETUP_KEYS
        ],
        "presets": [
            {
                "id": kind.value,
                "title": presets.PRESETS_BY_KIND[kind].title,
                "offer": presets.PRESETS_BY_KIND[kind].offer,
                "stance": presets.PRESETS_BY_KIND[kind].stance,
                "selectable": plan.selectable,
                "disk": "No models are downloaded during simulation." if demo else plan.disk_sentence(),
                "models": plan.model_names,
            }
            for kind, plan in plans.items()
        ],
        "custom_baselines": [
            {"value": str(baseline), "label": friendly_baseline(str(baseline))} for baseline in CUSTOM_MODEL_BASELINES
        ]
        if not setup
        else [],
        "gpu_fields": [] if setup else [_field(field, data, setup=False) for field in form.GPU_OVERRIDE_FIELDS],
        "text_models": [
            {
                "name": model.name,
                "size_bytes": model.size_bytes,
                "footprint_mb": model.footprint_mb,
                "context": model.context,
                "on_disk": model.on_disk,
            }
            for model in models
        ],
    }


def _overrides(raw: str) -> dict[int, dict[str, object]]:
    try:
        mapping = YAML(typ="safe").load(raw) if raw.strip() else {}
    except (YAMLError, ValueError, TypeError) as error:
        raise ValueError("Check the YAML for per-card overrides.") from error
    if not isinstance(mapping, dict):
        raise ValueError("Per-card overrides must be a mapping.")
    allowed = {field.key: field for field in form.GPU_OVERRIDE_FIELDS}
    result: dict[int, dict[str, object]] = {}
    for index, settings in mapping.items():
        if type(index) is not int or index < 0 or not isinstance(settings, dict) or settings.keys() - allowed.keys():
            raise ValueError("Check the card numbers and supported per-card settings.")
        if settings:
            result[index] = {key: _coerce(allowed[key], value) for key, value in settings.items()}
    return result


def _coerce(field: ConfigField, value: object) -> object:
    if field.kind == FieldKind.BOOL:
        if not isinstance(value, bool):
            raise ValueError(f"{field.label} must be on or off.")
    elif field.kind in (FieldKind.MODEL_LIST, FieldKind.SELECT_MULTI, FieldKind.STR_LIST):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{field.label} must be a list of names.")
        if field.kind == FieldKind.SELECT_MULTI and set(value).difference(field.choices):
            raise ValueError("Choose supported processing tasks.")
        if field.key == form.GPU_DEVICE_INDICES_KEY:
            if any(not item.isdecimal() for item in value) or len({int(item) for item in value}) != len(value):
                raise ValueError("Use each non-negative GPU number only once.")
            return [int(item) for item in value]
    elif field.kind in (FieldKind.INT, FieldKind.FLOAT):
        if value is not None and not isinstance(value, (str, int, float)):
            raise ValueError(f"{field.label} must be numeric.")
    elif not isinstance(value, str):
        raise ValueError(f"{field.label} must be text.")
    elif field.key == form.GPU_OVERRIDES_KEY:
        return _overrides(value)
    return form.coerce_value(field, value)


def _state(data: Mapping[str, Any]) -> dict[str, Any]:
    return {key: form.current_value(field, data) for key, field in _FIELDS.items()}


def _setup_edits(data: Mapping[str, Any], preset_id: object, warnings: list[str], *, demo: bool) -> dict[str, object]:
    if not str(data.get("api_key") or "").strip() or data.get("api_key") == DEFAULT_API_KEY:
        raise ValueError("Enter your AI Horde API key.")
    if not (data.get("dreamer", True) or data.get("alchemist") or data.get("scribe")):
        raise ValueError("Choose at least one contribution.")
    if data.get("scribe") and data.get("text_backend_managed", True):
        model = data.get("text_model")
        if not model or not any(row.name == model for row in (_DEMO_TEXT if demo else _models(data))):
            raise ValueError("Choose a downloadable text model or use Settings for a local model.")
    if not data.get("dreamer", True):
        return {}
    if not demo and (presets._detect_installed_torch_build() or "").startswith("cpu"):
        raise ValueError("This CPU installation supports processing and text generation.")
    if preset_id == "keep" and data.get("models_to_load"):
        return {}
    if not isinstance(preset_id, str) or preset_id not in presets.PresetKind:
        raise ValueError("Choose an image preset.")
    kind = presets.PresetKind(preset_id)
    plan = _plans(demo=demo, total_vram_mb=None if demo else presets._detect_total_vram_mb())[kind]
    if not plan.selectable:
        raise ValueError("The selected preset is unavailable. Check disk space and try another preset.")
    preset = presets.PRESETS_BY_KIND[kind]
    token = bool(str(data.get("civitai_api_token") or "").strip())
    if not token and not demo:
        lora = "LoRA stays off and " if preset.features.get("allow_lora") else ""
        warnings.append(
            f"You have not added a Civitai token, so {lora}any model that needs a Civitai sign-in will not "
            "download. You can add a token later in Settings."
        )
    return presets.image_settings(preset, plan.entries, has_token=token)


def custom_model_draft(yaml_text: str, record: dict[str, str]) -> str:
    """Append a validated single-checkpoint definition to the form, preserving unsaved edits."""
    try:
        definition = CustomModelDefinition.model_validate(record)
    except ValidationError as error:
        raise ValueError("Enter a name, a supported baseline and the checkpoint file path.") from error
    entries = form.coerce_value(_FIELDS["custom_models"], yaml_text)
    if not isinstance(entries, list):
        raise ValueError("Custom models must be a YAML list.")
    if any(item["name"].casefold() == definition.name.casefold() for item in entries):
        raise ValueError("That custom model is already defined. Choose a different name.")
    return form.format_yaml_value([*entries, definition.model_dump(mode="json")])


def _custom_preview(draft: object) -> dict[str, str]:
    if not isinstance(draft, dict) or set(draft) != {"yaml", "record"}:
        raise ValueError("Expected a custom model definition.")
    record = draft["record"]
    if not isinstance(draft["yaml"], str) or not isinstance(record, dict):
        raise ValueError("Check the model details and try again.")
    return {"yaml": custom_model_draft(draft["yaml"], record)}


def _gpu_preview(draft: object) -> dict[str, Any]:
    """Read or change one override in an unsaved per-card form without writing the file."""
    if not isinstance(draft, dict) or not isinstance(draft.get("yaml"), str):
        raise ValueError("Check the per-card configuration.")
    overrides = _overrides(draft["yaml"])
    if "key" in draft:
        index, key = draft.get("device"), draft["key"]
        allowed = {field.key: field for field in form.GPU_OVERRIDE_FIELDS}
        if type(index) is not int or index < 0 or not isinstance(key, str) or key not in allowed:
            raise ValueError("Choose a GPU number and a supported setting.")
        settings = overrides.setdefault(index, {})
        if draft.get("inherit") is True:
            settings.pop(key, None)
        else:
            settings[key] = _coerce(allowed[key], draft.get("value"))
        if not settings:
            del overrides[index]
    return {"yaml": form.format_yaml_value(overrides) if overrides else "", "cards": overrides}


def apply(path: Path, payload: dict[str, Any], *, setup: bool, preview: bool, demo: bool = False) -> dict[str, Any]:
    """Validate a partial form against its saved version and optionally commit changed keys."""
    if not setup and preview and set(payload) == {"revision", "gpu_override"}:
        if form.load_revision(path)[1] != payload["revision"]:
            raise FileExistsError("Settings changed elsewhere. Reload before saving.")
        return _gpu_preview(payload["gpu_override"])
    if not setup and preview and set(payload) == {"revision", "custom_model"}:
        if form.load_revision(path)[1] != payload["revision"]:
            raise FileExistsError("Settings changed elsewhere. Reload before saving.")
        return _custom_preview(payload["custom_model"])
    live = not setup and preview and payload.get("validate") is True
    if live:
        payload = {k: v for k, v in payload.items() if k != "validate"}
    if payload.keys() - {"revision", "changes", "preset", "developer"} or not isinstance(payload.get("changes"), dict):
        raise ValueError("Expected settings and a revision.")
    data, revision = form.load_revision(path)
    if revision != payload.get("revision"):
        raise FileExistsError("Settings changed elsewhere. Reload before saving.")
    if setup and payload.get("preset") == "keep" and not can_keep_image_settings(data):
        raise ValueError("Choose an image preset for this new worker.")
    original = deepcopy(data) if not preview and not demo else None
    issues: list[dict[str, object]] = []
    saved = _state(data)
    existing = frozenset(validate_config_interlocks(saved))
    warnings: list[str] = []
    changed: list[str] = []
    for key, raw in payload["changes"].items():
        field = _FIELDS.get(key)
        if not field or (setup and key not in _SETUP_KEYS):
            raise ValueError("Unsupported setting.")
        if field.risk_level == "dangerous" and payload.get("developer") is not True:
            raise ValueError("Confirm Developer mode before changing this setting.")
        if field.secret and demo:
            if raw:
                raise ValueError("The simulation uses sample credentials. Leave credentials blank.")
            continue
        if field.secret and isinstance(raw, str) and not raw.strip():
            continue
        if isinstance(raw, str) and (field.secret or key in _PLACEHOLDERS):
            raw = raw.strip()
        try:
            value = _coerce(field, raw)
        except ValueError as error:
            if not live:
                raise
            issues.append({"key": key, "message": str(error), "blocking": True})
            continue
        if saved[key] != value:
            form.set_field_value(field, data, value)
            changed.append(key)
    errors = name_errors(data)
    if live:
        issues.extend({"key": key, "message": message, "blocking": True} for key, message in errors)
    elif errors:
        raise ValueError(errors[0][1])
    if setup:
        if "nsfw" not in payload["changes"] and str(saved["api_key"] or "").strip() in ("", DEFAULT_API_KEY):
            data["nsfw"] = False
            if saved["nsfw"]:
                changed.append("nsfw")
        for key, value in _setup_edits(data, payload.get("preset"), warnings, demo=demo).items():
            if form.current_value(_FIELDS[key], data) != value:
                data[key] = value
                changed.append(key)
    for issue in validate_config_interlocks(_state(data)):
        if live:
            issues.append({"key": issue.field_key, "message": issue.message, "blocking": blocks_save(issue, existing)})
        elif blocks_save(issue, existing):
            raise ValueError(issue.message)
        if setup and (issue in existing or issue.field_key == form.MODELS_TO_LOAD_KEY):
            # The preset edits already add a warning about a missing Civitai token, and an issue that the
            # file already had does not come from this setup.
            continue
        warnings.append(issue.message)
    if live:
        return {"issues": issues, "revision": revision}
    if changed and not preview:
        revision = form.save_config(data, path, expected_revision=revision)
        if original is not None:
            from horde_worker_regen.dashboard import history

            recorded = history.record(path, data=original)
            if not history.record(path, data=data) or not recorded:
                warnings.append("Settings saved, but configuration history could not be updated.")
    return {
        "revision": revision,
        "warnings": warnings,
        "changed": changed,
        "restart": [key for key in changed if _FIELDS[key].requires_restart],
    }


def hardware_presets(path: Path) -> list[dict[str, Any]]:
    """Offer the editor's hardware presets for review, omitting credentials and unsupported fields."""
    current = _state(form.load_config(path))
    items = []
    for preset in BUILT_IN_PRESETS:
        rows = []
        for diff in diff_preset(preset, current):
            change = diff.change
            field = _FIELDS.get(change.key)
            if field is None or field.secret:
                continue
            rows.append(
                {
                    "key": change.key,
                    "label": field.label,
                    "current": diff.current_value,
                    "value": change.value,
                    "category": change.category.value,
                    "rationale": change.rationale,
                    "selected": diff.changed and initially_selected(change, current),
                    "changed": diff.changed,
                    "requires_restart": change.requires_restart or field.requires_restart,
                }
            )
        items.append(
            {
                "id": preset.preset_id,
                "label": preset.label,
                "description": preset.description,
                "warnings": list(preset.warnings),
                "changes": rows,
            }
        )
    return items


def image_models(*, demo: bool = False) -> list[dict[str, Any]]:
    """Describe image models without exposing file paths or privileged reference URLs."""
    if demo:
        models, popularity = _DEMO_IMAGES, _DEMO_POPULARITY
    else:
        _ensure_catalogue()
        models, popularity = presets._catalog_state()
    return [
        {
            "name": model.name,
            "baseline": model.baseline,
            "nsfw": model.nsfw,
            "inpainting": model.inpainting,
            "style": model.style,
            "version": model.version,
            "size_bytes": model.size_on_disk_bytes,
            "on_disk": model.on_disk,
            "popularity": (popularity or {}).get(model.name),
        }
        for model in models or []
    ]
