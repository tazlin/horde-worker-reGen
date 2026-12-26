"""Curated bridgeData.yaml field catalog plus light (ruamel) read/write for the config editor.

The editor works on the raw YAML, not ``reGenBridgeData``, so the TUI parent stays free of the heavy
``horde_sdk`` import chain. Comments and untouched keys are preserved; authoritative schema validation
happens worker-side when the worker reloads the file (errors surface in the Logs view). Field help,
bounds, and grouping come from bridgeData_template.yaml and the SDK's field constraints.

Fields that are obsolete or marked "Currently unused in reGen" are intentionally omitted: showing
controls that do nothing would mislead, not help.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import io
import math
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

from filelock import FileLock
from horde_model_reference.text_backend_names import TEXT_BACKENDS
from pydantic import TypeAdapter, ValidationError
from ruamel.yaml import YAML

from horde_worker_regen.bridge_data.custom_models import CustomModelDefinition
from horde_worker_regen.compute_mode import TextBackendAccelerator
from horde_worker_regen.process_management.models.download_scheduler import DownloadPriorityPolicy

DEFAULT_CONFIG_PATH = Path("bridgeData.yaml")

# YAML key names for the two model-list fields the dedicated editor handles.
MODELS_TO_LOAD_KEY = "models_to_load"
MODELS_TO_SKIP_KEY = "models_to_skip"

# Alchemy forms a worker may offer (template spelling, hyphenated).
ALCHEMY_FORMS = (
    "caption",
    "nsfw",
    "interrogation",
    "post-process",
    "vectorize",
    "palette",
    "describe",
    "aesthetic",
    "annotation",
)

DEDICATED_POST_PROCESSING_CHOICES = ("auto", "on", "off")

# The values of ``WholeCardClaimPolicy``. Kept as literals so this module does not import the enum's module,
# which loads the scheduler. A drift test (tests/tui/test_config_fields.py) pins them to the enum.
WHOLE_CARD_CLAIM_POLICY_CHOICES = ("always", "when_it_pays")
WHOLE_CARD_CLAIM_POLICY_LABELS = ("Always", "Only when it pays")

# Derived from the scheduler's own enum (a stdlib/loguru-only module, so the TUI stays import-light)
# rather than retyped, so a new policy cannot go missing from the editor.
DOWNLOAD_PRIORITY_POLICY_CHOICES = tuple(policy.value for policy in DownloadPriorityPolicy)

# Derived from the enums that own these vocabularies (the horde's backend names, and the install's
# compute-path token) so a backend or path added there reaches the editor without a second edit.
TEXT_BACKEND_CHOICES = tuple(backend.value for backend in TEXT_BACKENDS)
TEXT_BACKEND_ACCELERATOR_CHOICES = tuple(accelerator.value for accelerator in TextBackendAccelerator)

# The reserved placeholder names shipped in bridgeData_template.yaml. The horde rejects a worker that
# tries to register under one (names are unique horde-wide), so the editor must require the operator to
# replace them. Kept as literals here so this module stays free of the heavy reGenBridgeData import; a
# drift guard (tests/tui/test_config_form_defaults.py) pins them to the model's real field defaults.
DREAMER_NAME_RESERVED_DEFAULT = "An Awesome Dreamer"
ALCHEMIST_NAME_RESERVED_DEFAULT = "An Awesome Alchemist"
SCRIBE_NAME_RESERVED_DEFAULT = "An Awesome Scribe"

# Kept import-light on purpose: importing bridge_data.data_model here pulls the SDK into the TUI process.
# A drift test pins this presentation bundle to the authoritative runtime bundle.
MAX_THROUGHPUT_MODE_EFFECTIVE_VALUES: dict[str, object] = {
    "model_pool_enabled": True,
    "model_pool_ranker_enabled": True,
    "model_pool_download_budget_gb": 50.0,
}
"""Effective editor values inherited from ``max_throughput_mode`` when a pool field is absent."""


class FieldKind(enum.StrEnum):
    """How a config field is edited and coerced."""

    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STR = "str"
    SELECT = "select"
    """A fixed set of single-selectable string choices."""
    STR_LIST = "str_list"
    MODEL_LIST = "model_list"
    """A models_to_load/skip list, edited via the dedicated model-list control."""
    SELECT_MULTI = "select_multi"
    """A fixed set of multi-selectable string choices (e.g. alchemy forms)."""
    YAML = "yaml"
    """A raw YAML value edited in a text area and parsed on save."""


class FieldPicker(enum.StrEnum):
    """A browse-and-choose modal a STR field offers beside its input.

    The input stays the authority on the saved value, so a field with a picker is still editable by
    hand: the modal is a way to find a name, not a second source of truth.
    """

    TEXT_MODEL = "text_model"
    """The text-generation catalogue, filtered to the models a file is on offer for."""


# Sentinel for "no explicit default declared" so that a legitimate falsy explicit default
# (False, 0, "") is still honored. The kind-based fallback only applies when this is unchanged.
_UNSET: Any = object()


def format_number(value: float) -> str:
    """Render a numeric bound without a trailing ``.0`` (so a float field shows ``512`` not ``512.0``)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@dataclasses.dataclass(frozen=True)
class ConfigField:
    """One editable bridgeData field: its YAML key, presentation, and edit semantics."""

    key: str
    label: str
    kind: FieldKind
    section: str
    help: str = ""
    requires_restart: bool = False
    secret: bool = False
    minimum: float | None = None
    exclusive_minimum: bool = False
    """Whether ``minimum`` is an excluded lower bound instead of an allowed value."""
    maximum: float | None = None
    unit: str = ""
    choices: tuple[str, ...] = ()
    choice_labels: tuple[str, ...] = ()
    """The words a SELECT field shows for each of ``choices``, in the same order. Empty shows each choice as the
    config file writes it."""
    optional: bool = False
    """Whether a blank value is meaningful (the field is nullable: blank/None means 'unset').

    A numeric field with a model default of ``None`` (e.g. ``gpu_sampling_lease_slots``, where None means
    "track max_threads") must be saveable while empty, so its coercion maps a blank or ``None`` entry to
    ``None`` (removing the key) rather than rejecting it as a non-number. Only affects INT/FLOAT fields.
    """
    explicit_default: Any = _UNSET
    """The worker's real default when the key is absent, when it differs from the kind-based fallback.

    The editor shows this as the field's value when the YAML omits the key, so the displayed value
    matches what the worker (``reGenBridgeData``) would actually use. Required because the kind-based
    fallback (BOOL->False, INT->minimum) silently disagrees with model fields that default True or to a
    non-minimum number, which would mislead the operator. Enforced against the model by
    ``tests/tui/test_config_form_defaults.py``.
    """
    picker: FieldPicker | None = None
    """The browse-and-choose modal this STR field offers, or None when it is typed by hand only."""
    hidden: bool = False
    """Whether the field stays in the catalog but is omitted from the operator-facing editor."""
    risk_level: str = "normal"
    """Operator-facing risk tier: normal, advanced, or dangerous."""
    preset_category: str = ""
    """Category used by preset previews when this field is changed."""
    yaml_only_reason: str = ""
    """Why a meaningful config field remains YAML-only or hidden."""
    yaml_parent: str = ""
    """When set, the field's value lives nested under ``data[yaml_parent][leaf]`` instead of at ``data[key]``.

    The leaf name is derived from ``key`` by stripping the ``{yaml_parent}_`` prefix, so a field with
    ``key='model_pool_seats'`` and ``yaml_parent='model_pool'`` round-trips to ``model_pool.seats`` in the
    YAML while keeping a flat, DOM-safe widget id (a dotted key cannot be a Textual widget id). This lets the
    flat editor present a nested Pydantic sub-model's scalars (the ``model_pool`` block) without a separate
    nested-widget path.
    """

    def default(self) -> Any:  # noqa: ANN401 - heterogeneous defaults by kind
        """The value used when the key is absent from the file."""
        if self.explicit_default is not _UNSET:
            return self.explicit_default
        if self.kind is FieldKind.BOOL:
            return False
        if self.kind is FieldKind.FLOAT:
            return float(self.minimum) if self.minimum is not None else 0.0
        if self.kind is FieldKind.INT:
            return int(self.minimum) if self.minimum is not None else 0
        if self.kind in (FieldKind.STR_LIST, FieldKind.MODEL_LIST, FieldKind.SELECT_MULTI):
            return []
        if self.kind is FieldKind.YAML:
            return []
        if self.kind is FieldKind.SELECT and self.choices:
            return self.choices[0]
        return ""


# Section order is the display order within each subtab.
SECTIONS = (
    "Dashboard",
    "Connection",
    "Identity",
    "Roles",
    "Workload policy",
    "Throughput",
    "Memory & performance",
    "Content & safety",
    "Features",
    "LoRA",
    "Models",
    "Model pool",
    "Model downloads",
    "Alchemist",
    "Scribe",
    "Logs",
    "Timeouts",
    "Retry & scheduling",
    "VRAM budget",
    "Post-processing budget",
    "Exclusive residency",
    "Unservable model breaker",
    "Self-maintenance",
    "GPU sampling lease",
    "Other",
    "Dry-run",
)

# Sub-tab grouping for the config editor: each tab bundles related sections so no single page
# requires long scrolling. Order is the tab order; "Models" is its own tab (the unified panel).
SIMPLE_SUBTABS: frozenset[str] = frozenset(
    {"Essentials", "Models", "Content", "Features", "Alchemy", "Text", "LoRA & Downloads"},
)
"""Sub-tab labels offered in the Simple experience.

These include the decisions a contributor makes about their own worker: its identity, the models and forms
it offers, and the content it accepts. Alchemy belongs here because an alchemist is a worker role in the
same sense a dreamer is; its role switch, name, and offered forms answer the same questions the dreamer
settings on Essentials and Features do, and Simple is the level an alchemist lands in by default. Text
follows the same reasoning for the scribe, whose normal-tier fields are its role switch, its name and
which model it serves; the tuning its backend takes is tiered out of this level per field.

LoRA & Downloads belongs here for a different reason: bandwidth, cache size and the disk floor decide
how much of a contributor's machine the worker consumes, which they have a direct stake in whatever they
know about inference.

The remaining pages are tuning surfaces. Their settings are interpretable only alongside the
measurements that would justify changing them, so this level does not offer them. The Dashboard page is
always offered, since it is the route to a fuller view.
"""


CONFIG_SUBTABS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Essentials", ("Connection", "Identity", "Roles")),
    ("Models", ("Models", "Workload policy")),
    ("Model pool", ("Model pool",)),
    ("Throughput", ("Throughput", "Memory & performance")),
    ("Content", ("Content & safety",)),
    ("Features", ("Features",)),
    ("LoRA & Downloads", ("LoRA", "Model downloads")),
    ("Alchemy", ("Alchemist",)),
    ("Text", ("Scribe",)),
    ("Timeouts", ("Timeouts", "Retry & scheduling")),
    (
        "Advanced",
        (
            "VRAM budget",
            "Post-processing budget",
            "Exclusive residency",
            "Unservable model breaker",
            "Self-maintenance",
            "GPU sampling lease",
            "Logs",
            "Stats",
            "Other",
        ),
    ),
    # ("Developer", ("Dry-run",)),
)

SECTION_GUIDANCE: dict[str, str] = {
    "Throughput": "Bounds are enforced (max_threads 1–16, queue_size 0–4, max_batch 1–20, max_power 1–512). "
    "See the suggested values per GPU tier in the README. These fields together decide how many inference "
    "processes the worker spawns (roughly queue_size + max_threads per card). The live estimate below "
    "updates as you edit. queue_size is capped to 3 once max_threads >= 2, and "
    "extra_slow_worker (in the Memory & performance section of this tab) forces max_threads to 1 and "
    "queue_size to 0. Extra-slow mode leaves the standby setting unchanged.",
    "Memory & performance": "high_performance_mode overrides moderate_performance_mode when both are on, and "
    "each shortens the job timeout (high = 1/3, moderate = 1/2 of the default). extra_slow_worker overrides "
    "both, disables them, and clamps concurrency (max_threads 1, queue_size 0, preload_timeout >= 150).",
    "Features": "Some features depend on others: inpainting is forced off unless img2img is allowed, and "
    "SDXL ControlNet requires ControlNet, which also requires img2img. Enabling a dependent feature without "
    "its prerequisite has no effect.",
    "Models": "Edit the load/skip rules below. The panel previews which models will load and "
    "their disk cost. Press Resolve to expand 'top N' / 'bottom N' commands (needs usage stats).",
    "Workload policy": "These settings shape the model set produced by the load/skip rules, and whether a very "
    "large model that earns less than your other models is asked for alone while it holds the card. Presets may "
    "replace the model list. Review the preset diff before saving.",
    "Model pool": "The fixed model pool biases work toward a small set of logical seats. A seat is an advertising "
    "commitment, and the runtime panels separately show whether its model is resident. This can reduce model "
    "swaps when the horde has demand for resident seats. Leave it off (the default) to advertise "
    "the normal eligible model set without a persistent seat bias. Turn it on when fewer model swaps matter "
    "more than serving the broadest mix of models. These fields "
    "match the Insights and Overview 'Model pool' panels (seats, bench, the fixed and free lanes, rotation, "
    "rescue, download admission). The demand-following preset enables a ranker-fed pool and permits up to 50 GB "
    "of declared-size download admission for the session. Review that allowance before enabling it.",
    "Model downloads": "Controls background download behaviour. The Downloads tab has a live pause/resume "
    "toggle. downloads_paused here sets the default at worker startup.",
    "LoRA": "Offering LoRA jobs downloads resources on demand and requires a CivitAI API token. Without a token, "
    "the editor blocks saving LoRA on because many LoRAs and popular checkpoints cannot be fetched.",
    "Alchemist": "Alchemy is a separate worker role (interrogation / post-processing), distinct from LoRA. "
    "Enabling it serves alchemy jobs alongside (or instead of) image generation.",
    "Scribe": "A scribe serves text-generation jobs through a separate backend program. It can run on its own "
    "or alongside the other worker roles. The worker runs and supervises the backend for you, downloading it "
    "if needed. Turn 'Worker runs the backend' off to connect to a backend you run yourself.",
    "Timeouts": "ADVANCED. Most users should leave every field on this tab at its default. "
    "The defaults are tuned for the common case. Wrong values here make the watchdog kill healthy jobs or "
    "leave hung jobs running too long. Only adjust if you understand the specific symptom "
    "you are addressing (e.g. Flux killed on its first step: raise inference_first_step_timeout). "
    "All values are in seconds.",
    "VRAM budget": "ADVANCED. Most users should leave every field on this tab at its default. "
    "These settings control how the scheduler prevents multi-process GPU over-commit (the cause of "
    "out-of-memory crashes). Wrong values can cause repeated out-of-memory faults or permanently "
    "hold back jobs that could run on the card. Only adjust if you have diagnosed a specific "
    "budget-related problem in the logs.",
    "Post-processing budget": "ADVANCED. Leave these at their defaults unless you have diagnosed a "
    "post-processing (upscale/face-fix) VRAM problem. They guard the VRAM peak that lands after sampling, "
    "which a dispatch-time check cannot see. None has any effect unless the VRAM budget is enabled.",
    "GPU sampling lease": "The lease serializes denoising loops so spare processes can stage their next pipeline "
    "in parallel. Counterproductive with unload_models_from_vram_often (no staged residency to overlap). "
    "Changes to these fields require a worker restart.",
    "Logs": "Automatic log cleanup runs at startup only. Set both values to 0 to keep logs indefinitely.",
    "Stats": "Structured stats export (.horde_worker_regen/stats) plus its startup retention and autozip. "
    "Enable export to write a machine-readable per-session stream for offline analysis. Cleanup and "
    "compression run at startup only. Set both retention values to 0 to keep stats indefinitely.",
    "Dry-run": "Testing flags that skip real GPU work. All fields here require a worker restart. "
    "Do not enable these on a production worker.",
}

# Curated against bridgeData_template.yaml key names (note: dreamer_name, allow_painting, cache_home).
CONFIG_FIELDS: list[ConfigField] = [
    # Dashboard
    ConfigField(
        "dashboard_web_host",
        "Web dashboard address",
        FieldKind.STR,
        "Dashboard",
        "Address used by the browser dashboard when launched without --host. 127.0.0.1 keeps it on this "
        "machine. 0.0.0.0 serves it to your whole network without authentication. Applies the next time the "
        "dashboard is launched.",
        explicit_default="127.0.0.1",
        risk_level="advanced",
    ),
    ConfigField(
        "dashboard_web_port",
        "Web dashboard port",
        FieldKind.INT,
        "Dashboard",
        "Port the browser dashboard binds when launched without --port. Applies the next time the "
        "dashboard is launched.",
        minimum=1,
        maximum=65535,
        explicit_default=8000,
        risk_level="advanced",
    ),
    # Connection
    ConfigField(
        "api_key",
        "API key",
        FieldKind.STR,
        "Connection",
        "Your AI Horde API key (register at aihorde.net/register).",
        requires_restart=True,
        secret=True,
    ),
    ConfigField(
        "horde_url",
        "Horde URL",
        FieldKind.STR,
        "Connection",
        "The horde API base URL. Leave default unless using a custom horde.",
        requires_restart=True,
        risk_level="advanced",
    ),
    ConfigField(
        "priority_usernames",
        "Priority usernames",
        FieldKind.STR_LIST,
        "Connection",
        "Usernames whose requests to prioritise (one per line). Your own is always included.",
    ),
    # Identity
    ConfigField(
        "dreamer_name",
        "Dreamer name",
        FieldKind.STR,
        "Identity",
        "Unique horde-wide name for the image worker. Do not use the default.",
        requires_restart=True,
    ),
    # Throughput
    ConfigField(
        "max_threads",
        "Concurrent image jobs",
        FieldKind.INT,
        "Throughput",
        "max_threads: image jobs that may sample at the same time. Each one spawns a full inference process.",
        requires_restart=True,
        minimum=1,
        maximum=16,
    ),
    ConfigField(
        "queue_size",
        "Preload queue slots",
        FieldKind.INT,
        "Throughput",
        "queue_size: extra jobs held locally so another can start as soon as a sampler frees. Each slot "
        "adds a process to the plan. Even at zero, a timed standby job is possible when enabled.",
        requires_restart=True,
        minimum=0,
        maximum=4,
        explicit_default=1,
    ),
    ConfigField(
        "standby_job_when_busy",
        "Request a standby job",
        FieldKind.BOOL,
        "Throughput",
        "When every lane is busy, request one job shortly before a lane frees, even with zero preload slots. "
        "This can reduce idle time without adding a process. Turn off to avoid waiting behind a slow job. "
        "Applies per card with separate intake or once across the shared queue.",
        explicit_default=True,
    ),
    ConfigField(
        "max_batch",
        "Max batch size",
        FieldKind.INT,
        "Throughput",
        "The maximum number of images per job. A batch is sampled in one pass, so a larger one takes longer "
        "and needs more VRAM. Ensure you can generate max_batch images at half your max_power.",
        minimum=1,
        maximum=20,
    ),
    ConfigField(
        "max_power",
        "Max resolution",
        FieldKind.INT,
        "Throughput",
        "Max resolution = 64*64*8*max_power px (8=512², 32=1024²). Higher needs more VRAM.",
        minimum=1,
        maximum=512,
        explicit_default=8,
    ),
    # Memory & performance
    ConfigField(
        "high_performance_mode",
        "High performance mode",
        FieldKind.BOOL,
        "Memory & performance",
        "Fill the local queue much faster (24 GB+ cards).",
    ),
    ConfigField(
        "moderate_performance_mode",
        "Moderate performance mode",
        FieldKind.BOOL,
        "Memory & performance",
        "Fill the queue somewhat faster (12–16 GB cards). Overridden by high_performance_mode.",
    ),
    ConfigField(
        "unload_models_from_vram_often",
        "Unload VRAM often",
        FieldKind.BOOL,
        "Memory & performance",
        "Aggressively free VRAM between jobs. Recommended for cards under 16 GB.",
        explicit_default=True,
    ),
    ConfigField(
        "comfy_smart_memory",
        "Comfy smart memory (deprecated)",
        FieldKind.BOOL,
        "Memory & performance",
        "Deprecated and inert: VRAM residency is decided per dispatch by the scheduler. Use "
        "legacy_comfy_vram_unload in bridgeData.yaml to restore the old flag-based regime.",
        requires_restart=True,
    ),
    ConfigField(
        "very_fast_disk_mode",
        "Very fast disk mode",
        FieldKind.BOOL,
        "Memory & performance",
        "Load multiple models from disk at once. Requires a very fast disk and causes high disk usage.",
    ),
    ConfigField(
        "cycle_process_on_model_change",
        "Cycle process on model change",
        FieldKind.BOOL,
        "Memory & performance",
        "End an inference process that holds one model and start a new process in its place when it has to "
        "load a different model. Ending the process returns all of its RAM and VRAM to the system. Every "
        "model switch then waits for a process to start.",
    ),
    ConfigField(
        "extra_slow_worker",
        "Extra slow worker",
        FieldKind.BOOL,
        "Memory & performance",
        "For very slow cards (<0.1 mps/s). Triples timeouts. Requesters can choose to skip slow workers.",
    ),
    ConfigField(
        "limit_max_steps",
        "Limit max steps",
        FieldKind.BOOL,
        "Memory & performance",
        "Only take jobs below the model's average step count (good for slow workers).",
    ),
    # Content & safety
    ConfigField(
        "nsfw", "Allow NSFW", FieldKind.BOOL, "Content & safety", "Serve NSFW requests.", explicit_default=True
    ),
    ConfigField(
        "censor_nsfw", "Censor NSFW", FieldKind.BOOL, "Content & safety", "Censor NSFW images even when nsfw is true."
    ),
    ConfigField(
        "blacklist",
        "Prompt blacklist",
        FieldKind.STR_LIST,
        "Content & safety",
        "Reject jobs whose prompt contains any of these words (one per line).",
    ),
    ConfigField(
        "censorlist",
        "Censor list",
        FieldKind.STR_LIST,
        "Content & safety",
        "Always censor these words, even if nsfw is true (one per line).",
    ),
    ConfigField(
        "allow_unsafe_ip",
        "Allow unsafe IPs",
        FieldKind.BOOL,
        "Content & safety",
        "Allow requests from behind VPNs/proxies.",
        explicit_default=True,
    ),
    ConfigField(
        "require_upfront_kudos",
        "Require upfront kudos",
        FieldKind.BOOL,
        "Content & safety",
        "Only serve users who can pay the kudos upfront (excludes anonymous).",
    ),
    # Features
    ConfigField(
        "safety_on_gpu",
        "Safety on GPU",
        FieldKind.BOOL,
        "Features",
        "Run the CSAM/NSFW CLIP check on GPU (~1.2 GB VRAM). Recommended for 12 GB+.",
        requires_restart=True,
    ),
    ConfigField(
        "allow_img2img",
        "Offer img2img jobs",
        FieldKind.BOOL,
        "Features",
        "Accept jobs that supply a source image.",
        explicit_default=True,
    ),
    ConfigField(
        "allow_painting",
        "Offer inpainting jobs",
        FieldKind.BOOL,
        "Features",
        "Accept inpainting jobs (forced off if img2img is off).",
    ),
    ConfigField(
        "allow_post_processing",
        "Offer post-processing jobs",
        FieldKind.BOOL,
        "Features",
        "Accept upscaling / face-fixing / other post-gen features.",
    ),
    ConfigField(
        "dedicated_post_processing",
        "Post-processing lane mode",
        FieldKind.SELECT,
        "Features",
        "Whether to run the dedicated post-processing lane: auto follows served work, on always runs it, "
        "off disables the lane and post-processing work.",
        requires_restart=True,
        choices=DEDICATED_POST_PROCESSING_CHOICES,
        explicit_default="auto",
    ),
    ConfigField(
        "enable_pipeline_disaggregation",
        "Pipeline disaggregation",
        FieldKind.BOOL,
        "Other",
        "Experimental. Route eligible SD1.5/SDXL txt2img/img2img/remix jobs through disaggregated stages: a "
        "text-encode service, UNet-only sampling, a dedicated VAE lane, and the post-processing lane. "
        "Ineligible jobs fall back to the whole-job path.",
        requires_restart=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "allow_controlnet",
        "Allow ControlNet",
        FieldKind.BOOL,
        "Features",
        "Accept ControlNet jobs. Uses extra RAM/VRAM and requires img2img.",
    ),
    ConfigField(
        "allow_sdxl_controlnet",
        "Allow SDXL ControlNet",
        FieldKind.BOOL,
        "Features",
        "Accept SDXL ControlNet/transparency jobs. Uses extra RAM/VRAM and requires allow_controlnet.",
    ),
    ConfigField(
        "aesthetic_scoring_enabled",
        "Aesthetic scoring",
        FieldKind.BOOL,
        "Features",
        "Attach a LAION aesthetic score to every image as metadata. Near-free (reuses the safety CLIP "
        "embed). Independent of offering the 'aesthetic' alchemy form. One-time predictor download.",
        explicit_default=True,
    ),
    # LoRA
    ConfigField(
        "allow_lora",
        "Offer LoRA jobs",
        FieldKind.BOOL,
        "LoRA",
        "Accept LoRA jobs. Downloads files as needed. Set civitai_api_token. Requires fast internet.",
    ),
    ConfigField(
        "civitai_api_token",
        "Civitai API token",
        FieldKind.STR,
        "LoRA",
        "Token for downloading civitai resources (LoRAs/TIs, and many popular models).",
        secret=True,
    ),
    ConfigField(
        "max_lora_cache_size",
        "LoRA cache size",
        FieldKind.INT,
        "LoRA",
        "Gigabytes of LoRAs to keep cached (minimum 10).",
        minimum=10,
        maximum=2048,
        unit="GB",
    ),
    ConfigField(
        "min_lora_disk_free_gb",
        "Min LoRA disk free",
        FieldKind.FLOAT,
        "LoRA",
        "Keep at least this many GB free on the LoRA cache disk (fractions allowed). Below it, the "
        "worker evicts old LoRAs to make room and stops offering LoRAs if it still can't clear the "
        "floor. 0 disables.",
        minimum=0,
        maximum=512,
        unit="GB",
        explicit_default=1.0,
    ),
    ConfigField(
        "purge_loras_on_download",
        "Purge unknown LoRAs",
        FieldKind.BOOL,
        "LoRA",
        "Delete LoRAs not in the reference when download_models runs (also removes custom ones).",
    ),
    # Models (rendered as ModelManagerView by config_editor.py)
    ConfigField(
        "models_to_load",
        "Models to load",
        FieldKind.MODEL_LIST,
        "Models",
        "Models to offer: concrete names and/or meta commands like 'top 5'.",
    ),
    ConfigField(
        "models_to_skip",
        "Models to skip",
        FieldKind.MODEL_LIST,
        "Models",
        "Models to exclude from a meta selection. This setting only removes models.",
    ),
    ConfigField(
        "load_large_models",
        "Include very large models in TOP/ALL",
        FieldKind.BOOL,
        "Models",
        "Include Flux/Cascade in ALL/TOP meta commands (otherwise excluded by size).",
    ),
    ConfigField(
        "only_models_on_disk",
        "Only offer downloaded models",
        FieldKind.BOOL,
        "Models",
        "Only offer models already downloaded. Models missing from disk are excluded and are not downloaded.",
    ),
    ConfigField(
        "custom_models",
        "Custom models",
        FieldKind.YAML,
        "Workload policy",
        "Optional YAML list of custom model records. Each entry needs name, baseline, and filepath.",
        requires_restart=True,
        risk_level="advanced",
        explicit_default=[],
    ),
    ConfigField(
        "whole_card_claim_policy",
        "Hold the card for low-earning models",
        FieldKind.SELECT,
        "Workload policy",
        "While a very large model has the card to itself, the worker can ask the horde for that model only, so "
        "jobs for other models do not push it off the card. The worker measures what each model earns. With "
        "Only when it pays, the default, a model that earns clearly less than your other models does not get "
        "this. The worker then asks for your other models while that model holds the card, and asks for it again "
        "a set number of seconds after its jobs finish. With Always, the "
        "worker asks only for the model that holds the card, whatever it earns. Changing this restarts the "
        "earning figures on the Stats tab.",
        choices=WHOLE_CARD_CLAIM_POLICY_CHOICES,
        choice_labels=WHOLE_CARD_CLAIM_POLICY_LABELS,
        explicit_default="when_it_pays",
    ),
    ConfigField(
        "whole_card_claim_always_models",
        "Always hold the card for these models",
        FieldKind.STR_LIST,
        "Workload policy",
        "Models, by name, that the worker asks for alone while they hold the card, whatever they earn. Use it "
        "for a model you serve on purpose even though it pays less than your other models.",
    ),
    ConfigField(
        "whole_card_low_earning_return_seconds",
        "Seconds a low-earning model stays out after its jobs finish",
        FieldKind.INT,
        "Workload policy",
        "While a very large model that earns less than your other models holds the card, the worker stops asking "
        "the horde for it. Its jobs already taken finish, and the worker asks for it again this many seconds "
        "later. It is asked for sooner when the horde has no other work, or when the worker has none. A longer "
        "wait gives more of the card to your better-paid models and serves fewer jobs for that model. A shorter "
        "wait serves it more often, and jobs for other models can wait behind its jobs again each time.",
        minimum=1,
        unit="s",
        explicit_default=180,
        risk_level="advanced",
    ),
    # Model pool
    ConfigField(
        "max_throughput_mode",
        "Demand-following pool preset (50 GB admission)",
        FieldKind.BOOL,
        "Model pool",
        "Aggressive convenience preset: enables the pool and demand ranker and permits 50 GB of declared-size "
        "automatic-download admission per session. It can reduce model swaps when selected seats stay resident, "
        "but does not guarantee higher throughput. Applied only where an individual model_pool field below is "
        "absent, so an explicit value always wins. Inherited values are shown directly in the form.",
        risk_level="advanced",
    ),
    ConfigField(
        "model_pool_enabled",
        "Enable model pool",
        FieldKind.BOOL,
        "Model pool",
        "Commit the worker to a bounded set of logical seats and shape some pops toward their models. A seat is not "
        "a residency guarantee: memory pressure and scheduling may leave it cold, which the runtime panels show. "
        "A free lane still reaches models outside the seat set. Off by default, which leaves model selection "
        "unchanged.",
        yaml_parent="model_pool",
    ),
    ConfigField(
        "model_pool_seats",
        "Seats to hold",
        FieldKind.INT,
        "Model pool",
        "How many seated models to hold. 0 (the default) means auto: one seat per inference process. Seating more "
        "models than you have inference processes guarantees that some seats cannot have a dedicated resident "
        "process, so keep this at or below your inference-process count unless you want that trade.",
        minimum=0,
        maximum=64,
        yaml_parent="model_pool",
        explicit_default=0,
    ),
    ConfigField(
        "model_pool_ranker_enabled",
        "Enable demand ranker",
        FieldKind.BOOL,
        "Model pool",
        "Fill unpinned seats using a score based on demand and expected earnings on this card. "
        "Enabled by default. Turn it off to use only pinned models.",
        yaml_parent="model_pool",
        explicit_default=True,
    ),
    ConfigField(
        "model_pool_rotation_minutes",
        "Rotation window",
        FieldKind.FLOAT,
        "Model pool",
        "Minutes before a seated model can be replaced by a model with a higher score for demand and expected "
        "earnings. A pin's affinity extends this window. Lower values change models more often. "
        "Higher values keep the same models longer.",
        minimum=0.0,
        exclusive_minimum=True,
        unit="min",
        yaml_parent="model_pool",
        explicit_default=60.0,
    ),
    ConfigField(
        "model_pool_min_dwell_minutes",
        "Minimum dwell",
        FieldKind.FLOAT,
        "Model pool",
        "Minutes a freshly-seated model is held before any rotation or demotion may unseat it.",
        minimum=0.0,
        unit="min",
        yaml_parent="model_pool",
        explicit_default=10.0,
    ),
    ConfigField(
        "model_pool_rescue_enabled",
        "Enable rescue seat",
        FieldKind.BOOL,
        "Model pool",
        "Lend one seat, for a limited time, to the most-starved model (one with a very high requester wait), so "
        "this worker is more likely to offer it. Off by default. It never displaces a manual pin and takes at most "
        "one seat.",
        yaml_parent="model_pool",
    ),
    ConfigField(
        "model_pool_rescue_eta_seconds",
        "Rescue starvation wait",
        FieldKind.FLOAT,
        "Model pool",
        "The requester wait (seconds) at or above which a model counts as starved enough to warrant the borrowed "
        "rescue seat. Only consulted when rescue is enabled.",
        minimum=0.0,
        exclusive_minimum=True,
        unit="s",
        yaml_parent="model_pool",
        explicit_default=10000.0,
    ),
    ConfigField(
        "model_pool_rescue_window_minutes",
        "Rescue seat window",
        FieldKind.FLOAT,
        "Model pool",
        "Minutes a rescued model holds its borrowed seat before it is released back to the ranker. Only consulted "
        "when rescue is enabled.",
        minimum=0.0,
        exclusive_minimum=True,
        unit="min",
        yaml_parent="model_pool",
        explicit_default=15.0,
    ),
    ConfigField(
        "model_pool_demand_poll_seconds",
        "Demand poll interval",
        FieldKind.FLOAT,
        "Model pool",
        "How often (seconds) the pool refreshes its live demand ranking. The minimum is 60, to limit load on "
        "the horde's demand endpoint. A stale reading freezes rotations.",
        minimum=60.0,
        unit="s",
        yaml_parent="model_pool",
        explicit_default=90.0,
    ),
    ConfigField(
        "model_pool_download_budget_gb",
        "Auto-download admission budget",
        FieldKind.FLOAT,
        "Model pool",
        "Maximum total size in GB for automatic downloads during this session. Each request counts against "
        "this limit at the full size listed in the model reference. The count does not measure disk usage or "
        "bandwidth and is not reduced after failure. 0 prevents ranker-selected automatic downloads. Models "
        "already configured or pinned remain governed by their normal download rules.",
        minimum=0.0,
        unit="GB",
        yaml_parent="model_pool",
        explicit_default=0.0,
    ),
    ConfigField(
        "model_pool_pinned",
        "Pinned models (structured YAML)",
        FieldKind.YAML,
        "Model pool",
        "Models you pin into seats yourself, as a YAML list of {name, affinity} entries. Affinity is a bias. A "
        "higher value fills its seat earlier, extends its rotation window and strengthens it in a re-contest. A "
        "sufficiently stronger candidate can still take the seat. Enter one list item per model, for example "
        "`- name: Deliberate` followed by an optional `  affinity: 0.8`. Affinity must be greater than 0 and at "
        "most 1. Duplicate and contradictory pins are blocked before save.",
        yaml_parent="model_pool",
        explicit_default=[],
    ),
    # Model downloads
    ConfigField(
        "cache_home",
        "Models folder",
        FieldKind.STR,
        "Model downloads",
        "Where models are stored. Leave blank to use the installer/data-dir default.",
        requires_restart=True,
    ),
    ConfigField(
        "downloads_paused",
        "Pause downloads",
        FieldKind.BOOL,
        "Model downloads",
        "Hold background model downloads at startup. Overridable live from the Downloads tab.",
    ),
    ConfigField(
        "download_rate_limit_kbps",
        "Download rate limit",
        FieldKind.INT,
        "Model downloads",
        "Cap background downloads to this many KB/s (0 = unlimited). Enforced at 16 MB granularity.",
        minimum=0,
        maximum=100000,
        unit="KB/s",
        explicit_default=0,
    ),
    ConfigField(
        "download_connections_per_file",
        "Connections per file",
        FieldKind.INT,
        "Model downloads",
        "Connections used to fetch a single large file (1 = single stream). A big checkpoint is split "
        "across this many ranged connections to raise its download rate. Small files use one stream. "
        "WARNING: a multi-connection download CANNOT resume. If interrupted, the whole file restarts "
        "from scratch. Set this to 1 on a slow/unreliable connection to keep resumable downloads.",
        minimum=1,
        maximum=8,
        explicit_default=4,
    ),
    ConfigField(
        "download_max_parallel_downloads",
        "Max parallel downloads",
        FieldKind.INT,
        "Model downloads",
        "How many model downloads may run at once across all hosts (1 = fully sequential). Parallelised "
        "across distinct hosts, so a fresh install fetches from civitai/huggingface concurrently.",
        minimum=1,
        maximum=16,
        explicit_default=4,
    ),
    ConfigField(
        "download_priority_policy",
        "Download queue order",
        FieldKind.SELECT,
        "Model downloads",
        "serve_first fetches the safety models and one image model before the rest, so the worker can start "
        "serving sooner. The parallel policy uses request order. Change this while running from the Downloads tab.",
        choices=DOWNLOAD_PRIORITY_POLICY_CHOICES,
        explicit_default=DownloadPriorityPolicy.SERVE_FIRST.value,
    ),
    ConfigField(
        "download_per_host_concurrency",
        "Per-host concurrency",
        FieldKind.INT,
        "Model downloads",
        "How many downloads to the same host may run at once (1 = one connection per host). Raise above 1 "
        "only if a single host can serve several files to you at full speed.",
        minimum=1,
        maximum=8,
        explicit_default=1,
    ),
    ConfigField(
        "extra_model_directories",
        "Extra model directories",
        FieldKind.STR_LIST,
        "Model downloads",
        "Additional directories to search for already-downloaded models (one path per line). "
        "Each must be laid out like the primary model folder. New downloads always go to the primary root.",
        requires_restart=True,
    ),
    # Alchemist
    ConfigField(
        "dreamer",
        "Enable dreamer (image generation)",
        FieldKind.BOOL,
        "Roles",
        "Serve image-generation jobs. Turn this off to keep another role without image generation. A "
        "CPU-only install never serves image generation, whatever this is set to. The alchemist and scribe "
        "roles still run there.",
        requires_restart=True,
        explicit_default=True,
    ),
    ConfigField(
        "alchemist",
        "Enable alchemist",
        FieldKind.BOOL,
        "Alchemist",
        "Also serve alchemy (interrogation/post-process) jobs alongside image generation.",
    ),
    ConfigField(
        "alchemist_name",
        "Alchemist name",
        FieldKind.STR,
        "Alchemist",
        "Unique horde-wide name for the alchemist worker.",
        requires_restart=True,
    ),
    ConfigField(
        "forms",
        "Alchemy forms",
        FieldKind.SELECT_MULTI,
        "Alchemist",
        "Which alchemy forms to offer (defaults to all when empty).",
        choices=ALCHEMY_FORMS,
    ),
    ConfigField(
        "alchemy_caption_enabled",
        "Enable captioning",
        FieldKind.BOOL,
        "Alchemist",
        "Allow BLIP captioning. Loads BLIP and uses extra RAM/VRAM.",
    ),
    ConfigField(
        "alchemy_allow_concurrent",
        "Alchemy concurrent",
        FieldKind.BOOL,
        "Alchemist",
        "Allow alchemy alongside image jobs (vs only when the image queue is empty).",
        explicit_default=True,
    ),
    ConfigField(
        "alchemy_max_concurrency",
        "Alchemy concurrency",
        FieldKind.INT,
        "Alchemist",
        "Max alchemy forms in flight at once.",
        minimum=1,
        maximum=16,
    ),
    ConfigField(
        "alchemy_vram_headroom_mb",
        "Alchemy VRAM floor",
        FieldKind.INT,
        "Alchemist",
        "The lowest VRAM cost (MB) the worker assumes for one alchemy form. A form is popped only when the "
        "card's free VRAM, less what in-flight work has already claimed, covers the larger of this and the "
        "median measured cost of recent forms. Higher holds alchemy back more often. Lower risks running out "
        "of VRAM beside image jobs.",
        minimum=0,
        maximum=49152,
        unit="MB",
        explicit_default=2000,
    ),
    ConfigField(
        "alchemy_ram_headroom_mb",
        "Alchemy RAM floor",
        FieldKind.INT,
        "Alchemist",
        "Minimum free RAM (MB) before popping an alchemy form. Like the VRAM floor, it keeps "
        "alchemy from pushing a memory-resident worker into paging.",
        minimum=0,
        maximum=49152,
        unit="MB",
        explicit_default=2048,
    ),
    # Scribe
    ConfigField(
        "scribe",
        "Enable scribe (text generation)",
        FieldKind.BOOL,
        "Scribe",
        "Serve text-generation jobs. They run in a backend program rather than in this worker's "
        "inference processes, so a scribe can be combined with any other role or run on its own.",
    ),
    ConfigField(
        "scribe_name",
        "Scribe name",
        FieldKind.STR,
        "Scribe",
        "Unique horde-wide name for the scribe worker. Each role registers as a separate worker, so this "
        "must differ from the dreamer and alchemist names.",
    ),
    ConfigField(
        "text_model",
        "Text model",
        FieldKind.STR,
        "Scribe",
        "Model to load in the backend: a catalogue name or a local file path. Click Choose to browse the catalogue. "
        "A catalogued model is downloaded to the text models folder once and checked against its digest. "
        "A file path is used directly. "
        "Applies when the worker runs the backend.",
        requires_restart=True,
        picker=FieldPicker.TEXT_MODEL,
    ),
    ConfigField(
        "text_backend_kind",
        "Text backend",
        FieldKind.SELECT,
        "Scribe",
        "Which backend program serves text jobs. It also decides how the advertised model name is "
        "prefixed. koboldcpp is the one the worker can launch today. If you select a backend it cannot launch "
        "yet, no backend is started and the worker logs an error listing the ones it can launch.",
        requires_restart=True,
        choices=TEXT_BACKEND_CHOICES,
        explicit_default=TEXT_BACKENDS.koboldcpp.value,
    ),
    ConfigField(
        "text_backend_managed",
        "Worker runs the backend",
        FieldKind.BOOL,
        "Scribe",
        "Let the worker obtain the backend, start it, relaunch it if it exits, and stop it on shutdown. "
        "Turn it off to attach to a backend you run yourself at the attached backend URL.",
        requires_restart=True,
        explicit_default=True,
    ),
    ConfigField(
        "max_length",
        "Max tokens per generation",
        FieldKind.INT,
        "Scribe",
        "The maximum number of tokens to generate per job. The worker advertises the smaller of this "
        "and the backend's limit. The derived generation timeout is computed from this value.",
        requires_restart=True,
        minimum=1,
        maximum=16384,
        explicit_default=80,
    ),
    ConfigField(
        "max_context_length",
        "Max context length",
        FieldKind.INT,
        "Scribe",
        "The maximum combined length of a prompt and generated text, in tokens. The worker advertises the "
        "smaller of this and the backend's limit. The horde never sends a request that needs more than this, "
        "so the default of 1024 reaches very little work. A managed backend is launched with this much "
        "context per text thread, and that context costs VRAM.",
        requires_restart=True,
        minimum=1,
        maximum=16384,
        explicit_default=1024,
    ),
    ConfigField(
        "text_model_name",
        "Advertised model name",
        FieldKind.STR,
        "Scribe",
        "Advertise the model under this name instead of the resolved one. Use the name from the text model "
        "reference (author/Model). Use it for a local file with a different name from the model reference "
        "or for an attached backend that reports an unrecognised model name. Leave the "
        "backend prefix off. The worker adds it.",
        requires_restart=True,
        risk_level="advanced",
    ),
    ConfigField(
        "text_models_dir",
        "Text models folder",
        FieldKind.STR,
        "Scribe",
        "Folder for downloaded text models. Leave blank to put them beside the image weights in "
        "the model cache. A local model file is read directly and is not copied here. "
        "Applies when the worker runs the backend.",
        requires_restart=True,
        risk_level="advanced",
    ),
    ConfigField(
        "text_backend_executable",
        "Backend program",
        FieldKind.STR,
        "Scribe",
        "A backend program to launch instead of the pinned release the worker would obtain: a build of "
        "your own, a newer upstream release, or a backend the worker cannot yet provision. A .py path is "
        "a source checkout's entry script and is run by the worker's Python interpreter. Applies when the "
        "worker runs the backend.",
        requires_restart=True,
        risk_level="advanced",
    ),
    ConfigField(
        "kai_url",
        "Attached backend URL",
        FieldKind.STR,
        "Scribe",
        "Where the backend you run yourself listens. Applies when 'Worker runs the backend' is off. A "
        "managed backend is reached on its loopback port instead.",
        explicit_default="http://localhost:5000",
        risk_level="advanced",
    ),
    ConfigField(
        "text_backend_password",
        "Attached backend password",
        FieldKind.STR,
        "Scribe",
        "The password a backend you run yourself requires, sent with every request. Blank sends none. "
        "Applies when 'Worker runs the backend' is off, since a managed backend is started on loopback "
        "with no password set.",
        requires_restart=True,
        secret=True,
        risk_level="advanced",
    ),
    ConfigField(
        "text_backend_port",
        "Backend port",
        FieldKind.INT,
        "Scribe",
        "Loopback port the managed backend listens on. The worker refuses to launch onto a port "
        "something else still holds, because a backend that survived a previous run is the usual holder. "
        "Applies when the worker runs the backend.",
        requires_restart=True,
        minimum=1,
        maximum=65535,
        explicit_default=5001,
        risk_level="advanced",
    ),
    ConfigField(
        "text_gpu_layers",
        "Backend GPU layers",
        FieldKind.INT,
        "Scribe",
        "Amount of the model to load on the card, in the backend's unit (layers, "
        "for llama.cpp-based backends). A large value means the whole model. 0 keeps it on the CPU. "
        "Applies when the worker runs the backend.",
        requires_restart=True,
        minimum=0,
        explicit_default=99,
        risk_level="advanced",
    ),
    ConfigField(
        "text_gpu_device_index",
        "Backend GPU device index",
        FieldKind.INT,
        "Scribe",
        "The stable device index of the card used by the managed backend. Blank picks the driven card with the "
        "most free VRAM at launch and shares it with image generation. Naming a card on a multi-GPU host "
        "dedicates it to text, and image generation stops using that card. On a single-card host the card "
        "stays shared whatever is set here. Applies when the worker runs the backend.",
        requires_restart=True,
        minimum=0,
        optional=True,
        explicit_default=None,
        risk_level="advanced",
    ),
    ConfigField(
        "text_backend_accelerator",
        "Backend compute path",
        FieldKind.SELECT,
        "Scribe",
        "Compute backend for managed text generation. 'auto' uses the backend selected "
        "during installation: an NVIDIA build runs text on CUDA, an AMD build on Vulkan, a CPU build on the CPU. Set "
        "it explicitly when text should differ from the install, as on a text-only worker installed with "
        "the CPU build whose card should still serve text. Applies when the worker runs the backend.",
        requires_restart=True,
        choices=TEXT_BACKEND_ACCELERATOR_CHOICES,
        explicit_default=TextBackendAccelerator.AUTO.value,
        risk_level="advanced",
    ),
    ConfigField(
        "text_threads",
        "Concurrent text jobs",
        FieldKind.INT,
        "Scribe",
        "How many text generations the managed backend is launched able to run at once, and the thread "
        "count advertised on a text pop. Throughput per generation falls as this rises, so raise it only "
        "after measuring it on the model you serve. Separate from Concurrent image jobs, which sizes GPU "
        "inference lanes in this worker's child processes.",
        minimum=1,
        maximum=16,
        explicit_default=1,
        risk_level="advanced",
    ),
    ConfigField(
        "text_generation_timeout_seconds",
        "Text generation timeout",
        FieldKind.FLOAT,
        "Scribe",
        "Seconds to wait for one generation before abandoning it and faulting the job. Blank derives the "
        "deadline from Max tokens per generation at a slow-hardware floor. Set it when the backend is "
        "slower than that floor (a large model on a small card), or when jobs should be given up on "
        "sooner.",
        minimum=0,
        exclusive_minimum=True,
        unit="s",
        optional=True,
        explicit_default=None,
        risk_level="dangerous",
    ),
    ConfigField(
        "text_stall_seconds",
        "Text stall timeout",
        FieldKind.FLOAT,
        "Scribe",
        "Seconds without a single token arriving before a generation is abandoned and the job faulted. "
        "The backend streams generated text, so a gap this long is a backend that stopped rather than one "
        "that is slow. The generation timeout stays the outer limit. The first token after the backend "
        "starts is exempt, because a cold backend spends seconds warming up.",
        minimum=0,
        exclusive_minimum=True,
        unit="s",
        explicit_default=30.0,
        risk_level="dangerous",
    ),
    # Timeouts
    ConfigField(
        "process_timeout",
        "Job timeout",
        FieldKind.INT,
        "Timeouts",
        "Max seconds a job may run before being killed. High-performance mode divides this by 3. "
        "Moderate mode divides it by 2.",
        minimum=15,
        maximum=3600,
        unit="s",
        explicit_default=300,
        risk_level="dangerous",
    ),
    ConfigField(
        "post_process_timeout",
        "Post-process timeout",
        FieldKind.INT,
        "Timeouts",
        "Max seconds for upscaling / face-fixing before the job is killed.",
        minimum=15,
        maximum=600,
        unit="s",
        explicit_default=120,
        risk_level="dangerous",
    ),
    ConfigField(
        "preload_timeout",
        "Preload timeout",
        FieldKind.INT,
        "Timeouts",
        "Max seconds to load a model from disk into VRAM before the process is killed.",
        minimum=15,
        maximum=600,
        unit="s",
        explicit_default=150,
        risk_level="dangerous",
    ),
    ConfigField(
        "inference_step_timeout",
        "Step timeout",
        FieldKind.INT,
        "Timeouts",
        "Max seconds a single sampling step may make no progress before the slot is killed as hung.",
        minimum=15,
        maximum=60,
        unit="s",
        explicit_default=20,
        risk_level="dangerous",
    ),
    ConfigField(
        "inference_first_step_timeout",
        "First step timeout",
        FieldKind.INT,
        "Timeouts",
        "Wider grace for the first sampling step, which also covers the cold work before it "
        "(streaming a large model, prompt encoding). Raise if Flux is killed on its first step.",
        minimum=15,
        maximum=600,
        unit="s",
        explicit_default=90,
        risk_level="dangerous",
    ),
    ConfigField(
        "contended_step_timeout",
        "Contended step timeout",
        FieldKind.INT,
        "Timeouts",
        "Wider per-step grace for legitimate but heartbeat-silent heavy work: co-residence contention, "
        "hires-fix second pass, VAE decode, ControlNet graph.",
        minimum=15,
        maximum=600,
        unit="s",
        explicit_default=120,
        risk_level="dangerous",
    ),
    ConfigField(
        "inference_stuck_step_repeat_limit",
        "Stuck-step repeat limit",
        FieldKind.INT,
        "Timeouts",
        "How many times a slot may report the same sampling step without advancing before it is reaped. "
        "Guards a wedge the time-based step timeout cannot see (the generation loops on one step). This "
        "is a count of repeats, not seconds.",
        minimum=3,
        maximum=100,
        explicit_default=20,
        risk_level="dangerous",
    ),
    ConfigField(
        "download_timeout",
        "Aux download timeout",
        FieldKind.INT,
        "Timeouts",
        "Seconds a popped job waits for its LoRAs and textual inversions to download. A transfer still moving "
        "at the deadline gets up to two more waits of this length. After that the job runs without the files "
        "that did not arrive. The job is not faulted and no process is killed.",
        minimum=15,
        maximum=3600,
        unit="s",
        explicit_default=211,
        risk_level="dangerous",
    ),
    # Retry & scheduling
    ConfigField(
        "max_inference_attempts",
        "Max inference attempts",
        FieldKind.INT,
        "Retry & scheduling",
        "How many times a job may be dispatched before being faulted. 1 = no retry; 2 (default) = one retry.",
        minimum=1,
        maximum=5,
        explicit_default=2,
        risk_level="dangerous",
    ),
    ConfigField(
        "minutes_allowed_without_jobs",
        "Idle warning after",
        FieldKind.INT,
        "Retry & scheduling",
        "Log a low-demand advisory once idle this many minutes in a session. The worker does not exit when "
        "idle. This only controls the reminder. 0 (default) disables the reminder.",
        minimum=0,
        maximum=3600,
        unit="min",
        explicit_default=0,
    ),
    ConfigField(
        "model_stickiness",
        "Model stickiness",
        FieldKind.FLOAT,
        "Retry & scheduling",
        "Deprecated and replaced by the model pool. This was a per-pop probability (0.0 to 1.0) of favoring the "
        "currently-loaded model, trading job variety for fewer swaps. The fixed model pool does the same job "
        "with a committed set of seats. A positive value here "
        "with the pool off is mapped onto a modest pool for you (ranker on, a 30-minute rotation). With the pool "
        "enabled it is ignored. Prefer the Model pool section and leave this at 0.",
        minimum=0.0,
        maximum=1.0,
    ),
    # VRAM budget
    ConfigField(
        "enable_vram_budget",
        "Enable VRAM budget",
        FieldKind.BOOL,
        "VRAM budget",
        "Gate preloads and dispatch on measured VRAM. When off, uses availability-only behavior "
        "(not recommended on a shared/consumer GPU).",
        explicit_default=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "vram_reserve_mb",
        "VRAM reserve",
        FieldKind.INT,
        "VRAM budget",
        "Free VRAM (MB) kept in reserve above a job's estimated peak. Larger = safer, lower throughput.",
        minimum=0,
        maximum=49152,
        unit="MB",
        explicit_default=2048,
        risk_level="dangerous",
    ),
    ConfigField(
        "ram_reserve_mb",
        "RAM reserve",
        FieldKind.INT,
        "VRAM budget",
        "System RAM (MB) kept in reserve so resident-in-RAM models do not force paging.",
        minimum=0,
        maximum=131072,
        unit="MB",
        explicit_default=4096,
        risk_level="dangerous",
    ),
    ConfigField(
        "ram_pressure_pause_percent",
        "RAM pressure pause %",
        FieldKind.FLOAT,
        "VRAM budget",
        "Absolute host-RAM danger floor: at or above this system-RAM usage %, the worker stops admitting "
        "loads, sheds idle processes, recycles an over-ceiling process, and pauses pops to avoid an OS OOM "
        "kill. Distinct from RAM reserve (a per-job margin). The effective floor is the more conservative of "
        "this and the min-free-MB below.",
        minimum=0.0,
        maximum=100.0,
        unit="%",
        explicit_default=85.0,
        risk_level="dangerous",
    ),
    ConfigField(
        "ram_pressure_min_free_mb",
        "RAM pressure min free",
        FieldKind.INT,
        "VRAM budget",
        "Absolute companion to the pause %: the worker also degrades whenever free system RAM drops below "
        "this many MB, protecting a small-RAM host where a percentage still leaves too few megabytes.",
        minimum=0,
        maximum=131072,
        unit="MB",
        explicit_default=1024,
        risk_level="dangerous",
    ),
    ConfigField(
        "ram_per_process_max_mb",
        "Per-process RAM ceiling",
        FieldKind.INT,
        "VRAM budget",
        "Maximum resident RAM (MB) per inference process before it is recycled while the host is under the "
        "RAM danger floor. Idle processes are recycled at once. Busy processes finish their jobs first. Limits "
        "RAM held by one process to reduce the risk of an OS out-of-memory kill. Applies only under the "
        "floor. 0 disables.",
        minimum=0,
        maximum=1048576,
        unit="MB",
        explicit_default=18432,
        risk_level="dangerous",
    ),
    ConfigField(
        "vram_per_process_overhead_mb",
        "Per-process VRAM overhead",
        FieldKind.INT,
        "VRAM budget",
        "VRAM (MB) used by one inference process for its CUDA context with no model loaded. 0 (default) "
        "auto-detects via the startup probe. Set a positive value only to override a bad measurement.",
        minimum=0,
        maximum=49152,
        unit="MB",
        explicit_default=0,
        risk_level="dangerous",
    ),
    # Post-processing budget
    ConfigField(
        "post_processing_fault_breaker_enabled",
        "Post-processing fault breaker",
        FieldKind.BOOL,
        "Post-processing budget",
        "After repeated post-processing over-commit faults, stop popping post-processing jobs so the worker "
        "does not trip the horde's forced maintenance. Post-processing is offered again once the fault window "
        "passes with no further fault and a card can host its VRAM peak. Only used when the VRAM budget is "
        "enabled.",
        explicit_default=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "post_processing_fault_threshold",
        "PP fault threshold",
        FieldKind.INT,
        "Post-processing budget",
        "The breaker trips when more than this many post-processing over-commit faults occur within the "
        "window below (default tolerates 4, trips on the 5th).",
        minimum=1,
        maximum=100,
        explicit_default=4,
        risk_level="dangerous",
    ),
    ConfigField(
        "post_processing_fault_window_seconds",
        "PP fault window",
        FieldKind.INT,
        "Post-processing budget",
        "Rolling window (seconds) over which post-processing over-commit faults are counted for the breaker.",
        minimum=60,
        maximum=86400,
        unit="s",
        explicit_default=1800,
        risk_level="dangerous",
    ),
    # Exclusive residency
    ConfigField(
        "overbudget_exclusive_mode",
        "Overbudget exclusive mode",
        FieldKind.BOOL,
        "Exclusive residency",
        "When a model is admitted over budget (best-effort head-of-queue), evict all other residents "
        "and suppress concurrent dispatch so it runs on an uncontended device.",
        explicit_default=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "whole_card_exclusive_residency",
        "Whole-card exclusive residency",
        FieldKind.BOOL,
        "Exclusive residency",
        "Proactively give a model that needs most of the card sole residency before it streams, "
        "rather than reacting after a fault.",
        explicit_default=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "whole_card_residency_safety_off_gpu",
        "Move safety off-GPU during whole-card",
        FieldKind.BOOL,
        "Exclusive residency",
        "Move the safety process off-GPU while a whole-card model holds the device, freeing its "
        "~1 GB CUDA context. Only applies when both enable_vram_budget and safety_on_gpu are true.",
        explicit_default=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "whole_card_residency_cooldown_seconds",
        "Whole-card cooldown",
        FieldKind.INT,
        "Exclusive residency",
        "Seconds to hold single-residency mode after the last whole-card job finishes, so back-to-back "
        "heavy jobs share one teardown/restore cycle instead of each churning it. On a single-card host a "
        "queued job for another model that is ready to run ends the wait. A residency that has not yet run "
        "a job is still kept for its first 90 seconds.",
        minimum=0,
        maximum=600,
        unit="s",
        explicit_default=45,
        risk_level="dangerous",
    ),
    ConfigField(
        "whole_card_residency_max_hold_seconds",
        "Whole-card maximum hold",
        FieldKind.INT,
        "Exclusive residency",
        "Longest one whole-card residency may own the card. While it is held the worker offers only the "
        "resident model, so jobs for other models stop arriving and pushing its weights off the card. Past this "
        "ceiling the residency is released and the worker offers its full model set again. 0 disables both.",
        minimum=0,
        maximum=1800,
        unit="s",
        explicit_default=180,
        risk_level="dangerous",
    ),
    ConfigField(
        "overbudget_step_timeout",
        "Overbudget step timeout",
        FieldKind.INT,
        "Exclusive residency",
        "Per-step grace (seconds) for a job admitted over budget. Heavy models may stream weights "
        "each step and are legitimately slower than inference_step_timeout.",
        minimum=15,
        maximum=600,
        unit="s",
        explicit_default=120,
        risk_level="dangerous",
    ),
    ConfigField(
        "large_model_switch_min_seconds",
        "Large-model switch throttle",
        FieldKind.INT,
        "Exclusive residency",
        "Minimum seconds between offering different very-large models (Flux/Cascade/Qwen/Z-Image), so a "
        "queue does not force a fresh whole-card teardown + multi-GB reload on every switch. 0 disables. "
        "Jobs for the model already loaded are unaffected. An idle worker offers large models regardless.",
        minimum=0,
        maximum=600,
        unit="s",
        explicit_default=0,
        risk_level="dangerous",
    ),
    ConfigField(
        "large_model_reentry_cooldown_seconds",
        "Large-model re-entry cooldown",
        FieldKind.INT,
        "Exclusive residency",
        "Seconds to avoid any very-large model after the last one drains, so the worker does ordinary work "
        "in between instead of reloading large models back to back. On a single-card host the cooldown "
        "starts when a whole-card residency is released, even while that model's weights stay loaded. "
        "-1 (default) inherits the whole-card cooldown. 0 disables.",
        minimum=-1,
        maximum=600,
        unit="s",
        explicit_default=-1,
        risk_level="dangerous",
    ),
    # Unservable model breaker
    ConfigField(
        "unservable_model_fault_threshold",
        "Unservable fault threshold",
        FieldKind.INT,
        "Unservable model breaker",
        "Consecutive OOM/over-budget faults for one model before it is held back. 0 disables. "
        "A successful generation resets the counter.",
        minimum=0,
        maximum=20,
        explicit_default=3,
        risk_level="dangerous",
    ),
    ConfigField(
        "unservable_model_cooldown_seconds",
        "Unservable cooldown",
        FieldKind.INT,
        "Unservable model breaker",
        "How long (seconds) a model flagged locally unservable is suppressed before the worker retries it.",
        minimum=0,
        maximum=86400,
        unit="s",
        explicit_default=900,
        risk_level="dangerous",
    ),
    # Self-maintenance
    ConfigField(
        "self_maintenance_fault_threshold",
        "Self-maintenance fault threshold",
        FieldKind.INT,
        "Self-maintenance",
        "Cross-model OOM faults within the window before the worker self-pauses popping. 0 disables.",
        minimum=0,
        maximum=100,
        explicit_default=6,
        risk_level="dangerous",
    ),
    ConfigField(
        "self_maintenance_window_seconds",
        "Self-maintenance window",
        FieldKind.INT,
        "Self-maintenance",
        "Rolling window (seconds) over which OOM faults are counted for the self-throttle.",
        minimum=1,
        maximum=3600,
        unit="s",
        explicit_default=600,
        risk_level="dangerous",
    ),
    ConfigField(
        "self_maintenance_cooldown_seconds",
        "Self-maintenance cooldown",
        FieldKind.INT,
        "Self-maintenance",
        "How long (seconds) the worker holds its self-imposed pop-pause before resuming.",
        minimum=0,
        maximum=3600,
        unit="s",
        explicit_default=300,
        risk_level="dangerous",
    ),
    # GPU sampling lease
    ConfigField(
        "gpu_sampling_lease_enabled",
        "GPU sampling lease",
        FieldKind.BOOL,
        "GPU sampling lease",
        "Serialize GPU denoising loops so spare processes stage their next pipeline while one samples. "
        "Counterproductive with unload_models_from_vram_often (no staged residency to overlap).",
        requires_restart=True,
        risk_level="dangerous",
    ),
    ConfigField(
        "gpu_sampling_lease_slots",
        "Sampling lease slots",
        FieldKind.INT,
        "GPU sampling lease",
        "How many processes may run the denoising loop at once when gpu_sampling_lease_enabled is true. "
        "Leave blank to track Max threads. Set 1 to serialize (efficient on Windows WDDM, where concurrent "
        "loops only time-slice). Higher values permit that many concurrent loops, up to Max threads.",
        requires_restart=True,
        minimum=None,
        maximum=16,
        optional=True,
        explicit_default=None,
        risk_level="dangerous",
    ),
    # Other
    ConfigField(
        "remove_maintenance_on_init",
        "Clear maintenance on start",
        FieldKind.BOOL,
        "Other",
        "Clear maintenance mode at startup. Maintenance is a safety feature. Investigate if it occurs frequently.",
    ),
    ConfigField(
        "auto_clear_server_maintenance",
        "Auto-clear forced maintenance",
        FieldKind.BOOL,
        "Other",
        "Clear maintenance the horde forced on this worker (for dropping too many jobs) once it can serve "
        "again, retried on a widening backoff. Maintenance you set yourself is never touched.",
        explicit_default=True,
    ),
    ConfigField(
        "limited_console_messages",
        "Limited console",
        FieldKind.BOOL,
        "Other",
        "Fewer console messages (for headless/cloud). Not recommended for most users.",
    ),
    ConfigField(
        "suppress_speed_warnings",
        "Suppress speed warnings",
        FieldKind.BOOL,
        "Other",
        "Hide warnings about slow generations (you are likely serving slower than ideal).",
    ),
    ConfigField(
        "exit_on_unhandled_faults",
        "Exit on faults",
        FieldKind.BOOL,
        "Other",
        "Exit on an unhandled fault (useful when run as a system service).",
        risk_level="dangerous",
    ),
    ConfigField(
        "stats_output_frequency",
        "Stats frequency",
        FieldKind.INT,
        "Other",
        "Seconds between worker stat summaries (0 disables).",
        minimum=0,
        maximum=3600,
        unit="s",
        explicit_default=30,
    ),
    # Logs
    ConfigField(
        "log_purge_max_age_days",
        "Log max age",
        FieldKind.FLOAT,
        "Logs",
        "Delete worker log files older than this many days at startup. 0 disables the age limit.",
        minimum=0.0,
        maximum=3650.0,
        unit="days",
        explicit_default=30.0,
    ),
    ConfigField(
        "log_purge_max_total_gb",
        "Log max total size",
        FieldKind.FLOAT,
        "Logs",
        "After age cleanup, delete oldest worker logs until logs/ is under this many GB. 0 disables the size cap.",
        minimum=0.0,
        maximum=1024.0,
        unit="GB",
        explicit_default=5.0,
    ),
    # Stats
    ConfigField(
        "stats_export_enabled",
        "Export stats JSONL",
        FieldKind.BOOL,
        "Stats",
        "Write a structured per-session stats stream on every start (off by default). The dashboard toggle "
        "still overrides per session.",
    ),
    ConfigField(
        "stats_purge_max_age_days",
        "Stats max age",
        FieldKind.FLOAT,
        "Stats",
        "Delete exported stats files older than this many days at startup. 0 disables the age limit.",
        minimum=0.0,
        maximum=3650.0,
        unit="days",
        explicit_default=30.0,
    ),
    ConfigField(
        "stats_purge_max_total_gb",
        "Stats max total size",
        FieldKind.FLOAT,
        "Stats",
        "After age cleanup, delete oldest stats files until the stats dir is under this many GB. 0 disables it.",
        minimum=0.0,
        maximum=1024.0,
        unit="GB",
        explicit_default=5.0,
    ),
    ConfigField(
        "stats_autozip_enabled",
        "Autozip stats files",
        FieldKind.BOOL,
        "Stats",
        "Gzip inactive prior-session stats files to .jsonl.gz at startup before purging.",
        explicit_default=True,
    ),
    # ConfigField(
    #     "capture_kudos_training_data",
    #     "Capture kudos training data",
    #     FieldKind.BOOL,
    #     "Other",
    #     "Opt in to telemetry capture for kudos model training.",
    # ),
    # ConfigField(
    #     "kudos_training_data_file",
    #     "Kudos training data file",
    #     FieldKind.STR,
    #     "Other",
    #     "File path to write kudos training data (only used when capture is enabled).",
    # ),
    # Dry-run
    ConfigField(
        "dry_run_skip_inference",
        "Skip inference",
        FieldKind.BOOL,
        "Dry-run",
        "Skip real GPU inference and return a dummy 1x1 image instead.",
        requires_restart=True,
    ),
    ConfigField(
        "dry_run_skip_safety",
        "Skip safety",
        FieldKind.BOOL,
        "Dry-run",
        "Skip the NSFW/CSAM safety evaluation model.",
        requires_restart=True,
    ),
    ConfigField(
        "dry_run_skip_api",
        "Skip API calls",
        FieldKind.BOOL,
        "Dry-run",
        "Skip job pop and submit. Use canned scenarios instead.",
        requires_restart=True,
    ),
    ConfigField(
        "dry_run_inference_delay",
        "Inference delay",
        FieldKind.FLOAT,
        "Dry-run",
        "Seconds to sleep when skip-inference is active, simulating GPU work.",
        minimum=0.0,
        maximum=60.0,
        unit="s",
        explicit_default=1.0,
    ),
]


# ---------------------------------------------------------------------------------------------------
# Per-card (multi-GPU) override catalog and nested-YAML helpers.
#
# One worker can drive every GPU on the machine; gpu_overrides lets each card take a delta over the
# global config. The keys below use the bridgeData/alias spelling (models_to_load, allow_painting) so
# they map straight onto the YAML and onto the GpuOverride aliases. Every field is optional per card:
# absent means the card inherits the global value. tests/tui/test_gpu_override_form.py is the parity
# guard that keeps this catalog in lockstep with the GpuOverride model.
# ---------------------------------------------------------------------------------------------------

GPU_OVERRIDES_KEY = "gpu_overrides"
GPU_DEVICE_INDICES_KEY = "gpu_device_indices"
GPU_POP_BALANCE_THRESHOLD_KEY = "gpu_pop_balance_threshold"

# Default for gpu_pop_balance_threshold on reGenBridgeData; only a non-default value is written out.
GPU_POP_BALANCE_THRESHOLD_DEFAULT = 0.5

# Per-card subsection order within a card's collapsible block.
GPU_OVERRIDE_SECTIONS = ("Concurrency", "Models", "Features", "Safety", "VRAM budget")

# Machine-wide multi-GPU coordination knobs, shown above the per-card sections.
GPU_GLOBAL_FIELDS: list[ConfigField] = [
    ConfigField(
        GPU_DEVICE_INDICES_KEY,
        "GPU device indices",
        FieldKind.STR_LIST,
        "Multi-GPU",
        "Which physical cards this one worker drives, by stable PCI index (one per line, e.g. 0 then 1). "
        "Leave empty to auto-detect and drive every GPU on the machine.",
        requires_restart=True,
    ),
    ConfigField(
        GPU_POP_BALANCE_THRESHOLD_KEY,
        "Pop balance threshold",
        FieldKind.FLOAT,
        "Multi-GPU",
        "Local-queue imbalance fraction that prioritizes the next job pop for one under-fed card. "
        "Heterogeneous cards otherwise rotate complete card-scoped offers. 0 prioritizes any observed "
        "imbalance. 1 disables imbalance prioritization. No effect on a single-GPU worker.",
        minimum=0.0,
        maximum=1.0,
        explicit_default=GPU_POP_BALANCE_THRESHOLD_DEFAULT,
    ),
]

GPU_OVERRIDE_FIELDS: list[ConfigField] = [
    # -- Concurrency --
    ConfigField(
        "max_threads",
        "Concurrent image jobs",
        FieldKind.INT,
        "Concurrency",
        "Image jobs that may sample at the same time on this card (global default applies if not overridden).",
        minimum=1,
        maximum=16,
    ),
    ConfigField(
        "queue_size",
        "Preload queue slots",
        FieldKind.INT,
        "Concurrency",
        "Extra staged jobs/models for this card. Raises system RAM use.",
        minimum=0,
        maximum=4,
    ),
    ConfigField(
        "high_performance_mode",
        "High performance mode",
        FieldKind.BOOL,
        "Concurrency",
        "Fill this card's local queue much faster (24 GB+ cards).",
    ),
    ConfigField(
        "moderate_performance_mode",
        "Moderate performance mode",
        FieldKind.BOOL,
        "Concurrency",
        "Fill this card's queue somewhat faster (12-16 GB cards).",
    ),
    ConfigField(
        "extra_slow_worker",
        "Extra slow worker",
        FieldKind.BOOL,
        "Concurrency",
        "Treat this card as a very slow GPU (triples its timeouts, clamps concurrency).",
    ),
    ConfigField(
        "preload_timeout",
        "Preload timeout",
        FieldKind.INT,
        "Concurrency",
        "Max seconds to load a model into this card's VRAM before the process is killed.",
        minimum=15,
        maximum=600,
        unit="s",
    ),
    # -- Models & baselines --
    ConfigField(
        "models_to_load",
        "Models to load",
        FieldKind.STR_LIST,
        "Models",
        "Models offered by this card. Enter one literal name per line. Meta commands are ignored here. "
        "Overrides the global list entirely for this card.",
    ),
    ConfigField(
        "models_to_skip",
        "Models to skip",
        FieldKind.STR_LIST,
        "Models",
        "Models to exclude from this card. Enter one literal name per line. Meta commands are ignored here.",
    ),
    ConfigField(
        "dynamic_models",
        "Dynamic models",
        FieldKind.BOOL,
        "Models",
        "Deprecated and inert: this flag has no effect in reGen. To serve a demand-following model set, enable "
        "the fixed model pool (Model pool section) with its demand ranker instead.",
    ),
    # -- Feature flags --
    ConfigField("allow_lora", "Offer LoRA jobs", FieldKind.BOOL, "Features", "Accept LoRA jobs on this card."),
    ConfigField(
        "allow_controlnet",
        "Offer ControlNet jobs",
        FieldKind.BOOL,
        "Features",
        "Accept ControlNet jobs on this card.",
    ),
    ConfigField(
        "allow_sdxl_controlnet",
        "Offer SDXL ControlNet jobs",
        FieldKind.BOOL,
        "Features",
        "Accept SDXL ControlNet jobs on this card. Uses extra RAM/VRAM and requires allow_controlnet.",
    ),
    ConfigField(
        "allow_post_processing",
        "Offer post-processing jobs",
        FieldKind.BOOL,
        "Features",
        "Accept upscaling / face-fixing jobs on this card.",
    ),
    ConfigField(
        "allow_painting",
        "Offer inpainting jobs",
        FieldKind.BOOL,
        "Features",
        "Accept inpainting jobs on this card (forced off if img2img is off).",
    ),
    ConfigField(
        "allow_img2img", "Offer img2img jobs", FieldKind.BOOL, "Features", "Accept jobs that supply a source image."
    ),
    ConfigField("nsfw", "Allow NSFW", FieldKind.BOOL, "Features", "Serve NSFW requests on this card."),
    ConfigField(
        "max_power",
        "Max resolution",
        FieldKind.INT,
        "Features",
        "Max resolution for this card = 64*64*8*max_power px (8=512², 32=1024²).",
        minimum=1,
        maximum=512,
    ),
    ConfigField(
        "max_batch",
        "Max batch size",
        FieldKind.INT,
        "Features",
        "Maximum images per job on this card. Jobs with more images are refused.",
        minimum=1,
        maximum=20,
    ),
    # -- Safety --
    ConfigField(
        "safety_on_gpu",
        "Allow safety on this card",
        FieldKind.BOOL,
        "Safety",
        "Whether the NSFW/CSAM check may hold a CUDA context on this card. Safety runs on one card at a "
        "time, and off-GPU when no card allows it.",
    ),
    # -- VRAM / memory budget --
    ConfigField(
        "enable_vram_budget",
        "Enable VRAM budget",
        FieldKind.BOOL,
        "VRAM budget",
        "Gate this card's preloads/dispatch on measured VRAM.",
    ),
    ConfigField(
        "vram_reserve_mb",
        "VRAM reserve",
        FieldKind.INT,
        "VRAM budget",
        "Free VRAM (MB) kept in reserve above a job's estimated peak on this card.",
        minimum=0,
        maximum=49152,
        unit="MB",
    ),
    ConfigField(
        "vram_to_leave_free",
        "VRAM to leave free",
        FieldKind.STR,
        "VRAM budget",
        "Accepted so older configs still load. reGen does not read it, so it has no effect on this card. VRAM "
        "reserve and VRAM admission margin set how much VRAM is kept free.",
    ),
    ConfigField(
        "whole_card_exclusive_residency",
        "Whole-card exclusive residency",
        FieldKind.BOOL,
        "VRAM budget",
        "Proactively give a model that needs most of this card sole residency before it streams.",
    ),
    ConfigField(
        "whole_card_models",
        "Whole-card models",
        FieldKind.STR_LIST,
        "VRAM budget",
        "Models that must have this card to themselves regardless of their measured footprint, by name or "
        "baseline id.",
    ),
    ConfigField(
        "vram_admission_noise_mb",
        "VRAM admission margin",
        FieldKind.INT,
        "VRAM budget",
        "MB subtracted from measured free VRAM before a load is judged to fit. Lower it (or set 0) to admit a "
        "model you have seen run with the card to itself. Raise it for headroom against spikes.",
        minimum=0,
        unit="MB",
    ),
    ConfigField(
        "measured_load_probe_seconds",
        "Measured-load probe wait",
        FieldKind.INT,
        "VRAM budget",
        "Seconds the next job may starve with nothing left to reclaim before one real load is admitted to see "
        "whether it fits. 0 probes at once. A job that misses the free-VRAM reading by more than 1024 MB waits "
        "at least 60 seconds, unless the worker has already measured that job's peak.",
        minimum=0,
        maximum=600,
        unit="s",
    ),
    ConfigField(
        "starved_head_lane_reclaim",
        "Starved job may stop idle lanes",
        FieldKind.BOOL,
        "VRAM budget",
        "Let a job that has starved past the grace stop an idle service lane (post-processing, safety off the "
        "GPU, image utilities) to make room, cheapest first. Off leaves it to the measured-load probe.",
    ),
    ConfigField(
        "starved_head_utilities_pause",
        "Starved job may stop the utilities lane",
        FieldKind.BOOL,
        "VRAM budget",
        "Include the image-utilities lane among the lanes a starved job may stop. It is the last lane stopped, "
        "and it has to be restarted afterwards.",
    ),
]


def read_gpu_device_indices(data: Any) -> list[int]:  # noqa: ANN401 - ruamel CommentedMap
    """Read gpu_device_indices from the loaded YAML as a list of ints (empty when unset/invalid)."""
    try:
        raw = data.get(GPU_DEVICE_INDICES_KEY)
    except AttributeError:
        return []
    if not raw:
        return []
    indices: list[int] = []
    for item in raw:
        try:
            indices.append(int(item))
        except (TypeError, ValueError):
            continue
    return indices


def read_gpu_pop_balance_threshold(data: Any) -> float:  # noqa: ANN401 - ruamel CommentedMap
    """Read gpu_pop_balance_threshold from the loaded YAML, falling back to the worker default."""
    try:
        raw = data.get(GPU_POP_BALANCE_THRESHOLD_KEY)
    except AttributeError:
        return GPU_POP_BALANCE_THRESHOLD_DEFAULT
    if raw is None:
        return GPU_POP_BALANCE_THRESHOLD_DEFAULT
    try:
        return float(raw)
    except (TypeError, ValueError):
        return GPU_POP_BALANCE_THRESHOLD_DEFAULT


def read_gpu_overrides(data: Any) -> dict[int, dict[str, Any]]:  # noqa: ANN401 - ruamel CommentedMap
    """Read gpu_overrides from the loaded YAML as ``{device_index: {field_key: value}}``."""
    try:
        raw = data.get(GPU_OVERRIDES_KEY)
    except AttributeError:
        return {}
    if not raw:
        return {}
    overrides: dict[int, dict[str, Any]] = {}
    for key, value in raw.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            continue
        overrides[index] = {str(k): v for k, v in value.items()} if isinstance(value, dict) else {}
    return overrides


def apply_gpu_config(
    data: Any,  # noqa: ANN401 - ruamel CommentedMap
    *,
    device_indices: list[int],
    pop_threshold: float,
    overrides: dict[int, dict[str, Any]],
) -> None:
    """Write the multi-GPU block into the YAML mapping in place, omitting empty pieces.

    A card with no set fields is dropped and the whole ``gpu_overrides`` key is removed when no card
    has an override, so a single-GPU config stays clean. ``gpu_device_indices`` and a non-default
    ``gpu_pop_balance_threshold`` are written only when meaningful, mirroring the flat editor's
    "write only when present-or-non-default" rule.
    """
    if device_indices:
        data[GPU_DEVICE_INDICES_KEY] = device_indices
    elif GPU_DEVICE_INDICES_KEY in data:
        del data[GPU_DEVICE_INDICES_KEY]

    if pop_threshold != GPU_POP_BALANCE_THRESHOLD_DEFAULT:
        data[GPU_POP_BALANCE_THRESHOLD_KEY] = pop_threshold
    elif GPU_POP_BALANCE_THRESHOLD_KEY in data:
        del data[GPU_POP_BALANCE_THRESHOLD_KEY]

    cleaned = {index: fields for index, fields in overrides.items() if fields}
    if cleaned:
        data[GPU_OVERRIDES_KEY] = {index: cleaned[index] for index in sorted(cleaned)}
    elif GPU_OVERRIDES_KEY in data:
        del data[GPU_OVERRIDES_KEY]


def _yaml() -> YAML:
    """A ruamel YAML instance configured to preserve quotes and structure."""
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    return yaml


def load_revision(path: Path = DEFAULT_CONFIG_PATH) -> tuple[MutableMapping[str, Any], str]:
    """Read a comment-preserving document and an opaque version from the exact same bytes."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raw = b""
    data = _yaml().load(raw.decode("utf-8"))
    if data is None:
        data = _yaml().load("{}")
    if not isinstance(data, MutableMapping):
        raise ValueError("Expected a YAML mapping in the worker configuration.")
    return data, hashlib.sha256(raw).hexdigest()


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Any:  # noqa: ANN401 - ruamel CommentedMap
    """Load the YAML config (preserving comments). Return an empty mapping if the file is absent."""
    return load_revision(path)[0]


def save_config(
    data: Any,  # noqa: ANN401 - ruamel CommentedMap
    path: Path = DEFAULT_CONFIG_PATH,
    *,
    expected_revision: str | None = None,
) -> str:
    """Serialize dashboard writers and return the revision of the atomically replaced file."""
    path = path.resolve()
    lock_dir = path.parent / ".horde_worker_regen" / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    _yaml().dump(data, buffer)
    raw = buffer.getvalue().encode("utf-8")
    with FileLock(lock_dir / f"{path.name}.lock", timeout=3):
        if expected_revision is not None:
            try:
                current = path.read_bytes()
            except FileNotFoundError:
                current = b""
            if hashlib.sha256(current).hexdigest() != expected_revision:
                raise FileExistsError("Settings changed elsewhere. Reload before saving.")
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def coerce_value(field: ConfigField, raw: object) -> object:
    """Convert a widget value into the typed value for the YAML, raising ValueError on bad input."""
    value: bool | int | float | str | list[str] | None
    if field.kind is FieldKind.BOOL:
        return bool(raw)
    if field.kind in (FieldKind.INT, FieldKind.FLOAT):
        text = str(raw).strip()
        if field.optional and (not text or text.lower() == "none"):
            return None
        is_int = field.kind is FieldKind.INT
        try:
            value = int(text) if is_int else float(text)
        except ValueError as error:
            noun = "a whole number" if is_int else "a number"
            raise ValueError(f"{field.label} must be {noun}") from error
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field.label} must be finite")
        minimum = field.minimum
        below_minimum = minimum is not None and value < minimum
        at_excluded_minimum = minimum is not None and field.exclusive_minimum and value == minimum
        if below_minimum or at_excluded_minimum:
            qualifier = "greater than" if field.exclusive_minimum else "at least"
            assert minimum is not None
            raise ValueError(f"{field.label} must be {qualifier} {format_number(minimum)}")
        if field.maximum is not None and value > field.maximum:
            raise ValueError(f"{field.label} must be at most {format_number(field.maximum)}")
        # Write a clean integer to the YAML when a float field holds a whole number (2, not 2.0); the
        # worker accepts either and this keeps the file tidy and matches what the user typed.
        if not is_int and isinstance(value, float) and value.is_integer():
            return int(value)
        return value
    if field.kind in (FieldKind.STR_LIST, FieldKind.MODEL_LIST, FieldKind.SELECT_MULTI):
        if isinstance(raw, list):
            return [str(item).strip() for item in raw if str(item).strip()]
        return [line.strip() for line in str(raw).splitlines() if line.strip()]
    if field.kind is FieldKind.SELECT:
        value = str(raw).strip()
        if field.choices and value not in field.choices:
            choices = ", ".join(field.choices)
            raise ValueError(f"{field.label} must be one of: {choices}")
        return value
    if field.kind is FieldKind.YAML:
        text = str(raw).strip()
        if not text:
            return []
        try:
            parsed = _yaml().load(text)
        except Exception as error:
            raise ValueError(f"{field.label} must be valid YAML") from error
        if field.key == "custom_models":
            if parsed is None:
                return []
            try:
                definitions = TypeAdapter(list[CustomModelDefinition]).validate_python(parsed)
            except ValidationError as error:
                first = error.errors(include_url=False)[0]
                location = first["loc"]
                index = location[0] + 1 if location and isinstance(location[0], int) else "?"
                field_name = str(location[-1]) if location else "entry"
                if first["type"] == "missing":
                    raise ValueError(f"Custom model #{index} must include {field_name}") from error
                raise ValueError(f"Custom model #{index} {field_name}: {first['msg']}") from error
            return [definition.model_dump(mode="json") for definition in definitions]
        if field.key == "model_pool_pinned":
            if parsed is None:
                return []
            if not isinstance(parsed, list):
                raise ValueError("Pinned models must be a YAML list")
            normalized: list[dict[str, object]] = []
            seen: set[str] = set()
            for index, item in enumerate(parsed, start=1):
                if not isinstance(item, MutableMapping):
                    raise ValueError(f"Pinned model #{index} must be a mapping with name and optional affinity")
                unknown = set(item).difference({"name", "affinity"})
                if unknown:
                    raise ValueError(f"Pinned model #{index} has unknown field(s): {', '.join(sorted(unknown))}")
                name = str(item.get("name") or "").strip()
                if not name:
                    raise ValueError(f"Pinned model #{index} must include name")
                normalized_name = name.casefold()
                if normalized_name in seen:
                    raise ValueError(f"Pinned model {name!r} appears more than once")
                seen.add(normalized_name)
                affinity_raw = item.get("affinity", 1.0)
                if isinstance(affinity_raw, bool):
                    raise ValueError(f"Pinned model {name!r} affinity must be a number greater than 0 and at most 1")
                try:
                    affinity = float(affinity_raw)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Pinned model {name!r} affinity must be a number greater than 0 and at most 1",
                    ) from error
                if affinity <= 0 or affinity > 1:
                    raise ValueError(f"Pinned model {name!r} affinity must be greater than 0 and at most 1")
                normalized.append({"name": name, "affinity": affinity})
            return normalized
        return parsed
    return str(raw)


def validate_identity_names(
    dreamer_name: str,
    *,
    dreamer_enabled: bool = True,
    alchemist_enabled: bool,
    alchemist_name: str,
    scribe_enabled: bool = False,
    scribe_name: str = "",
) -> list[tuple[str, str]]:
    """Return ``(field_key, message)`` errors for any invalid worker identity name.

    Worker names are unique horde-wide and bound to the API key that first registers them, and each
    worker *type* (image "dreamer", alchemy "alchemist", text "scribe") registers as its own
    separately-named worker. A blank, still-default, or colliding name otherwise aborts the worker at
    startup (or fails with a cryptic credentials error at pop time), so the editor blocks a save that
    would produce one. A role's name is only checked while that role is enabled, so a placeholder left
    in a role the operator does not serve blocks nothing; an empty list means the names are valid.
    """
    errors: list[tuple[str, str]] = []
    dreamer = dreamer_name.strip() if dreamer_enabled else ""
    if dreamer_enabled and not dreamer:
        errors.append(("dreamer_name", "Dreamer name is required (it is your worker's unique horde-wide name)"))
    elif dreamer == DREAMER_NAME_RESERVED_DEFAULT:
        errors.append(
            (
                "dreamer_name",
                "Dreamer name is still the default placeholder. Set a unique one (worker names are unique "
                "horde-wide and the default is rejected)",
            ),
        )

    alchemist = alchemist_name.strip()
    if alchemist_enabled:
        if not alchemist:
            errors.append(("alchemist_name", "Alchemist name is required when alchemy is enabled"))
        elif alchemist == ALCHEMIST_NAME_RESERVED_DEFAULT:
            errors.append(
                ("alchemist_name", "Alchemist name is still the default placeholder. Set a unique one"),
            )
        elif dreamer and alchemist.lower() == dreamer.lower():
            errors.append(
                (
                    "alchemist_name",
                    "Alchemist name must differ from the dreamer name (each worker type registers separately "
                    "on the horde)",
                ),
            )

    if scribe_enabled:
        scribe = scribe_name.strip()
        if not scribe:
            errors.append(("scribe_name", "Scribe name is required when text generation is enabled"))
        elif scribe == SCRIBE_NAME_RESERVED_DEFAULT:
            errors.append(
                ("scribe_name", "Scribe name is still the default placeholder. Set a unique one"),
            )
        else:
            # Only a name a role registers under can collide, so the alchemist counts as an occupant of
            # its name only while alchemy is on.
            occupied = [(dreamer, "dreamer")]
            if alchemist_enabled:
                occupied.append((alchemist, "alchemist"))
            for other_name, other_label in occupied:
                if other_name and scribe.lower() == other_name.lower():
                    errors.append(
                        (
                            "scribe_name",
                            f"Scribe name must differ from the {other_label} name (each worker type "
                            "registers separately on the horde)",
                        ),
                    )
                    break
    return errors


def field_yaml_path(field: ConfigField) -> tuple[str, ...]:
    """The YAML key path a field reads from and writes to (a single key, or a nested parent/leaf pair)."""
    if not field.yaml_parent:
        return (field.key,)
    leaf = field.key.removeprefix(field.yaml_parent + "_") or field.key
    return (field.yaml_parent, leaf)


def _read_yaml_path(data: Any, path: tuple[str, ...]) -> Any:  # noqa: ANN401 - ruamel CommentedMap
    """Follow a key path through nested mappings, returning None if any hop is missing or not a mapping."""
    node = data
    for part in path:
        try:
            node = node.get(part)
        except AttributeError:
            return None
        if node is None:
            return None
    return node


def field_key_present(field: ConfigField, data: Any) -> bool:  # noqa: ANN401 - ruamel CommentedMap
    """Whether a field's key (or its nested leaf under an existing parent) already exists in the YAML."""
    node = data
    for part in field_yaml_path(field):
        if not isinstance(node, MutableMapping):
            return False
        try:
            if part not in node:
                return False
            node = node[part]
        except (KeyError, TypeError):
            return False
    return True


def set_field_value(field: ConfigField, data: Any, value: object) -> None:  # noqa: ANN401 - ruamel CommentedMap
    """Write a field's value into the YAML at its path, creating the parent mapping for a nested field.

    A nested parent that already exists is mutated in place so its comments and sibling keys survive; an
    absent parent is created as a fresh mapping holding only this leaf.
    """
    path = field_yaml_path(field)
    if len(path) == 1:
        data[path[0]] = value
        return
    parent, leaf = path
    node = data.get(parent)
    if not isinstance(node, MutableMapping):
        node = {}
        data[parent] = node
    node[leaf] = value


def current_value(field: ConfigField, data: Any) -> Any:  # noqa: ANN401 - kind-dependent
    """Read a field's effective value from loaded YAML data, falling back to inherited or schema defaults.

    ``max_throughput_mode`` supplies three runtime defaults only where their nested pool keys are absent. Showing
    those effective values here keeps the editor aligned with what the worker actually runs while preserving an
    explicit nested value, including an explicit ``false`` or zero, as the operator's override.
    """
    value = _read_yaml_path(data, field_yaml_path(field))
    if value is None:
        if field.key in MAX_THROUGHPUT_MODE_EFFECTIVE_VALUES and bool(_read_yaml_path(data, ("max_throughput_mode",))):
            return MAX_THROUGHPUT_MODE_EFFECTIVE_VALUES[field.key]
        return field.default()
    if field.kind in (FieldKind.STR_LIST, FieldKind.MODEL_LIST, FieldKind.SELECT_MULTI) and not isinstance(
        value, list
    ):
        return [str(value)]
    return value


def format_yaml_value(value: object) -> str:
    """Render a value into a compact YAML block for YAML text-area fields."""
    if value in (None, [], {}):
        return ""
    buffer = io.StringIO()
    _yaml().dump(value, buffer)
    return buffer.getvalue().strip()


# ---------------------------------------------------------------------------------------------------
# Process-count preview.
#
# How many inference processes a worker spawns is a non-obvious function of queue_size, max_threads and
# the served model set, and it interacts with extra_slow_worker and the queue cap. The editor shows a
# live estimate so an operator can see the consequence of a concurrency change before saving. The rules
# below MIRROR the worker's authoritative computation (reGenBridgeData validators + resolve_card_concurrency
# in process_manager.py); they are duplicated here only because this module is import-light and must not
# pull in the SDK/torch chain. The estimate is intentionally an upper bound: the running worker further
# reduces the count to fit each card's VRAM (cap_card_processes_to_vram_fit, per card including single-GPU)
# and the shared system RAM pool across cards (cap_card_process_counts), neither of which can be known at
# edit time.
# ---------------------------------------------------------------------------------------------------

_META_COMMAND_PREFIXES = ("top", "bottom", "all")


def _entries_include_meta_command(load_entries: Sequence[str]) -> bool:
    """Whether any models-to-load entry is a meta command (``top 5``, ``all sdxl``) rather than one model."""
    for entry in load_entries:
        lowered = str(entry).strip().lower()
        if any(lowered == prefix or lowered.startswith(prefix + " ") for prefix in _META_COMMAND_PREFIXES):
            return True
    return False


def _preview_capacity(max_threads: int, queue_size: int, extra_slow_worker: bool) -> tuple[int, int]:
    if extra_slow_worker:
        return 1, 0
    threads = max(1, max_threads)
    queue = max(0, queue_size)
    return threads, min(queue, 3) if threads >= 2 else queue


def estimate_inference_processes_per_card(
    *,
    max_threads: int,
    queue_size: int,
    load_entries: Sequence[str],
    serves_image_generation: bool,
    extra_slow_worker: bool,
) -> int:
    """Best-effort estimate of how many inference processes one card spawns for the given settings.

    Mirrors the worker: extra-slow mode clamps concurrency (max_threads->1, queue_size->0) first, the
    queue is then capped to 3 when max_threads >= 2, and a card runs ``queue_size + max_threads`` processes,
    collapsing to 1 for a single concrete model at max_threads 1. An alchemist-only worker (no image
    generation) always runs a single inference process. A meta command (``top 5``) counts as many models,
    so it does not collapse.
    """
    if not serves_image_generation:
        return 1
    threads, queue = _preview_capacity(max_threads, queue_size, extra_slow_worker)
    per_card = queue + threads
    single_concrete_model = len(load_entries) == 1 and not _entries_include_meta_command(load_entries)
    if single_concrete_model and threads == 1:
        per_card = 1
    return per_card


def describe_process_plan(
    *,
    max_threads: int,
    queue_size: int,
    load_entries: Sequence[str],
    serves_image_generation: bool,
    extra_slow_worker: bool,
    device_indices: Sequence[int],
    standby_job_when_busy: bool = True,
) -> str:
    """A one-line, human-readable preview of the inference/safety processes the settings will spawn.

    ``device_indices`` empty means auto-detect (drive every GPU), so the per-card figure is shown with the
    caveat that the machine-wide total scales with the detected GPU count. When a specific set of cards is
    pinned the total is shown explicitly. A trailing note flags the settings that changed the raw formula
    (the extra-slow clamp, the queue cap) so the interaction is visible rather than surprising.
    """
    per_card = estimate_inference_processes_per_card(
        max_threads=max_threads,
        queue_size=queue_size,
        load_entries=load_entries,
        serves_image_generation=serves_image_generation,
        extra_slow_worker=extra_slow_worker,
    )
    if not serves_image_generation:
        return "Alchemist-only: 1 inference process + 1 safety process (image generation is off)."

    notes: list[str] = []
    threads, queue = _preview_capacity(max_threads, queue_size, extra_slow_worker)
    budget = threads + queue
    notes.append(f"base budget {budget} job{'s' if budget != 1 else ''} per card before overrides")
    notes.append("up to one extra standby job per intake queue" if standby_job_when_busy else "standby off")
    if extra_slow_worker:
        notes.append("extra-slow clamps concurrency to 1 thread / queue 0")
    elif max_threads >= 2 and queue_size > 3:
        notes.append("queue capped to 3 because max_threads >= 2")
    note_text = f"  ({'; '.join(notes)})" if notes else ""

    n_cards = len(device_indices)
    if n_cards <= 1:
        base = (
            f"These settings spawn about {per_card} inference process(es) + 1 safety process on this card, "
            "reduced at runtime to fit RAM/VRAM."
        )
        if n_cards == 0:
            base += " On a multi-GPU box this is per card and scales with the number of GPUs detected."
        return base + note_text
    total = per_card * n_cards
    return (
        f"About {per_card} inference process(es) per card + 1 safety process. Across {n_cards} cards up to "
        f"{total} inference processes, reduced at runtime to fit shared RAM and each card's VRAM." + note_text
    )
