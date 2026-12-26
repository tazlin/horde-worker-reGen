"""The Textual Getting started page for roles, identity, model choices and review.

Opening it costs nothing: construction and mount only paint, and every slow answer (the device probe,
the model catalog, the disk pricing) is gathered on a worker thread and applied to the live page as it
arrives, so the options fill in under the reader rather than delaying the first frame.

What it offers is one pick-one choice between three presets, each a model selection plus a feature
stance, priced against the disk the models will actually need
([`compute_download_plan`][horde_worker_regen.model_download_plan.compute_download_plan] over the models
the selection resolves to). A preset the volume cannot hold is shown disabled with the shortfall rather
than hidden, so the constraint is legible. Model browsing is the same
[`ModelPickerModal`][horde_worker_regen.tui.widgets.model_picker.ModelPickerModal] the Config tab uses.

Saving writes only the keys this page owns through
[`save_config`][horde_worker_regen.tui.config_form.save_config], so every other setting in an existing
config survives untouched. Everything that needs the network (key validation, name-taken checks, the
model catalog and its usage stats) degrades to a quieter page rather than an error: without a catalog
the presets state that sizes are unavailable and remain choosable where they can be honoured.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Coroutine, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from rich.text import Text
from ruamel.yaml.error import YAMLError
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Input, SelectionList, Static, Switch

from horde_worker_regen.dashboard import configuration, history, presets
from horde_worker_regen.dashboard.configuration import DEFAULT_API_KEY, is_setup_incomplete, name_errors
from horde_worker_regen.dashboard.presets import (
    FEATURE_KEYS,
    PRESETS,
    PRESETS_BY_KIND,
    SUGGESTED_PRESET,
    Preset,
    PresetKind,
    PresetPlan,
    build_preset_plans,
    preset_entries,
    resolve_preset_models,
    suggested_default_models,
)
from horde_worker_regen.tui.config_form import (
    ALCHEMIST_NAME_RESERVED_DEFAULT,
    ALCHEMY_FORMS,
    DEFAULT_CONFIG_PATH,
    SCRIBE_NAME_RESERVED_DEFAULT,
    coerce_value,
    load_revision,
    save_config,
)
from horde_worker_regen.tui.config_form import (
    DREAMER_NAME_RESERVED_DEFAULT as DEFAULT_DREAMER_NAME,
)
from horde_worker_regen.tui.config_validation import blocks_save, validate_config_interlocks
from horde_worker_regen.tui.formatters import human_bytes
from horde_worker_regen.tui.horde_validation import AdvisoryStatus, check_worker_name_available, verify_api_key
from horde_worker_regen.tui.model_catalog import TextModelInfo, is_meta_instruction
from horde_worker_regen.tui.widgets.model_picker import ModelPickerModal, ModelPickerResult
from horde_worker_regen.tui.widgets.text_model_picker import TextModelPickerModal

REGISTER_URL = "https://aihorde.net/register"


def _config_str(data: Any, key: str) -> str:  # noqa: ANN401 - ruamel CommentedMap / dict
    """Read a string value from loaded YAML data, returning an empty string when absent."""
    try:
        value = data.get(key)
    except AttributeError:
        return ""
    return "" if value is None else str(value).strip()


_WHAT_IS_THE_HORDE = "Help AI Horde make images or text for others and earn kudos. Start with one way to help."

_WHAT_IS_NEEDED = (
    "Choose a different public name for each role. Leave out personal details. "
    f"Keep your API key private. Get one free at {REGISTER_URL}."
)


class _SetupReview(Screen[str | None]):
    """Keep the reviewed draft fixed until the volunteer saves or goes back."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, summary: str, *, allow_start: bool, demo: bool) -> None:
        super().__init__()
        self._summary = summary
        self._allow_start = allow_start
        self._demo = demo

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static("Review your setup", classes="horde-hero horde-card-title")
            yield Static(Text(self._summary), id="gs-review-summary", classes="horde-card")
            if self._demo:
                yield Static(
                    "Setup changes last until this dashboard closes. They do not change the sample jobs.",
                    classes="horde-card",
                )
            else:
                yield Static(
                    "Running the worker uses electricity, memory and bandwidth, and can slow down other apps. "
                    "F3 stops the worker after accepted requests finish.",
                    classes="horde-card",
                )
            if self._allow_start:
                yield Button(
                    "Save and start simulation" if self._demo else "Save and start", variant="success", id="gs-start"
                )
            elif not self._demo:
                yield Static("The worker is running. Restart it to apply these settings.")
            yield Button("Save, start later" if self._allow_start else "Save changes", id="gs-later")
            yield Button("Change something", id="gs-back")

    def action_back(self) -> None:
        """Return to editing without writing the file."""
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Commit only when the user selects a save action."""
        self.dismiss(None if event.button.id == "gs-back" else event.button.id)


class GettingStartedScreen(Screen[bool]):
    """The full-page setup surface; dismisses True once bridgeData has been written."""

    BINDINGS = [Binding("escape", "close", "Close")]

    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (110, "-normal"), (150, "-wide")]
    """Three readable option columns need about 110 columns; below that they stack."""

    DEFAULT_CSS = """
    GettingStartedScreen {
        background: $surface;
    }
    GettingStartedScreen #gs-page {
        padding: 1 2;
    }
    /* Containers default to filling their parent, which on a scrolling page squeezes the cards inside
       them to nothing and pads the details card with dead rows. Every container here sizes to content. */
    GettingStartedScreen #gs-presets,
    GettingStartedScreen #gs-preset-row,
    GettingStartedScreen #gs-civitai,
    GettingStartedScreen #gs-text,
    GettingStartedScreen #gs-processing,
    GettingStartedScreen .gs-preset {
        height: auto;
    }
    /* One frame around the whole choice, so the three options read as one pick-one control rather than
       three unrelated ideas. The options themselves carry no border, only a selection background. */
    GettingStartedScreen #gs-presets {
        border: round $primary;
        padding: 1 1;
        margin-bottom: 1;
    }
    GettingStartedScreen #gs-preset-row {
        layout: vertical;
    }
    GettingStartedScreen.-normal #gs-preset-row,
    GettingStartedScreen.-wide #gs-preset-row {
        layout: horizontal;
    }
    GettingStartedScreen .gs-preset {
        width: 1fr;
        padding: 0 1;
    }
    GettingStartedScreen .gs-preset.-chosen {
        background: $accent 20%;
    }
    GettingStartedScreen .gs-preset Button {
        width: 100%;
    }
    GettingStartedScreen #gs-stance {
        padding-top: 1;
        color: $text-muted;
    }
    GettingStartedScreen .gs-error {
        color: $error;
    }
    GettingStartedScreen .gs-field-row {
        height: auto;
    }
    GettingStartedScreen .gs-field-row Static {
        width: 1fr;
        height: 3;
        padding-left: 2;
        content-align: left middle;
    }
    GettingStartedScreen Input {
        margin-bottom: 1;
    }
    GettingStartedScreen #gs-forms {
        height: 8;
    }
    """

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        *,
        allow_start: bool = True,
        allowed: Callable[[], bool] = lambda: True,
        demo: bool = False,
    ) -> None:
        """Store the config path only.

        Construction happens inside the caller's click handler, before the screen is even pushed, so
        nothing here may touch the device probe, the disk or the catalog: all of that runs later, off
        the UI thread, and lands on an already-painted page.
        """
        super().__init__()
        self._config_path = config_path
        self._allow_start = allow_start
        self._allowed = allowed
        self._demo = demo
        self._keep_images = False
        self.start_requested = False
        self._has_saved_key = False
        self._text_dir = ""
        self._selected_text: TextModelInfo | None = None
        self._loading_presets = False
        self._revision: str | None = None
        self._dreamer = True
        self._alchemist = False
        self._scribe = False
        self._detected_vram_mb: int | None = None
        self._chosen = SUGGESTED_PRESET
        self._plans: dict[PresetKind, PresetPlan] = {}
        self._custom_models: list[str] | None = None
        """A hand-picked model list that overrides the chosen preset's entries, when the user made one."""

    def compose(self) -> ComposeResult:
        """Lay out the explanation, the presets, the fields that must be filled, and the save action."""
        with VerticalScroll(id="gs-page"):
            yield Static("Getting started", classes="horde-hero horde-card-title")
            yield Static(
                "Simulation mode runs sample jobs without downloading models or earning kudos."
                if self._demo
                else _WHAT_IS_THE_HORDE,
                id="gs-what-is",
                classes="horde-card",
            )
            yield Static(
                "Setup uses a sample account and temporary settings. "
                "The separate Config tab still edits your local file."
                if self._demo
                else _WHAT_IS_NEEDED,
                id="gs-what-needed",
                classes="horde-card",
            )
            yield Static("", id="gs-backend-warning", classes="gs-error")
            yield Checkbox("Generate images", id="gs-dreamer")
            yield Checkbox("Process images (also works without a graphics card)", id="gs-alchemist")
            yield Checkbox("Generate text (beta)", id="gs-scribe")
            yield Static(
                "Sharing one graphics card between text and image generation is experimental.", id="gs-sharing"
            )
            with Vertical(id="gs-processing"):
                yield Static("Processing requests to accept. Select with Space. Captions need an extra model.")
                yield SelectionList[str](id="gs-forms")
            with Vertical(id="gs-text"):
                yield Checkbox(
                    "Use the sample text model" if self._demo else "Let the worker download and run the text model",
                    id="gs-managed",
                )
                yield Button("Choose text model", id="gs-pick-text")
                yield Static("Model name or local path", id="gs-text-label")
                yield Input(id="gs-text-model")
                for key, label in (("max_context_length", "Context length"), ("max_length", "Longest response")):
                    yield Static(f"{label} (tokens)")
                    yield Input(id=f"gs-{key}", type="integer")
            yield Static("What will this computer offer?", id="gs-offer", classes="horde-card-title")
            with Vertical(id="gs-presets"):
                yield Checkbox("Keep current image models and features", id="gs-keep")
                with Horizontal(id="gs-preset-row"):
                    for preset in PRESETS:
                        with Vertical(id=f"gs-preset-{preset.kind.value}", classes="gs-preset"):
                            yield Static(id=f"gs-preset-{preset.kind.value}-body")
                            yield Button("Choose this", id=f"gs-choose-{preset.kind.value}")
                yield Static(id="gs-stance")
            yield Static(id="gs-selection", classes="horde-card")
            with Horizontal(classes="horde-actions"):
                yield Button("Choose my own models instead", id="gs-browse", disabled=self._demo)
            yield Static("Your details", classes="horde-card-title")
            with Vertical(classes="horde-card"):
                yield Static(
                    "Image worker name" if self._demo else "Image worker name (public and unique on the horde)",
                    id="gs-dreamer-label",
                )
                yield Input(placeholder="Worker name", id="gs-name")
                yield Static("", id="gs-name-error", classes="gs-error")
                for role in ("alchemist", "scribe"):
                    yield Static(
                        f"{role.capitalize()} worker name" + ("" if self._demo else " (public and unique)"),
                        id=f"gs-{role}-label",
                    )
                    yield Input(placeholder=f"{role.capitalize()} name", id=f"gs-{role}-name")
                yield Static("Sample account" if self._demo else f"API key (free from {REGISTER_URL})")
                yield Input(placeholder="API key", password=True, id="gs-api-key", disabled=self._demo)
                yield Static("", id="gs-api-key-error", classes="gs-error")
                with Vertical(id="gs-civitai"):
                    yield Static(
                        "Civitai token (optional). Without a saved token, LoRA jobs stay off. "
                        "You can add a token and enable LoRA later in Config.",
                    )
                    yield Input(placeholder="Civitai API token", password=True, id="gs-civitai-token")
                with Horizontal(classes="gs-field-row", id="gs-content"):
                    yield Switch(id="gs-nsfw")
                    yield Static(
                        "Accept adult requests for image and text generation.",
                    )
            with Horizontal(classes="horde-actions"):
                yield Button("Review setup", id="gs-save", variant="success")
                yield Button("Close without saving", id="gs-close")
            yield Static("", id="gs-save-error", classes="gs-error")

    def on_mount(self) -> None:
        """Initialise once the composed children are fully mounted.

        The screen's own mount fires while its nested compose results can still be mounting, so a query
        from here can miss a widget inside a nested container. Deferring one refresh removes the race.
        """
        self.call_after_refresh(self._initialise)

    def _initialise(self) -> None:
        """Paint the page from what is already known, then gather the rest in the background."""
        if not self._allowed():
            self.dismiss(False)
            return
        self._seed_from_config()
        self.query_one("#gs-presets", Vertical).border_title = "Pick one"
        self._render_presets()
        # The page opens on its explanation, which is the reason it exists. Focusing a field would
        # scroll the reader past it, so the first field is reached by Tab or by clicking it.
        self.query_one("#gs-page", VerticalScroll).scroll_home(animate=False)

    def _seed_from_config(self) -> None:
        """Pre-fill the fields with what bridgeData already holds, ignoring the template placeholders."""
        try:
            data, self._revision = load_revision(self._config_path)
        except Exception:  # noqa: BLE001 - an unreadable config just means nothing to pre-fill
            return
        cpu = not self._demo and (presets._detect_installed_torch_build() or "").startswith("cpu")
        self._keep_images = configuration.can_keep_image_settings(data)
        keep = self.query_one("#gs-keep", Checkbox)
        keep.display = self._keep_images
        keep.value = self._keep_images
        self._dreamer = not cpu and bool(data.get("dreamer", True))
        self._alchemist = bool(data.get("alchemist"))
        self._scribe = bool(data.get("scribe"))
        if cpu:
            self.query_one("#gs-dreamer", Checkbox).disabled = True
            self.query_one("#gs-backend-warning", Static).update(
                "This installation uses the CPU. Image generation needs graphics card support."
            )
            self._alchemist = self._alchemist or not self._scribe
        for role, enabled in (("dreamer", self._dreamer), ("alchemist", self._alchemist), ("scribe", self._scribe)):
            self.query_one(f"#gs-{role}", Checkbox).value = enabled
        tasks = data.get("forms") or ALCHEMY_FORMS
        for task in ALCHEMY_FORMS:
            offered = task in tasks and (task != "caption" or bool(data.get("alchemy_caption_enabled")))
            self.query_one("#gs-forms", SelectionList).add_option(
                (configuration.PROCESSING_LABELS[task], task, offered)
            )
        self._text_dir = _config_str(data, "text_models_dir")
        self.query_one("#gs-managed", Checkbox).value = bool(data.get("text_backend_managed", True))
        self.query_one("#gs-managed", Checkbox).disabled = self._demo
        self.query_one("#gs-text-model", Input).value = _config_str(data, "text_model")
        for key in ("max_context_length", "max_length"):
            self.query_one(f"#gs-{key}", Input).value = str(
                data.get(key, configuration.editable_fields()[key].default())
            )
        for role, enabled, placeholder in (
            ("alchemist", self._alchemist, ALCHEMIST_NAME_RESERVED_DEFAULT),
            ("scribe", self._scribe, SCRIBE_NAME_RESERVED_DEFAULT),
        ):
            self.query_one(f"#gs-{role}-label").display = enabled
            widget = self.query_one(f"#gs-{role}-name", Input)
            widget.display = enabled
            name = _config_str(data, f"{role}_name")
            if name != placeholder:
                widget.value = name
        self._show_roles()
        name = _config_str(data, "dreamer_name")
        if name and name != DEFAULT_DREAMER_NAME:
            self.query_one("#gs-name", Input).value = name
        api_key = _config_str(data, "api_key")
        self._has_saved_key = api_key not in ("", DEFAULT_API_KEY)
        if self._demo:
            self.query_one("#gs-api-key", Input).placeholder = "No API key required"
        elif self._has_saved_key:
            self.query_one("#gs-api-key", Input).placeholder = "Saved. Leave blank to keep this key."
        with_nsfw = data.get("nsfw") if hasattr(data, "get") else None
        self.query_one("#gs-nsfw", Switch).value = bool(with_nsfw) and api_key not in ("", DEFAULT_API_KEY)
        if _config_str(data, "civitai_api_token"):
            self.query_one("#gs-civitai-token", Input).placeholder = "Saved. Leave blank to keep this token."
        if self._demo:
            self.query_one("#gs-text-model", Input).value = configuration._DEMO_TEXT[0].name
            self.query_one("#gs-text-model", Input).disabled = True
            self.query_one("#gs-pick-text", Button).disabled = True

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Keep existing choices in the form while hiding the settings of disabled roles."""
        if self._revision is not None:
            self._show_roles()
            if event.checkbox.id == "gs-keep":
                self._keep_images = event.checkbox.value
                self._render_presets()

    def _show_roles(self) -> None:
        self._dreamer = self.query_one("#gs-dreamer", Checkbox).value
        self._alchemist = self.query_one("#gs-alchemist", Checkbox).value
        self._scribe = self.query_one("#gs-scribe", Checkbox).value
        for control in ("offer", "presets", "selection", "browse", "name", "name-error", "dreamer-label"):
            self.query_one(f"#gs-{control}").display = self._dreamer
        for role, enabled in (("alchemist", self._alchemist), ("scribe", self._scribe)):
            self.query_one(f"#gs-{role}-label").display = enabled
            self.query_one(f"#gs-{role}-name").display = enabled
        self.query_one("#gs-content").display = self._dreamer or self._scribe
        self.query_one("#gs-sharing").display = self._dreamer and self._scribe
        self.query_one("#gs-processing").display = self._alchemist
        self.query_one("#gs-text").display = self._scribe
        for control in ("pick-text", "text-label", "text-model"):
            self.query_one(f"#gs-{control}").display = self.query_one("#gs-managed", Checkbox).value
        self._update_civitai_visibility()
        if self._dreamer and not self._loading_presets:
            self._loading_presets = True
            if self._demo:
                self._plans = configuration._plans(demo=True, total_vram_mb=None)
            else:
                self._start_background_load()

    def _choose_text(self) -> None:
        picker = TextModelPickerModal(self._text_dir)

        def selected(name: str | None) -> None:
            if name and (model := picker.selected_model):
                self._selected_text = model
                self.query_one("#gs-text-model", Input).value = name
                if model.context:
                    self.query_one("#gs-max_context_length", Input).value = str(model.context)
                self.query_one("#gs-max_length", Input).value = "512"

        self.app.push_screen(picker, selected)

    # region presets

    def _start_background_load(self) -> None:
        """Gather everything the presets need off the UI thread, on an already-painted page.

        One worker covers the whole open path: the device probe (a subprocess that takes seconds), the
        catalog and usage-stat fetch, and the planning that prices each preset against the disk. Results
        arrive in two passes so the page fills in as soon as each is known rather than at the end.
        """
        self.run_worker(self._load_page_data_blocking, thread=True, exclusive=True, group="getting-started-load")

    def _load_page_data_blocking(self) -> None:
        """Probe, load and plan for the worker thread; every step degrades to "unknown" on failure."""
        total_vram_mb = presets._detect_total_vram_mb()
        warning = presets._backend_mismatch_warning(total_vram_mb)
        self._publish_page_data(total_vram_mb, warning)
        if presets._testing_mode():
            return
        from horde_worker_regen.tui.catalog_cache import CATALOG_CACHE

        try:
            CATALOG_CACHE.ensure_loaded(want_popularity=True)
        except Exception:  # noqa: BLE001 - offline is a quieter page, never an error state
            return
        self._publish_page_data(total_vram_mb, warning)

    def _publish_page_data(self, total_vram_mb: int | None, warning: str) -> None:
        """Plan against whatever is cached now and hand the result to the UI thread (worker thread)."""
        catalog, popularity = presets._catalog_state()
        plans = build_preset_plans(catalog, popularity, presets._catalog_records(), total_vram_mb=total_vram_mb)
        self.app.call_from_thread(self._apply_page_data, total_vram_mb, warning, plans)

    def _apply_page_data(
        self,
        total_vram_mb: int | None,
        warning: str,
        plans: dict[PresetKind, PresetPlan],
    ) -> None:
        """Adopt background results and redraw. A late arrival on a closed page is dropped.

        The card the operator picked is never taken away by data landing afterwards: only the entries
        and the pricing behind each option are replaced, so a bigger card arriving late can widen the
        recommended selection without moving the choice.
        """
        if not self.is_mounted:
            return
        self._detected_vram_mb = total_vram_mb
        self._plans = plans
        with contextlib.suppress(NoMatches):
            self.query_one("#gs-backend-warning", Static).update(warning)
            self._render_presets()

    def _render_presets(self) -> None:
        """Draw the options from what is currently known, including "still checking"."""
        for preset in PRESETS:
            plan = self._plans.get(preset.kind)
            self.query_one(f"#gs-preset-{preset.kind.value}-body", Static).update(self._preset_text(preset, plan))
            card = self.query_one(f"#gs-preset-{preset.kind.value}", Vertical)
            card.set_class(not self._keep_images and preset.kind is self._chosen, "-chosen")
            button = self.query_one(f"#gs-choose-{preset.kind.value}", Button)
            # An option is only refused once it is priced and known not to fit; while the figures are
            # still being gathered every option stays live.
            button.disabled = plan is not None and not plan.selectable
            button.label = "Chosen" if not self._keep_images and preset.kind is self._chosen else "Choose this"
        self.query_one("#gs-stance").display = not self._keep_images
        self.query_one("#gs-stance", Static).update(
            Text.assemble(("This choice accepts: ", "grey62"), (PRESETS_BY_KIND[self._chosen].stance, "")),
        )
        self._update_selection_text()
        self._update_civitai_visibility()

    def _update_civitai_visibility(self) -> None:
        """Show the Civitai token only while the chosen stance accepts LoRA work, which is what needs it."""
        wants_lora = PRESETS_BY_KIND[self._chosen].features.get("allow_lora", False)
        self.query_one("#gs-civitai", Vertical).display = (
            self._dreamer and wants_lora and not (self._keep_images or self._demo)
        )

    def _preset_text(self, preset: Preset, plan: PresetPlan | None) -> Text:
        """One option: its marker and title, what it offers, and what it costs (or that we are looking).

        The radio marker shows that only one option can be selected, so the three options read as one choice before
        anything is clicked. ``plan`` is None while the figures are still being gathered.
        """
        chosen = not self._keep_images and preset.kind is self._chosen
        heading = f"{'◉' if chosen else '○'} {preset.title}"
        if preset.kind is SUGGESTED_PRESET and not self._keep_images:
            heading += "  (suggested)"
        title_style = "bold" if chosen else "bold grey70"
        offer = (
            presets.recommendation_note(self._detected_vram_mb)
            if preset.kind is SUGGESTED_PRESET and not self._demo and plan
            else preset.offer
        )
        body = Text.assemble((f"{heading}\n", title_style), (f"{offer}\n", ""))
        if self._demo:
            body.append("No models are downloaded during simulation.", "grey70")
            return body
        if plan is None:
            body.append("Checking what this needs on disk…", "grey62")
            return body
        body.append(plan.disk_sentence(), "grey70" if plan.selectable else "yellow")
        return body

    def _update_selection_text(self) -> None:
        """List the models the current choice will load, so the download is never a surprise."""
        static = self.query_one("#gs-selection", Static)
        if self._keep_images:
            static.update("Keeping current models and features. Choosing a preset replaces them.")
            return
        if self._custom_models is not None:
            names = ", ".join(self._custom_models) or "(none)"
            static.update(Text.assemble(("Your selection: ", "grey62"), (names, "bold")))
            return
        plan = self._plans.get(self._chosen)
        title = PRESETS_BY_KIND[self._chosen].title
        if plan is None:
            static.update(Text.assemble((f"{title}: ", "grey62"), ("working out what it will load…", "grey70")))
            return
        if not plan.model_names:
            detail = "the model list loads when the catalog is available"
            static.update(Text.assemble((f"{title}: ", "grey62"), (detail, "grey70")))
            return
        static.update(Text.assemble((f"{title} loads: ", "grey62"), (", ".join(plan.model_names), "bold")))

    def _choose(self, kind: PresetKind) -> None:
        """Adopt a preset, discarding any hand-picked list so the two cannot silently disagree."""
        self._chosen = kind
        self._keep_images = False
        self.query_one("#gs-keep", Checkbox).value = False
        self._custom_models = None
        self._render_presets()

    def _browse_models(self) -> None:
        """Open the model picker seeded with the current selection."""
        exclude = {entry for entry in self._model_entries() if not is_meta_instruction(entry)}
        self.app.push_screen(ModelPickerModal(exclude=exclude), self._on_models_chosen)

    def _on_models_chosen(self, chosen: ModelPickerResult | list[str] | None) -> None:
        """Adopt a hand-picked model list, which replaces the chosen preset's model entries."""
        if isinstance(chosen, ModelPickerResult):
            chosen = chosen.add
        if not chosen:
            return
        self._keep_images = False
        self.query_one("#gs-keep", Checkbox).value = False
        self._custom_models = list(chosen)
        self._update_selection_text()

    def _model_entries(self) -> list[str]:
        """The ``models_to_load`` entries the current choice would write."""
        if self._custom_models is not None:
            return list(self._custom_models)
        plan = self._plans.get(self._chosen)
        if plan is not None and plan.entries:
            return list(plan.entries)
        return suggested_default_models()

    # endregion

    # region validation

    def _api_key(self) -> str:
        """The trimmed API key currently entered."""
        return self.query_one("#gs-api-key", Input).value.strip()

    def _worker_name(self) -> str:
        """The trimmed worker name currently entered."""
        return self.query_one("#gs-name", Input).value.strip()

    def _validate_api_key(self) -> bool:
        """Require a non-empty, non-placeholder API key."""
        error = self.query_one("#gs-api-key-error", Static)
        key = self._api_key()
        if (not key and not self._has_saved_key) or key == DEFAULT_API_KEY:
            error.update("Enter your API key (the default placeholder will not work).")
            return False
        error.update("")
        return True

    def _validate_name(self) -> bool:
        """Require a non-empty worker name that is not the default placeholder."""
        error = self.query_one("#gs-name-error", Static)
        name = self._worker_name()
        if not name or name == DEFAULT_DREAMER_NAME:
            error.update("Choose a unique worker name (not the default).")
            return False
        error.update("")
        return True

    def _run_advisory(self, coro: Coroutine[Any, Any, None], *, group: str) -> None:
        """Run an advisory coroutine off the UI thread, or discard it under the test harness."""
        if self._demo or presets._testing_mode():
            coro.close()
            return
        self.run_worker(coro, group=group, exclusive=True)

    async def _advisory_key_check(self, api_key: str) -> None:
        """Validate the API key against the horde and toast a hint if it was rejected."""
        result = await asyncio.to_thread(verify_api_key, api_key)
        if result.status is AdvisoryStatus.PROBLEM:
            self.app.notify(
                f"The horde did not accept that API key ({result.detail or 'rejected'}). "
                "Check it before you start the worker.",
                title="API key",
                severity="warning",
                timeout=8,
            )
        elif result.status is AdvisoryStatus.OK and result.detail:
            self.app.notify(f"API key validated for user '{result.detail}'.", title="API key", timeout=4)

    async def _advisory_name_check(self, worker_name: str) -> None:
        """Warn if the chosen worker name is already taken on the horde."""
        result = await asyncio.to_thread(check_worker_name_available, worker_name)
        if result.status is AdvisoryStatus.PROBLEM:
            self.app.notify(
                f"A worker named '{worker_name}' already exists on the horde. If it is not yours, pick "
                "a different name or you will get a 'wrong credentials' error.",
                title="Worker name",
                severity="warning",
                timeout=8,
            )

    # endregion

    def _review_text(self, data: Mapping[str, Any]) -> str:
        lines = ["These names stay in the temporary settings file." if self._demo else "Worker names are public."]
        if self._dreamer and self._keep_images:
            lines.append(f"Generate images as {data['dreamer_name']}. Keep current image models and features.")
        elif self._dreamer:
            plan = self._plans.get(self._chosen)
            disk = plan.disk_sentence() if plan and not self._custom_models else "Download size unknown."
            if self._demo:
                disk = ""
            lines.append(f"Generate images as {data['dreamer_name']} with {', '.join(data['models_to_load'])}. {disk}")
            if not data.get("civitai_api_token") and not self._demo:
                lines.append("LoRA stays off. Models that need a Civitai sign-in cannot download without a token.")
        if self._alchemist:
            tasks = " · ".join(configuration.PROCESSING_LABELS.get(task, task) for task in data["forms"])
            lines.append(f"Process images as {data['alchemist_name']}\n{tasks}")
        if self._scribe:
            backend = "your existing text service"
            if data["text_backend_managed"]:
                backend = data["text_model"]
                model = self._selected_text
                if model and model.name == backend:
                    if model.on_disk:
                        backend += " (installed)"
                    elif model.size_bytes:
                        backend += f" ({human_bytes(model.size_bytes)} download)"
            lines.append(
                f"Generate text as {data['scribe_name']} using {backend}. "
                f"Context {data['max_context_length']} tokens, responses up to {data['max_length']} tokens."
            )
        if self._dreamer or self._scribe:
            lines.append(f"Generation requests marked as adult are {'on' if data['nsfw'] else 'off'}.")
        return "\n\n".join(lines)

    def _review(self) -> None:
        """Validate and freeze the edited document. Only an explicit confirmation writes it."""
        name_ok = not self._dreamer or self._validate_name()
        key_ok = self._validate_api_key()
        if not (name_ok and key_ok):
            return
        error = self.query_one("#gs-save-error", Static)
        if not self._allowed():
            error.update("The worker connection changed. Reconnect and reopen setup.")
            return
        if self._revision is None:
            error.update("Could not read settings. Check bridgeData.yaml before saving.")
            return
        try:
            if not (self._dreamer or self._alchemist or self._scribe):
                error.update("Choose at least one way to help.")
                return
            data, revision = load_revision(self._config_path)
            if revision != self._revision:
                error.update("Settings changed elsewhere. Reopen Getting started before saving.")
                return
            original = deepcopy(data)
            data.update(dreamer=self._dreamer, alchemist=self._alchemist, scribe=self._scribe)
            if self._api_key():
                data["api_key"] = self._api_key()
            if self._alchemist:
                tasks = list(self.query_one("#gs-forms", SelectionList).selected)
                if not tasks:
                    error.update("Choose at least one image processing task.")
                    return
                data["forms"] = tasks
                data["alchemy_caption_enabled"] = "caption" in tasks
            if self._scribe:
                data["text_backend_managed"] = self.query_one("#gs-managed", Checkbox).value
                if data["text_backend_managed"]:
                    model = self.query_one("#gs-text-model", Input).value.strip()
                    if not model:
                        error.update("Choose a text model or enter its local path.")
                        return
                    picked = self._selected_text and self._selected_text.name == model
                    if (
                        not self._demo
                        and not picked
                        and model != _config_str(original, "text_model")
                        and not Path(model).is_file()
                    ):
                        error.update("Choose a model from the catalogue or enter a path to an existing file.")
                        return
                    data["text_model"] = model
                for key in ("max_context_length", "max_length"):
                    try:
                        data[key] = coerce_value(
                            configuration.editable_fields()[key], self.query_one(f"#gs-{key}", Input).value
                        )
                    except ValueError as invalid:
                        error.update(Text(str(invalid)))
                        return
            if self._dreamer:
                data["dreamer_name"] = self._worker_name()
            for role, enabled in (("alchemist", self._alchemist), ("scribe", self._scribe)):
                if enabled:
                    data[f"{role}_name"] = self.query_one(f"#gs-{role}-name", Input).value.strip()
            errors = name_errors(data)
            if errors:
                error.update(errors[0][1])
                return
            if self._dreamer or self._scribe or _config_str(original, "api_key") in ("", DEFAULT_API_KEY):
                data["nsfw"] = self.query_one("#gs-nsfw", Switch).value
            if self._dreamer and not self._keep_images:
                plan = self._plans.get(self._chosen)
                if self._custom_models is None and plan is None:
                    error.update("Still checking image presets. Try again when the choices are ready.")
                    return
                if self._custom_models is None and plan is not None and not plan.selectable:
                    error.update("Choose an available preset or select your own models.")
                    return
                token = self.query_one("#gs-civitai-token", Input).value.strip()
                if token:
                    data["civitai_api_token"] = token
                data.update(
                    presets.image_settings(
                        PRESETS_BY_KIND[self._chosen],
                        self._model_entries(),
                        has_token=bool(_config_str(data, "civitai_api_token")),
                    )
                )
            existing = frozenset(validate_config_interlocks(configuration._state(original)))
            summary = self._review_text(data)
            if self._dreamer and not self._keep_images:
                for key in FEATURE_KEYS:
                    if data[key] != original.get(key):
                        label = configuration.editable_fields()[key].label
                        summary += f"\n{label} will be {'on' if data[key] else 'off'}."
            for issue in validate_config_interlocks(configuration._state(data)):
                if blocks_save(issue, existing):
                    error.update(Text(issue.message))
                    return
                if issue not in existing:
                    summary += f"\n\n{issue.message}"
        except (YAMLError, ValueError):
            error.update("Could not read settings. Check bridgeData.yaml and reopen Getting started.")
            return
        except OSError as write_error:
            error.update(f"Could not write {self._config_path}: {write_error}")
            return

        def confirm(choice: str | None) -> None:
            if choice not in ("gs-start", "gs-later"):
                return
            if not self._allowed():
                error.update("The worker connection changed. Reconnect and reopen setup.")
                return
            try:
                save_config(data, self._config_path, expected_revision=revision)
            except (YAMLError, ValueError, OSError) as write_error:
                error.update(Text(f"Could not save settings. {write_error}"))
                return
            if not self._demo:
                recorded = history.record(self._config_path, data=original)
                if not history.record(self._config_path, data=data) or not recorded:
                    self.notify("Settings saved, but history could not be updated.", severity="warning")
            self.start_requested = choice == "gs-start"
            self.dismiss(True)

        self.app.push_screen(_SetupReview(summary, allow_start=self._allow_start, demo=self._demo), confirm)

    def action_close(self) -> None:
        """Leave the page without writing anything; the dashboard stays usable."""
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Route the preset choices, the picker, and the save/close actions."""
        button_id = event.button.id or ""
        if button_id.startswith("gs-choose-"):
            self._choose(PresetKind(button_id.removeprefix("gs-choose-")))
        elif button_id == "gs-browse":
            self._browse_models()
        elif button_id == "gs-pick-text":
            self._choose_text()
        elif button_id == "gs-save":
            self._review()
        elif button_id == "gs-close":
            self.action_close()

    def on_input_blurred(self, event: Input.Blurred) -> None:
        """Ask the horde about a completed field, without ever blocking the page on the answer."""
        value = event.input.value.strip()
        if not value:
            return
        if event.input.id in ("gs-name", "gs-alchemist-name", "gs-scribe-name") and value != DEFAULT_DREAMER_NAME:
            self._run_advisory(self._advisory_name_check(value), group=f"name-check-{event.input.id}")
        elif event.input.id == "gs-api-key" and value != DEFAULT_API_KEY:
            self._run_advisory(self._advisory_key_check(value), group="key-check")


__all__ = [
    "DEFAULT_API_KEY",
    "DEFAULT_DREAMER_NAME",
    "FEATURE_KEYS",
    "PRESETS",
    "PRESETS_BY_KIND",
    "SUGGESTED_PRESET",
    "GettingStartedScreen",
    "Preset",
    "PresetKind",
    "PresetPlan",
    "build_preset_plans",
    "is_setup_incomplete",
    "preset_entries",
    "resolve_preset_models",
    "suggested_default_models",
]
