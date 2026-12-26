"""The Textual Getting started page for worker identity and image presets.

The page uses the configured roles. Each enabled role needs its own worker name.
The Config editor handles other role-specific options including the text model and
alchemy forms. A contributor can return to this page from Simple home.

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
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from rich.text import Text
from ruamel.yaml.error import YAMLError
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.widgets import Button, Input, Static, Switch

from horde_worker_regen.dashboard import presets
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
    DEFAULT_CONFIG_PATH,
    SCRIBE_NAME_RESERVED_DEFAULT,
    load_revision,
    save_config,
)
from horde_worker_regen.tui.config_form import (
    DREAMER_NAME_RESERVED_DEFAULT as DEFAULT_DREAMER_NAME,
)
from horde_worker_regen.tui.horde_validation import AdvisoryStatus, check_worker_name_available, verify_api_key
from horde_worker_regen.tui.model_catalog import is_meta_instruction
from horde_worker_regen.tui.widgets.model_picker import ModelPickerModal, ModelPickerResult

REGISTER_URL = "https://aihorde.net/register"


def _config_str(data: Any, key: str) -> str:  # noqa: ANN401 - ruamel CommentedMap / dict
    """Read a string value from loaded YAML data, returning an empty string when absent."""
    try:
        value = data.get(key)
    except AttributeError:
        return ""
    return "" if value is None else str(value).strip()


_WHAT_IS_THE_HORDE = (
    "The AI Horde is a crowdsourced image service. People donate time on their graphics cards, anyone "
    "can ask for images without paying, and the contributors earn kudos for the work they do. This "
    "computer becomes one of those contributors."
)

_WHAT_IS_NEEDED = (
    "Three things get a worker running:\n\n"
    "  A worker name. This is how the horde tells your computer apart from everyone else's, and it is "
    "shown publicly, so it has to be one nobody else has taken.\n\n"
    "  An API key. It credits the kudos you earn to your account. A key is free from "
    + REGISTER_URL
    + " (type that address into a browser).\n\n"
    "  Models on disk. A request can only be served by a computer that already holds the model it asks "
    "for, so the models you offer are downloaded first. The sizes below are how much each choice "
    "downloads to your drive before it can serve a request."
)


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
    """

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        """Store the config path only.

        Construction happens inside the caller's click handler, before the screen is even pushed, so
        nothing here may touch the device probe, the disk or the catalog: all of that runs later, off
        the UI thread, and lands on an already-painted page.
        """
        super().__init__()
        self._config_path = config_path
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
            yield Static(_WHAT_IS_THE_HORDE, id="gs-what-is", classes="horde-card")
            yield Static(_WHAT_IS_NEEDED, id="gs-what-needed", classes="horde-card")
            yield Static("", id="gs-backend-warning", classes="gs-error")
            yield Static("What will this computer offer?", id="gs-offer", classes="horde-card-title")
            with Vertical(id="gs-presets"):
                with Horizontal(id="gs-preset-row"):
                    for preset in PRESETS:
                        with Vertical(id=f"gs-preset-{preset.kind.value}", classes="gs-preset"):
                            yield Static(id=f"gs-preset-{preset.kind.value}-body")
                            yield Button("Choose this", id=f"gs-choose-{preset.kind.value}")
                yield Static(id="gs-stance")
            yield Static(id="gs-selection", classes="horde-card")
            with Horizontal(classes="horde-actions"):
                yield Button("Choose my own models instead", id="gs-browse")
            yield Static("Your details", classes="horde-card-title")
            with Vertical(classes="horde-card"):
                yield Static("Image worker name (public and unique on the horde)", id="gs-dreamer-label")
                yield Input(placeholder="Worker name", id="gs-name")
                yield Static("", id="gs-name-error", classes="gs-error")
                for role in ("alchemist", "scribe"):
                    yield Static(f"{role.capitalize()} worker name (public and unique)", id=f"gs-{role}-label")
                    yield Input(placeholder=f"{role.capitalize()} name", id=f"gs-{role}-name")
                yield Static(f"API key (free from {REGISTER_URL})")
                yield Input(placeholder="API key", password=True, id="gs-api-key")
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
                yield Button("Save and close", id="gs-save", variant="success")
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
        self._seed_from_config()
        self.query_one("#gs-presets", Vertical).border_title = "Pick one"
        self._render_presets()
        if self._dreamer:
            self._start_background_load()
        # The page opens on its explanation, which is the reason it exists. Focusing a field would
        # scroll the reader past it, so the first field is reached by Tab or by clicking it.
        self.query_one("#gs-page", VerticalScroll).scroll_home(animate=False)

    def _seed_from_config(self) -> None:
        """Pre-fill the fields with what bridgeData already holds, ignoring the template placeholders."""
        try:
            data, self._revision = load_revision(self._config_path)
        except Exception:  # noqa: BLE001 - an unreadable config just means nothing to pre-fill
            return
        self._dreamer = bool(data.get("dreamer", True))
        self._alchemist = bool(data.get("alchemist"))
        self._scribe = bool(data.get("scribe"))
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
        for control in ("offer", "presets", "selection", "browse", "name", "name-error", "dreamer-label"):
            self.query_one(f"#gs-{control}").display = self._dreamer
        self.query_one("#gs-content").display = self._dreamer or self._scribe
        if not self._dreamer:
            self.query_one("#gs-what-is", Static).update("Help people by contributing to the AI Horde.")
            self.query_one("#gs-what-needed", Static).update(
                "Set a public name for each enabled role. Open Config to choose processing tasks or a text model."
            )
        name = _config_str(data, "dreamer_name")
        if name and name != DEFAULT_DREAMER_NAME:
            self.query_one("#gs-name", Input).value = name
        api_key = _config_str(data, "api_key")
        if api_key and api_key != DEFAULT_API_KEY:
            self.query_one("#gs-api-key", Input).value = api_key
        with_nsfw = data.get("nsfw") if hasattr(data, "get") else None
        self.query_one("#gs-nsfw", Switch).value = bool(with_nsfw) and api_key not in ("", DEFAULT_API_KEY)
        civitai_token = _config_str(data, "civitai_api_token")
        if civitai_token:
            self.query_one("#gs-civitai-token", Input).value = civitai_token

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
            card.set_class(preset.kind is self._chosen, "-chosen")
            button = self.query_one(f"#gs-choose-{preset.kind.value}", Button)
            # An option is only refused once it is priced and known not to fit; while the figures are
            # still being gathered every option stays live.
            button.disabled = plan is not None and not plan.selectable
            button.label = "Chosen" if preset.kind is self._chosen else "Choose this"
        self.query_one("#gs-stance", Static).update(
            Text.assemble(("This choice accepts: ", "grey62"), (PRESETS_BY_KIND[self._chosen].stance, "")),
        )
        self._update_selection_text()
        self._update_civitai_visibility()

    def _update_civitai_visibility(self) -> None:
        """Show the Civitai token only while the chosen stance accepts LoRA work, which is what needs it."""
        wants_lora = PRESETS_BY_KIND[self._chosen].features.get("allow_lora", False)
        self.query_one("#gs-civitai", Vertical).display = self._dreamer and wants_lora

    def _preset_text(self, preset: Preset, plan: PresetPlan | None) -> Text:
        """One option: its marker and title, what it offers, and what it costs (or that we are looking).

        The radio marker shows that only one option can be selected, so the three options read as one choice before
        anything is clicked. ``plan`` is None while the figures are still being gathered.
        """
        chosen = preset.kind is self._chosen
        heading = f"{'◉' if chosen else '○'} {preset.title}"
        if preset.kind is SUGGESTED_PRESET:
            heading += "  (suggested)"
        title_style = "bold" if chosen else "bold grey70"
        body = Text.assemble((f"{heading}\n", title_style), (f"{preset.offer}\n", ""))
        if plan is None:
            body.append("Checking what this needs on disk…", "grey62")
            return body
        body.append(plan.disk_sentence(), "grey70" if plan.selectable else "yellow")
        return body

    def _update_selection_text(self) -> None:
        """List the models the current choice will load, so the download is never a surprise."""
        static = self.query_one("#gs-selection", Static)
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
        if not key or key == DEFAULT_API_KEY:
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
        if presets._testing_mode():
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

    def _save(self) -> None:
        """Write the keys this page owns into bridgeData and dismiss, leaving every other key alone."""
        name_ok = not self._dreamer or self._validate_name()
        key_ok = self._validate_api_key()
        if not (name_ok and key_ok):
            return
        error = self.query_one("#gs-save-error", Static)
        if self._revision is None:
            error.update("Could not read settings. Check bridgeData.yaml before saving.")
            return
        try:
            if not (self._dreamer or self._alchemist or self._scribe):
                error.update("Enable a role in Config before setting up this worker.")
                return
            data, revision = load_revision(self._config_path)
            if revision != self._revision:
                error.update("Settings changed elsewhere. Reopen Getting started before saving.")
                return
            data["api_key"] = self._api_key()
            if self._dreamer:
                data["dreamer_name"] = self._worker_name()
            for role, enabled in (("alchemist", self._alchemist), ("scribe", self._scribe)):
                if enabled:
                    data[f"{role}_name"] = self.query_one(f"#gs-{role}-name", Input).value.strip()
            errors = name_errors(data)
            if errors:
                error.update(errors[0][1])
                return
            if self._dreamer or self._scribe:
                data["nsfw"] = self.query_one("#gs-nsfw", Switch).value
            if self._dreamer:
                plan = self._plans.get(self._chosen)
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
            save_config(data, self._config_path, expected_revision=self._revision)
        except (YAMLError, ValueError):
            error.update("Could not read settings. Check bridgeData.yaml and reopen Getting started.")
            return
        except OSError as write_error:
            error.update(f"Could not write {self._config_path}: {write_error}")
            return
        self.dismiss(True)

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
        elif button_id == "gs-save":
            self._save()
        elif button_id == "gs-close":
            self.action_close()

    def on_input_blurred(self, event: Input.Blurred) -> None:
        """Ask the horde about a completed field, without ever blocking the page on the answer."""
        value = event.input.value.strip()
        if not value:
            return
        if event.input.id == "gs-name" and value != DEFAULT_DREAMER_NAME:
            self._run_advisory(self._advisory_name_check(value), group="name-check")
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
