"""The config editor: a full form over bridgeData.yaml with model controls and bounds validation."""

from __future__ import annotations

import contextlib
import enum
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    Rule,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    TextArea,
)

from horde_worker_regen.app_state import (
    DisplayDensity,
    ExperienceLevel,
    KnownGpu,
    KnownGpuInventory,
    OverviewViewMode,
)
from horde_worker_regen.dashboard import configuration, history
from horde_worker_regen.dashboard.configuration import custom_model_draft
from horde_worker_regen.tui.config_form import (
    CONFIG_FIELDS,
    CONFIG_SUBTABS,
    DEFAULT_CONFIG_PATH,
    MAX_THROUGHPUT_MODE_EFFECTIVE_VALUES,
    MODELS_TO_LOAD_KEY,
    MODELS_TO_SKIP_KEY,
    SECTION_GUIDANCE,
    SIMPLE_SUBTABS,
    ConfigField,
    FieldKind,
    coerce_value,
    current_value,
    describe_process_plan,
    estimate_inference_processes_per_card,
    field_key_present,
    format_number,
    format_yaml_value,
    load_revision,
    read_gpu_device_indices,
    save_config,
    set_field_value,
    validate_identity_names,
)
from horde_worker_regen.tui.config_presets import (
    BUILT_IN_PRESETS,
    ConfigPreset,
    PresetChange,
    diff_preset,
    initially_selected,
)
from horde_worker_regen.tui.config_validation import (
    ConfigValidationIssue,
    ConfigValidationSeverity,
    blocks_save,
    validate_config_interlocks,
)
from horde_worker_regen.tui.responsive import ResponsiveModalScreen
from horde_worker_regen.tui.widgets.config_tools import ConfigTools, EditorPreferences, MergeEdits, RecoveredEdits
from horde_worker_regen.tui.widgets.custom_model_builder import CustomModelBuilderModal, CustomModelBuilderResult
from horde_worker_regen.tui.widgets.experience import DashboardPreferencesView
from horde_worker_regen.tui.widgets.gpu_overrides_editor import GpuOverridesEditor
from horde_worker_regen.tui.widgets.model_list_editor import ModelListEditor
from horde_worker_regen.tui.widgets.model_manager import ModelManagerView
from horde_worker_regen.tui.widgets.text_model_picker import TextModelPickerModal

if TYPE_CHECKING:
    from textual.timer import Timer

    from horde_worker_regen.process_management.ipc.supervisor_channel import CardSnapshot

_FIELD_BY_KEY = {field.key: field for field in CONFIG_FIELDS}
_MODELS_SECTION = "Models"
# The dashboard's own settings. Composed onto the appearance page rather than bundled into a
# CONFIG_SUBTABS entry, because that page is the one never withheld by experience level.
_DASHBOARD_SECTION = "Dashboard"
# The section whose fields drive the (non-obvious) inference-process count; a live preview is appended here.
_THROUGHPUT_SECTION = "Throughput"
# The scribe's model field and the folder its picker resolves on-disk presence against.
_TEXT_MODEL_KEY = "text_model"
_TEXT_MODELS_DIR_KEY = "text_models_dir"
_PROCESS_PREVIEW_ID = "config-process-preview"

# The per-card multi-GPU editor is its own sub-tab, mounted after the catalog-driven tabs rather than
# composed from flat ConfigFields (it edits the nested gpu_overrides block, not top-level keys).
_GPU_SUBTAB_LABEL = "Per-GPU"
_GPU_SUBTAB_ID = "cfgtab-per-gpu"

# Which sub-tab a section lives on, so a validation error can name (and jump to) the right page. The
# Dashboard section is composed onto the appearance page directly, so it is mapped here by hand; being
# in this mapping is also what makes a section's fields part of ``_RENDERED_FIELDS`` below.
_SECTION_TO_SUBTAB: dict[str, str] = {section: label for label, sections in CONFIG_SUBTABS for section in sections} | {
    _DASHBOARD_SECTION: _DASHBOARD_SECTION
}
_ADVANCED_SECTIONS: set[str] = {
    section for label, sections in CONFIG_SUBTABS if label == "Advanced" for section in sections
}


def _sentence(message: str) -> str:
    """A message ending in exactly one full stop, so several can be shown one after another."""
    return f"{message.rstrip().rstrip('.')}."


def _advisory_text(issue: ConfigValidationIssue) -> str:
    """A non-blocking finding's text, marking an error that is already in the saved file."""
    if issue.severity is ConfigValidationSeverity.ERROR:
        return f"{_sentence(issue.message)} This is already in the saved file, so it does not block saving."
    return issue.message


# Only fields whose section is bundled into a sub-tab get widgets in ``compose``. A section that is
# absent from ``CONFIG_SUBTABS`` (e.g. the developer-only "Dry-run" flags, which stay editable via YAML
# but are deliberately kept out of the operator UI) is never laid out, so the loops that walk every
# field must iterate this filtered view; querying an uncomposed field raises ``NoMatches``.
_RENDERED_FIELDS: tuple[ConfigField, ...] = tuple(
    field for field in CONFIG_FIELDS if field.section in _SECTION_TO_SUBTAB and not field.hidden
)


def _subtab_id(label: str) -> str:
    """A DOM-safe TabPane id derived from a sub-tab label (e.g. ``Alchemy`` -> ``cfgtab-alchemy``)."""
    slug = "".join(char if char.isalnum() else "-" for char in label.lower())
    while "--" in slug:
        slug = slug.replace("--", "-")
    return f"cfgtab-{slug.strip('-')}"


_DASHBOARD_SUBTAB_LABEL = _DASHBOARD_SECTION
DASHBOARD_SUBTAB_ID = _subtab_id(_DASHBOARD_SUBTAB_LABEL)
"""The appearance page. Always offered, at every level and every density: it is the way back."""

MODELS_SUBTAB_ID = _subtab_id("Models")
"""The single place model selection is edited; other surfaces link here rather than duplicating it."""


_NORMAL_RISK_LEVEL = "normal"
"""The tier every level shows; a field at this tier needs no gating class."""


def _section_risk_classes(section_fields: Sequence[ConfigField]) -> str:
    """Return the leading-space class suffix a section heading should carry for its fields' risk tier.

    Empty unless every field in the section shares one non-normal tier, since a heading may only vanish
    at a level that withholds all of the fields beneath it.
    """
    tiers = {field.risk_level for field in section_fields}
    if len(tiers) != 1:
        return ""
    tier = tiers.pop()
    return "" if tier == _NORMAL_RISK_LEVEL else f" field-{tier}"


def _normalise_form(value: str) -> str:
    """Normalise an alchemy form for comparison (the worker lowercases and underscores forms)."""
    return value.replace("-", "_").lower()


class ConfigLeaveChoice(enum.StrEnum):
    """The user's response to the "you have unsaved config edits" warning when leaving the Config tab."""

    LEAVE = "leave"
    """Navigate away but keep the unsaved edits live in the form (nothing is written to disk)."""
    DISCARD = "discard"
    """Revert the form to the values on disk, then navigate away."""
    STAY = "stay"
    """Cancel the navigation and stay on the Config tab."""
    NEVER = "never"
    """Navigate away and stop warning for the rest of this session."""


class ConfigLeaveModal(ResponsiveModalScreen[ConfigLeaveChoice]):
    """Warns that the Config tab has unsaved edits before the user navigates away."""

    DEFAULT_CSS = """
    ConfigLeaveModal {
        align: center middle;
    }
    ConfigLeaveModal #config-leave-dialog {
        width: 72;
        max-width: 95%;
        height: auto;
        padding: 1 2;
        border: thick $warning;
        background: $surface;
    }
    ConfigLeaveModal #config-leave-dialog Button {
        width: 100%;
        margin-top: 1;
    }
    """

    BINDINGS = [("escape", "stay", "Stay")]

    _BUTTON_CHOICES: dict[str, ConfigLeaveChoice] = {
        "config-leave-keep": ConfigLeaveChoice.LEAVE,
        "config-leave-discard": ConfigLeaveChoice.DISCARD,
        "config-leave-stay": ConfigLeaveChoice.STAY,
        "config-leave-never": ConfigLeaveChoice.NEVER,
    }

    def compose(self) -> ComposeResult:
        """Lay out the warning and the four choices."""
        with Vertical(id="config-leave-dialog"):
            yield Static(self._message(), id="config-leave-message")
            yield Button("Leave (keep my edits in the form)", id="config-leave-keep", variant="primary")
            yield Button("Discard my edits and leave", id="config-leave-discard", variant="warning")
            yield Button("Stay on Config", id="config-leave-stay", variant="default")
            yield Button("Leave and don't warn me again this session", id="config-leave-never", variant="default")

    @staticmethod
    def _message() -> Text:
        """Explain that the edits are not yet saved to disk."""
        return Text.assemble(
            ("Unsaved config edits\n\n", "bold"),
            (
                "You have changes on the Config tab that have not been saved to bridgeData.yaml. "
                "Leaving keeps them in the form for now, but they will be lost if you reload from disk "
                "or close the app. Save them first to apply them to the worker.",
                "grey70",
            ),
        )

    def action_stay(self) -> None:
        """Dismiss as 'stay' when escape is pressed."""
        self.dismiss(ConfigLeaveChoice.STAY)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dismiss with the choice the pressed button represents."""
        choice = self._BUTTON_CHOICES.get(event.button.id or "")
        if choice is not None:
            self.dismiss(choice)


class ConfigPresetModal(ResponsiveModalScreen[dict[str, object] | None]):
    """Preview one built-in preset and let the operator opt out per setting."""

    DEFAULT_CSS = """
    ConfigPresetModal {
        align: center middle;
    }
    ConfigPresetModal #config-preset-dialog {
        width: 90%;
        max-width: 160;
        height: 85%;
        max-height: 46;
        padding: 1 2;
        border: thick $accent;
        background: $surface;
    }
    ConfigPresetModal #config-preset-actions {
        height: 3;
    }
    ConfigPresetModal #config-preset-actions Button {
        margin-right: 1;
    }
    ConfigPresetModal .preset-body {
        height: 1fr;
        overflow-x: auto;
    }
    ConfigPresetModal .preset-group {
        color: $accent;
        text-style: bold;
        padding: 1 1 0 1;
        min-width: 140;
    }
    ConfigPresetModal .preset-row {
        height: auto;
        min-width: 140;
        padding: 0 1;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, current: dict[str, object]) -> None:
        """Store the current config values used for the diff preview."""
        super().__init__()
        self._current = current

    def compose(self) -> ComposeResult:
        """Build the preset picker, all preset bodies, and actions."""
        first = BUILT_IN_PRESETS[0]
        with Vertical(id="config-preset-dialog"):
            yield Label("Apply configuration preset", classes="config-section")
            yield Select(
                [(preset.label, preset.preset_id) for preset in BUILT_IN_PRESETS],
                value=first.preset_id,
                id="config-preset-select",
            )
            yield Static(first.description, id="config-preset-description", classes="config-help")
            for preset in BUILT_IN_PRESETS:
                with VerticalScroll(id=f"config-preset-body-{preset.preset_id}", classes="preset-body") as body:
                    body.display = preset is first
                    if preset.warnings:
                        yield Static("  ".join(preset.warnings), classes="config-guidance")
                    seen_categories: set[str] = set()
                    for change in preset.changes:
                        category = change.category.value
                        if category not in seen_categories:
                            seen_categories.add(category)
                            yield Label(category, classes="preset-group")
                        yield self._preset_checkbox(preset, change)
            with Horizontal(id="config-preset-actions"):
                yield Button("Apply checked changes", id="config-preset-apply", variant="success")
                yield Button("Cancel", id="config-preset-cancel", variant="default")

    def _preset_checkbox(self, preset: ConfigPreset, change: PresetChange) -> Checkbox:
        """Create one selectable row for a preset change."""
        current = self._current.get(change.key)
        selected = initially_selected(change, self._current)
        restart = " (needs restart)" if change.requires_restart else ""
        field = _FIELD_BY_KEY.get(change.key)
        label_key = field.label if field is not None else change.key
        label = f"{label_key}: {current!r} -> {change.value!r}{restart}. {change.rationale}"
        checkbox = Checkbox(
            label,
            value=selected,
            id=f"config-preset-{preset.preset_id}-{change.key}",
            classes="preset-row",
        )
        checkbox.disabled = current == change.value
        return checkbox

    def on_select_changed(self, event: Select.Changed) -> None:
        """Show the selected preset body."""
        preset_id = str(event.value)
        for preset in BUILT_IN_PRESETS:
            with contextlib.suppress(Exception):
                self.query_one(f"#config-preset-body-{preset.preset_id}").display = preset.preset_id == preset_id
        with contextlib.suppress(Exception):
            self.query_one("#config-preset-description", Static).update(_preset_by_id(preset_id).description)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply the checked changes or cancel."""
        if event.button.id == "config-preset-cancel":
            self.dismiss(None)
            return
        if event.button.id != "config-preset-apply":
            return
        preset_id = str(self.query_one("#config-preset-select", Select).value)
        preset = _preset_by_id(preset_id)
        changes: dict[str, object] = {}
        for diff in diff_preset(preset, self._current):
            checkbox = self.query_one(f"#config-preset-{preset.preset_id}-{diff.change.key}", Checkbox)
            if checkbox.value and diff.changed:
                changes[diff.change.key] = diff.change.value
        self.dismiss(changes)

    def action_cancel(self) -> None:
        """Dismiss without applying changes."""
        self.dismiss(None)


def _preset_by_id(preset_id: str) -> ConfigPreset:
    """Return a built-in preset by id."""
    for preset in BUILT_IN_PRESETS:
        if preset.preset_id == preset_id:
            return preset
    return BUILT_IN_PRESETS[0]


@dataclass(frozen=True)
class EditorSource:
    """A confirmed settings file or the reason the dashboard cannot edit it."""

    path: Path | None
    simulation: bool = False
    reason: str = ""


class ConfigEditorView(Vertical):
    """Edit bridgeData.yaml through typed widgets; save and (optionally) reload/restart the worker."""

    DEFAULT_CSS = """
    ConfigEditorView #config-subtabs {
        height: 1fr;
    }
    ConfigEditorView .config-subtab-scroll {
        height: 1fr;
        padding: 0 1;
    }
    ConfigEditorView #config-actions {
        height: 3;
        padding: 0 1;
    }
    ConfigEditorView #config-actions Button {
        min-width: 6;
        margin-right: 1;
    }
    ConfigEditorView #config-actions-spacer {
        width: 1fr;
    }
    ConfigEditorView #config-actions-separator {
        width: 3;
        height: 3;
        content-align: center middle;
        color: $text-muted;
    }
    ConfigEditorView .config-field {
        height: auto;
        padding: 0 1;
    }
    ConfigEditorView .config-row {
        height: 3;
    }
    ConfigEditorView .config-row Label {
        width: 34;
        content-align: left middle;
        height: 3;
    }
    ConfigEditorView .config-help {
        color: $text-disabled;
        padding-left: 1;
    }
    ConfigEditorView .config-section {
        color: $accent;
        text-style: bold;
        padding: 1 1 0 1;
    }
    ConfigEditorView .config-guidance {
        color: $text-muted;
        padding: 0 1;
    }
    ConfigEditorView .config-process-preview {
        color: $accent;
        text-style: italic;
        padding: 1 1 0 1;
    }
    ConfigEditorView #config-effective-summary {
        padding: 0 1;
        color: $text-muted;
    }
    ConfigEditorView #config-change-summary {
        padding: 0 1;
        color: $accent;
    }
    ConfigEditorView #config-live-warnings {
        padding: 0 1;
        color: $warning;
    }
    ConfigEditorView .config-advanced-banner {
        margin: 0 1 1 1;
        padding: 0 1;
        border-left: thick $warning;
        color: $warning;
        height: auto;
    }
    ConfigEditorView TextArea {
        height: 5;
    }
    ConfigEditorView .config-inline-actions {
        height: 3;
        padding-top: 1;
    }
    ConfigEditorView .config-inline-actions Button {
        margin-right: 1;
    }
    ConfigEditorView #config-status {
        padding: 0 1;
    }
    """

    class RevealRequested(Message):
        """Jump to a field through the app's existing experience-level and warning flow."""

        def __init__(self, key: str, level: ExperienceLevel) -> None:
            """Carry a hidden field and the least level that reveals it."""
            super().__init__()
            self.key = key
            self.level = level

    class ApplyRequested(Message):
        """Posted after a successful save when the worker must be restarted to pick up the change.

        A plain Save does not post this: the worker watches bridgeData.yaml's mtime and hot-reloads on
        its own, so the only reason to message the app is a restart-locked field the watch cannot apply.
        """

        def __init__(self, *, restart: bool) -> None:
            """Record that the worker should restart (only restart is routed through this message)."""
            super().__init__()
            self.restart = restart

    class GpuInventoryWanted(Message):
        """Posted when the per-card editor is opened, so the app can enumerate the installed GPUs.

        The enumeration takes a context on every card, so it runs only for an operator who opens the
        per-card editor rather than on every launch. The app decides whether one is already done.
        """

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        *,
        experience_level: ExperienceLevel = ExperienceLevel.SIMPLE,
        display_density: DisplayDensity = DisplayDensity.COMFORTABLE,
        theme_name: str = "horde-dark",
        first_tab: str = "overview",
        browser_dashboard: str | None = None,
        history_allowed: Callable[[], bool] = lambda: False,
        source: Callable[[], EditorSource] | None = None,
        temporary_image_limit: Callable[[], bool] = lambda: False,
        live_settings: Callable[[], dict[str, object]] = dict,
        remote_exposed: bool = False,
    ) -> None:
        """Load the config file so widgets can be pre-filled.

        The dashboard preferences are passed in rather than read from durable state here, so this view
        stays a pure form over what it is given and remains constructible in isolation by tests.
        """
        super().__init__()
        self._resolve_source = source or (lambda: EditorSource(config_path))
        self._source = self._resolve_source()
        self._last_access: EditorSource | None = None
        self._config_path = self._source.path or config_path
        self._data, self._revision = load_revision(self._config_path) if self._source.path else ({}, "")
        self._mode = OverviewViewMode.NORMAL
        self._experience_level = experience_level
        self._display_density = display_density
        self._theme_name = theme_name
        self._first_tab = first_tab
        self._browser_dashboard = browser_dashboard
        self._history_allowed = lambda: history_allowed() and self._can_edit() and not self._source.simulation
        self._live_settings = live_settings
        self._temporary_image_limit = temporary_image_limit
        self._remote_exposed = remote_exposed
        self._prefs = EditorPreferences(self._config_path)
        self._draft_timer: Timer | None = None
        self._was_allowed = False
        self._recovering = False
        self._draft_written = False
        self._clean_state: dict[str, object] | None = None

    def set_experience_level(self, level: ExperienceLevel) -> None:
        """Offer the sub-tabs and fields this level is meant to edit.

        Simple keeps the pages a contributor has reason to change and withholds the tuning pages, whose
        settings are meaningful only alongside the diagnostics that justify changing them. Nothing is
        lost by withholding them: the values stay in the file and are written back untouched on save,
        and the Dashboard page is never withheld, so the way back to a fuller view is always present.
        """
        self._experience_level = level
        with contextlib.suppress(NoMatches):
            self.query_one(DashboardPreferencesView).set_experience_level(level)
        self._apply_subtab_visibility()
        with contextlib.suppress(NoMatches):
            self.query_one("#config-simple-note", Static).display = level is ExperienceLevel.SIMPLE

    def open_subtab(self, subtab_id: str) -> None:
        """Activate a config sub-tab by id, ignoring one the current level does not offer."""
        with contextlib.suppress(NoMatches, ValueError):
            self.query_one("#config-subtabs", TabbedContent).active = subtab_id

    def _visible_subtab_ids(self) -> set[str]:
        """Return the sub-tabs both the density mode and the experience level permit.

        Single arbiter over both inputs. They are independent controls that constrain the same set, so
        deciding visibility in each setter separately would let the later call re-show what the other had
        withheld: pressing F6 in Simple would reveal every tuning page, and choosing a level while thin
        would undo thin.
        """
        every_id = {_subtab_id(label) for label, _sections in CONFIG_SUBTABS} | {_GPU_SUBTAB_ID}
        if self._mode is OverviewViewMode.THIN:
            return {_subtab_id(CONFIG_SUBTABS[0][0])}
        if self._experience_level is ExperienceLevel.SIMPLE:
            return {_subtab_id(label) for label in SIMPLE_SUBTABS} | {DASHBOARD_SUBTAB_ID}
        return every_id | {DASHBOARD_SUBTAB_ID}

    def _apply_subtab_visibility(self) -> None:
        """Show exactly the permitted sub-tabs, redirecting off one that has just been withheld."""
        try:
            subtabs = self.query_one("#config-subtabs", TabbedContent)
        except NoMatches:
            return
        visible = self._visible_subtab_ids()
        for tab_id in [*(_subtab_id(label) for label, _sections in CONFIG_SUBTABS), _GPU_SUBTAB_ID]:
            with contextlib.suppress(ValueError, NoMatches):
                wanted = tab_id in visible
                # Each show/hide restyles the pane beneath it, so only tabs that are actually changing
                # state are touched; this runs on every level and density application.
                if subtabs.get_tab(tab_id).display == wanted:
                    continue
                if wanted:
                    subtabs.show_tab(tab_id)
                else:
                    subtabs.hide_tab(tab_id)
        if subtabs.active not in visible:
            fallback = DASHBOARD_SUBTAB_ID if DASHBOARD_SUBTAB_ID in visible else next(iter(sorted(visible)))
            with contextlib.suppress(ValueError):
                subtabs.active = fallback

    def compose(self) -> ComposeResult:
        """Lay out the pinned action bar and status line, then the grouped fields in sub-tabs."""
        with Horizontal(id="config-actions"):
            yield Button("Find / history", id="config-tools")
            yield Button("Reload", id="config-reload", variant="default", tooltip="Reload from disk")
            yield Button("Save", id="config-save", variant="success")
            yield Button("Save + restart", id="config-restart", variant="default")
            yield Static("", id="config-actions-spacer")
            yield Static("|", id="config-actions-separator")
            yield Button("Apply preset", id="config-preset", variant="default")
        yield Static("", id="config-status")
        yield Static(
            "Showing the settings most contributors need. Switch to the Advanced experience on the "
            "Dashboard page below to see performance tuning, timeouts, and per-GPU settings.",
            id="config-simple-note",
            classes="config-guidance",
        )
        yield Static("", id="config-effective-summary")
        yield Static("", id="config-change-summary")
        yield Static("", id="config-live-warnings")

        with TabbedContent(id="config-subtabs"):
            with (
                TabPane(_DASHBOARD_SUBTAB_LABEL, id=DASHBOARD_SUBTAB_ID),
                VerticalScroll(classes="config-subtab-scroll"),
            ):
                yield DashboardPreferencesView(
                    self._experience_level,
                    self._display_density,
                    self._theme_name,
                    first_tab=self._first_tab,
                    browser_dashboard=self._browser_dashboard,
                )
                # The bind address the browser dashboard uses is a dashboard setting rather than a worker
                # one, so it belongs on this page next to the other appearance/behaviour preferences. It
                # lives in bridgeData.yaml (not the app state) so it is editable and reviewable as text.
                yield from self._compose_section(_DASHBOARD_SECTION)
            for label, sections in CONFIG_SUBTABS:
                with TabPane(label, id=_subtab_id(label)), VerticalScroll(classes="config-subtab-scroll"):
                    for section in sections:
                        yield from self._compose_section(section)
            with TabPane(_GPU_SUBTAB_LABEL, id=_GPU_SUBTAB_ID), VerticalScroll(classes="config-subtab-scroll"):
                yield GpuOverridesEditor(self._data)

    def _compose_section(self, section: str) -> ComposeResult:
        """Yield the heading, guidance, and field widgets for one section (the model panel for Models)."""
        if section == _MODELS_SECTION:
            yield Label(section, classes="config-section")
            yield Rule()
            if section in SECTION_GUIDANCE:
                yield Static(SECTION_GUIDANCE[section], classes="config-guidance")
            yield ModelManagerView(
                [str(item) for item in current_value(_FIELD_BY_KEY[MODELS_TO_LOAD_KEY], self._data)],
                [str(item) for item in current_value(_FIELD_BY_KEY[MODELS_TO_SKIP_KEY], self._data)],
                load_large_models=bool(current_value(_FIELD_BY_KEY["load_large_models"], self._data)),
                only_on_disk=bool(current_value(_FIELD_BY_KEY["only_models_on_disk"], self._data)),
            )
            return

        section_fields = [field for field in CONFIG_FIELDS if field.section == section and not field.hidden]
        if not section_fields:
            return
        # A section whose every field shares one risk tier carries that tier on its heading too. Without
        # it a level that withholds all the fields still renders the title, rule and guidance, leaving a
        # labelled section with nothing under it.
        heading = _section_risk_classes(section_fields)
        yield Label(section, classes=f"config-section{heading}")
        yield Rule(classes=heading.strip() or None)
        if section in SECTION_GUIDANCE:
            yield Static(SECTION_GUIDANCE[section], classes=f"config-guidance{heading}")
        if section in _ADVANCED_SECTIONS:
            yield Static(
                "Advanced: change these only when a log message, benchmark, or support instruction points here.",
                classes=f"config-advanced-banner{heading}",
            )
        for field in section_fields:
            yield self._compose_field(field)
        if section == _THROUGHPUT_SECTION:
            # A live estimate of the resulting process count, which is a non-obvious function of these
            # fields (see describe_process_plan). Filled in on mount and refreshed on every edit.
            yield Static("", id=_PROCESS_PREVIEW_ID, classes="config-process-preview")

    def _label_text(self, field: ConfigField) -> str:
        """A field label annotated with bounds/unit and the restart marker."""
        bounds = ""
        if field.minimum is not None and field.maximum is not None:
            unit = f" {field.unit}" if field.unit else ""
            bounds = f"  ({format_number(field.minimum)}–{format_number(field.maximum)}{unit})"
        elif field.unit:
            bounds = f"  ({field.unit})"
        marker = "  ⟳" if field.requires_restart else ""
        return f"{field.label}{bounds}{marker}"

    def _compose_field(self, field: ConfigField) -> Vertical:
        """Build the widget group for one field, pre-filled from the loaded config."""
        value = current_value(field, self._data)
        label_text = self._label_text(field)
        widget_id = f"cfg-{field.key}"

        if field.kind is FieldKind.BOOL:
            control: Vertical = Vertical(
                Horizontal(Label(label_text), Switch(value=bool(value), id=widget_id), classes="config-row"),
                Static(field.help, classes="config-help"),
                classes="config-field",
            )
        elif field.kind is FieldKind.MODEL_LIST:
            entries = [str(item) for item in value]
            control = Vertical(
                Label(label_text),
                Static(field.help, classes="config-help"),
                ModelListEditor(field.key, entries, show_disk_total=field.key == MODELS_TO_LOAD_KEY),
                classes="config-field",
            )
        elif field.kind is FieldKind.SELECT_MULTI:
            chosen = {_normalise_form(str(item)) for item in value}
            checkboxes = [
                Checkbox(choice, value=_normalise_form(choice) in chosen, id=f"cfg-{field.key}-{choice}")
                for choice in field.choices
            ]
            control = Vertical(
                Label(label_text),
                Static(field.help, classes="config-help"),
                Horizontal(*checkboxes, classes="config-row"),
                classes="config-field",
            )
        elif field.kind is FieldKind.SELECT:
            selected = str(value)
            if selected not in field.choices and field.choices:
                selected = field.choices[0]
            control = Vertical(
                Horizontal(
                    Label(label_text),
                    Select(
                        list(zip(field.choice_labels or field.choices, field.choices, strict=True)),
                        value=selected,
                        id=widget_id,
                    ),
                    classes="config-row",
                ),
                Static(field.help, classes="config-help"),
                classes="config-field",
            )
        elif field.kind in (FieldKind.STR_LIST, FieldKind.YAML):
            text = format_yaml_value(value) if field.kind is FieldKind.YAML else "\n".join(str(item) for item in value)
            children: list[Widget] = [
                Label(label_text),
                Static(field.help, classes="config-help"),
                TextArea(text=text, id=widget_id),
            ]
            if field.key == "custom_models":
                children.append(
                    Horizontal(
                        Button("Add custom model...", id="cfg-custom_models-add", variant="default"),
                        classes="config-inline-actions",
                    )
                )
            control = Vertical(
                *children,
                classes="config-field",
            )
        else:
            input_type = (
                "text"
                if field.optional
                else {FieldKind.INT: "integer", FieldKind.FLOAT: "number"}.get(
                    field.kind,
                    "text",
                )
            )
            field_input = Input(
                value="" if value is None else str(value),
                id=widget_id,
                type=input_type,  # type: ignore[arg-type]
                password=field.secret,
            )
            row: list[Widget] = [Label(label_text), field_input]
            if field.picker is not None:
                # The button only fills the input, so the field stays typeable: a path of the operator's
                # own is answered in the same control the picker writes into.
                row.append(Button("Choose...", id=f"cfg-{field.key}-picker", variant="default"))
            control = Vertical(
                Horizontal(*row, classes="config-row"),
                Static(field.help, classes="config-help"),
                classes="config-field",
            )
        # Tag the group with its risk tier so the level stylesheet can withhold it. Gating in CSS keeps
        # the widget mounted and its value intact, so a field hidden at one level is still saved from the
        # form rather than being dropped from the config on the next write.
        if field.risk_level and field.risk_level != _NORMAL_RISK_LEVEL:
            control.add_class(f"field-{field.risk_level}")
        # Credentials are tagged so the stylesheet can withhold them from a dashboard served off
        # loopback, where anyone who can reach the port could otherwise replace the worker's API key.
        if field.secret:
            control.add_class("field-secret")
        return control

    def on_mount(self) -> None:
        """Capture the loaded values as the clean baseline for unsaved-change detection."""
        with contextlib.suppress(Exception):
            self._clean_state = self._widget_state()
        self._update_process_preview()
        self._refresh_action_variants()
        self.update_history_access()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Refresh the process-count preview when any numeric/text field changes."""
        self._update_process_preview()
        self._refresh_action_variants()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        """Refresh the process-count preview when any toggle changes."""
        if event.switch.id == "cfg-max_throughput_mode":
            self._apply_max_throughput_inherited_values(event.value)
        self._update_process_preview()
        self._refresh_action_variants()

    def _apply_max_throughput_inherited_values(self, enabled: bool) -> None:
        """Refresh absent pool fields to show the preset values that the worker will inherit.

        An explicitly present nested key is an operator override and is never changed. The refreshed absent
        controls remain ordinary editable controls: entering a value different from the inherited one writes an
        explicit override on save.
        """
        for key, inherited_value in MAX_THROUGHPUT_MODE_EFFECTIVE_VALUES.items():
            field = _FIELD_BY_KEY[key]
            if field_key_present(field, self._data):
                continue
            self._set_widget_value(key, inherited_value if enabled else field.default())

    def on_select_changed(self, event: Select.Changed) -> None:
        """Refresh restart-action emphasis when a select value changes."""
        self._refresh_action_variants()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Refresh restart-action emphasis when a checkbox changes."""
        self._refresh_action_variants()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Refresh restart-action emphasis when a text area changes."""
        self._refresh_action_variants()

    def on_model_list_editor_changed(self, message: ModelListEditor.Changed) -> None:
        """Refresh restart-action emphasis when a model rule list changes."""
        self._refresh_action_variants()

    def _update_process_preview(self) -> None:
        """Recompute and display the live inference/safety process-count estimate (best-effort).

        Reads the concurrency fields straight from their widgets so an unsaved edit is reflected, and
        pins card count / model list from the loaded config (the multi-GPU block is restart-locked, so
        its on-disk value is authoritative for a preview). Never raises: the preview is advisory.
        """
        try:
            preview = self.query_one(f"#{_PROCESS_PREVIEW_ID}", Static)
        except Exception:  # noqa: BLE001 - queried before mount / on tabs without the field
            return
        max_threads = self._int_widget_value("max_threads")
        queue_size = self._int_widget_value("queue_size")
        extra_slow = self._bool_widget_value("extra_slow_worker")
        dreamer = self._bool_widget_value("dreamer")
        load_entries = self._model_load_entries()
        device_indices = read_gpu_device_indices(self._data)
        with contextlib.suppress(Exception):
            preview.update(
                describe_process_plan(
                    standby_job_when_busy=self._bool_widget_value("standby_job_when_busy"),
                    max_threads=max_threads,
                    queue_size=queue_size,
                    load_entries=load_entries,
                    serves_image_generation=dreamer,
                    extra_slow_worker=extra_slow,
                    device_indices=device_indices,
                ),
            )

    def _int_widget_value(self, key: str) -> int:
        """The current integer value of a field's input, falling back to its configured default."""
        default = int(current_value(_FIELD_BY_KEY[key], self._data))
        try:
            return int(str(self.query_one(f"#cfg-{key}", Input).value).strip())
        except Exception:  # noqa: BLE001 - a blank/in-progress entry falls back to the last good value
            return default

    def _model_load_entries(self) -> list[str]:
        """The current models-to-load entries from the live editor, falling back to the loaded config."""
        try:
            return [str(item) for item in self.query_one(f"#mle-root-{MODELS_TO_LOAD_KEY}", ModelListEditor).values()]
        except Exception:  # noqa: BLE001 - the model panel may not be mounted yet
            return [str(item) for item in current_value(_FIELD_BY_KEY[MODELS_TO_LOAD_KEY], self._data)]

    def is_dirty(self) -> bool:
        """Whether any field differs from the last loaded/saved state (best-effort; never raises).

        Compares raw widget values against the baseline captured on mount, save, or reload, so it does
        not run validation and a malformed in-progress entry cannot make this throw. A failure to read
        the widgets is reported as clean, so a glitch here can never trap the user on the Config tab.
        """
        gpu_editor = self._gpu_editor()
        gpu_dirty = gpu_editor.is_dirty() if gpu_editor is not None else False
        try:
            current = self._widget_state()
        except Exception:  # noqa: BLE001 - dirty detection must never block navigation
            return gpu_dirty
        if self._clean_state is None:
            self._clean_state = current
            return gpu_dirty
        return gpu_dirty or current != self._clean_state

    def _gpu_editor(self) -> GpuOverridesEditor | None:
        """The per-card override editor, or None if it has not mounted yet."""
        try:
            return self.query_one(GpuOverridesEditor)
        except Exception:  # noqa: BLE001 - queried before mount during early dirty checks
            return None

    def _widget_state(self) -> dict[str, object]:
        """A raw, uncoerced snapshot of every editable widget keyed by field, for change detection."""
        state: dict[str, object] = {}
        for field in _RENDERED_FIELDS:
            if field.kind is FieldKind.MODEL_LIST:
                state[field.key] = tuple(self.query_one(f"#mle-root-{field.key}", ModelListEditor).values())
            elif field.kind is FieldKind.SELECT_MULTI:
                state[field.key] = tuple(
                    self.query_one(f"#cfg-{field.key}-{choice}", Checkbox).value for choice in field.choices
                )
            else:
                widget = self.query_one(f"#cfg-{field.key}")
                if isinstance(widget, Switch | Select):
                    state[field.key] = widget.value
                elif isinstance(widget, TextArea):
                    state[field.key] = widget.text
                elif isinstance(widget, Input):
                    state[field.key] = widget.value
        return state

    def _can_edit(self) -> bool:
        return self._source.path is not None and self._resolve_source() == self._source

    def can_apply_saved_settings(self) -> bool:
        """Revalidate the file binding before any out-of-form write or restart."""
        return self._can_edit()

    def has_pending_changes(self) -> bool:
        """Protect live edits and an earlier recovery draft from another settings writer."""
        return self.is_dirty() or (self._history_allowed() and self._prefs.draft.is_file())

    @property
    def saved_revision(self) -> str:
        """Return the revision that the operator last saw in the editor."""
        return self._revision

    def update_history_access(self) -> None:
        """Wait for the host to confirm its file and preserve unsaved edits over disconnects."""
        access = self._resolve_source()
        if access != self._last_access:
            self._last_access = access
            if access.path and access != self._source and not self.is_dirty() and self._reload_from_disk():
                # The reload refreshed access and may already have shown a recovery prompt.
                return
            editable = self._can_edit()
            for group in self.query(".config-field, GpuOverridesEditor, ModelManagerView"):
                group.disabled = not editable
            for name in ("save", "restart", "preset", "tools"):
                self.query_one(f"#config-{name}", Button).disabled = not editable
            self.query_one("#config-reload", Button).disabled = access.path is None
            for field in _RENDERED_FIELDS:
                if field.secret:
                    self.query_one(f"#cfg-{field.key}", Input).disabled = (
                        not editable or access.simulation or self._remote_exposed
                    )
            if not editable:
                self._set_status(
                    access.reason or "Worker changed. Reload to discard edits and open its settings.",
                    "yellow",
                )
            elif access.simulation:
                self._set_status(
                    "Simulation. Setup and Config share temporary settings until this dashboard closes.", "cyan"
                )
            else:
                self.query_one("#config-status", Static).update(
                    Text(f"Editing {access.path}. Only marked changes need a restart.")
                )
        allowed = self._history_allowed()
        if allowed and not self._was_allowed:
            self._check_recovery()
        self._was_allowed = allowed

    def _check_recovery(self) -> None:
        if self._history_allowed() and not self._draft_written:
            self._recovering = self._prefs.draft.is_file()
        if self._recovering:
            self._set_status("An earlier draft is available under Find / history. Compare before restoring.", "yellow")

    def _remember_draft(self) -> None:
        self._draft_timer = None
        if self._recovering or not self._history_allowed() or not self._clean_state:
            return
        if not self._draft_written and self._prefs.draft.is_file():
            self._check_recovery()
            return
        raw = self._widget_state()
        edits = {}
        changed = {key for key in raw if raw[key] != self._clean_state.get(key)}
        for field in _RENDERED_FIELDS:
            if field.secret or raw.get(field.key) == self._clean_state.get(field.key):
                continue
            with contextlib.suppress(ValueError):
                edits[field.key] = self._coerce_field(field)
        omitted = len(changed - edits.keys()) + int(bool((gpu := self._gpu_editor()) and gpu.is_dirty()))
        if not edits and not omitted and not self._draft_written:
            return
        try:
            base = {key: current_value(_FIELD_BY_KEY[key], self._data) for key in edits}
            omitted = self._prefs.save_draft(edits, base, omitted=omitted)
            if omitted:
                self._set_status(
                    f"Recovery excludes {omitted} edits. Re-enter credentials, paths and models.", "yellow"
                )
            self._draft_written = self._prefs.draft.is_file()
        except (OSError, ValueError):
            self._set_status("Could not save a recovery draft. Save your edits before closing.", "yellow")

    def _clear_draft(self) -> None:
        if self._draft_timer:
            self._draft_timer.stop()
            self._draft_timer = None
        if self._draft_written and self._history_allowed():
            try:
                self._prefs.draft.unlink(missing_ok=True)
            except OSError:
                self.notify("Could not remove the recovery draft.", severity="warning")
            self._draft_written = False

    def _open_tools(self) -> None:
        self._check_recovery()
        visible = self._visible_subtab_ids()
        fields = []
        hidden = {}
        values = {}
        saved = {}
        raw = self._widget_state()
        edited = {key for key, value in raw.items() if (self._clean_state or {}).get(key) != value}
        gpu = self._gpu_editor()
        gpu_dirty = bool(gpu and gpu.is_dirty())
        if gpu_dirty:
            edited.add("gpu_overrides")
        for field in configuration.editable_fields().values():
            if self._remote_exposed and field.secret:
                continue
            fields.append(field)
            per_card = field.section == "Multi-GPU"
            tab = _GPU_SUBTAB_ID if per_card else _subtab_id(_SECTION_TO_SUBTAB[field.section])
            if field.risk_level == "dangerous" and self._experience_level is not ExperienceLevel.DEVELOPER:
                hidden[field.key] = ExperienceLevel.DEVELOPER
            elif tab not in visible or (
                field.risk_level == "advanced" and self._experience_level is ExperienceLevel.SIMPLE
            ):
                hidden[field.key] = ExperienceLevel.ADVANCED
            if not field.secret and not per_card:
                saved[field.key] = current_value(field, self._data)
                try:
                    values[field.key] = self._coerce_field(field)
                except ValueError:
                    values[field.key] = "Invalid value"
        self.app.push_screen(
            ConfigTools(
                self._config_path,
                fields,
                values,
                saved,
                lambda: (self._live_settings(), self._temporary_image_limit()),
                edited,
                self._revision,
                self._history_allowed,
                dirty=self.is_dirty(),
                recovering=self._recovering,
                gpu_dirty=gpu_dirty,
                hidden=hidden,
            ),
            self._tool_result,
        )

    def _tool_result(self, result: tuple[str, str] | MergeEdits | RecoveredEdits | None) -> None:
        if isinstance(result, RecoveredEdits):
            if not self._history_allowed() or result.revision != self._revision:
                self.notify("Reconnect and review the draft again.", severity="warning")
                return
            for key, value in result.values.items():
                self._set_widget_value(key, value)
            self._recovering = False
            self._draft_written = True
            self._remember_draft()
            self._set_status("Draft edits recovered into the form. Review before saving.", "yellow")
            return
        if isinstance(result, MergeEdits):
            try:
                edits = {key: self._coerce_field(_FIELD_BY_KEY[key]) for key in result.keys}
                if self._history_allowed() and self._reload_from_disk(expected_revision=result.revision):
                    for key, value in edits.items():
                        self._set_widget_value(key, value)
                    self._set_status("Selected edits are in the form. Review and save when ready.", "yellow")
            except (ValueError, OSError):
                self._set_status("Could not merge edits. Check the values and file access.", "red")
            return
        if not result:
            return
        action, key = result
        if action == "discard":
            self._recovering = False
            self._set_status("Draft discarded.", "green")
            return
        if action == "restore":
            self._recovering = self._prefs.draft.is_file()
            self._reload_from_disk()
            self.query_one("#config-status", Static).update(Text(key))
            return
        if action == "reveal":
            field = configuration.editable_fields()[key]
            level = ExperienceLevel.DEVELOPER if field.risk_level == "dangerous" else ExperienceLevel.ADVANCED
            self.post_message(self.RevealRequested(key, level))
            return
        self.reveal_setting(key, action)

    def reveal_setting(self, key: str, action: str = "open") -> None:
        """Open a settings page once its experience level has been approved."""
        if configuration.editable_fields()[key].section == "Multi-GPU":
            self.open_subtab(_GPU_SUBTAB_ID)
            if key == "gpu_pop_balance_threshold":
                self.query_one(f"#gpucfg-{key}").focus()
            return
        field = _FIELD_BY_KEY[key]
        if action in ("default", "undo") and not field.secret and self._can_edit():
            self._set_widget_value(key, field.default() if action == "default" else current_value(field, self._data))
        self.open_subtab(_subtab_id(_SECTION_TO_SUBTAB[field.section]))
        selector = f"#cfg-{key}"
        if field.kind is FieldKind.MODEL_LIST:
            selector = f"#mle-root-{key}"
        elif field.kind is FieldKind.SELECT_MULTI:
            selector = f"#cfg-{key}-{field.choices[0]}"
        target = self.query_one(selector)
        target.focus()
        self.call_after_refresh(target.scroll_visible)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dispatch the action-bar buttons and refresh the status line after a GPU chip press."""
        if event.button.id == "config-tools":
            self._open_tools()
        elif event.button.id == "config-reload":
            self._reload_from_disk()
        elif event.button.id == "config-preset":
            self._open_preset_modal()
        elif event.button.id == "cfg-custom_models-add":
            self._open_custom_model_builder()
        elif event.button.id == f"cfg-{_TEXT_MODEL_KEY}-picker":
            self._open_text_model_picker()
        elif event.button.id == "config-save":
            self._save()
        elif event.button.id == "config-restart" and self._save():
            self.post_message(self.ApplyRequested(restart=True))
        elif (event.button.id or "").startswith("gpu-chip-"):
            # A chip press bubbles here after GpuOverridesEditor has changed the drive set, so the status line
            # picks up that unsaved change the same way a Switch or Input change does.
            self._refresh_action_variants()

    def set_view_mode(self, mode: OverviewViewMode) -> None:
        """Apply the shared F6 density contract to the config sub-tabs.

        Thin narrows the editor to Essentials (the four fields a worker needs to register), so a quick
        glance is not buried under every advanced sub-tab. Normal and detailed expose the sub-tabs the
        experience level offers (detailed never hides anything normal shows); the action bar and restart
        markers stay pinned.
        """
        if mode is self._mode:
            return
        self._mode = mode
        self._apply_subtab_visibility()

    def update_worker_models(self, active_models: list[str]) -> None:
        """Forward the running worker's currently-loaded model list to the model panel (best-effort)."""
        with contextlib.suppress(Exception):
            self.query_one(ModelManagerView).update_worker_models(active_models)

    def update_cards(self, per_card: list[CardSnapshot]) -> None:
        """Forward the live per-card snapshot to the multi-GPU editor (best-effort)."""
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None:
            with contextlib.suppress(Exception):
                gpu_editor.update_cards(per_card)

    def set_remembered_cards(self, inventory: KnownGpuInventory | None) -> None:
        """Forward a previous session's saved card list to the multi-GPU editor."""
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None:
            gpu_editor.set_remembered_cards(inventory)

    def set_installed_cards(self, gpus: Sequence[KnownGpu]) -> None:
        """Forward this session's accelerator probe result to the multi-GPU editor."""
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None:
            gpu_editor.set_installed_cards(gpus)

    def set_gpu_probing(self, probing: bool) -> None:
        """Tell the multi-GPU editor whether the accelerator probe is running."""
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None:
            gpu_editor.set_probing(probing)

    def on_tabbed_content_tab_activated(self, message: TabbedContent.TabActivated) -> None:
        """Ask the app for the installed-GPU list whenever the per-card sub-tab is opened."""
        if message.tabbed_content.id != "config-subtabs" or message.pane is None:
            return
        if message.pane.id == _GPU_SUBTAB_ID:
            self.post_message(self.GpuInventoryWanted())

    def reload_from_disk(self) -> None:
        """Re-read the config file and refresh every widget (e.g. after the setup wizard writes it)."""
        self._reload_from_disk()

    def _reload_from_disk(self, *, expected_revision: str | None = None) -> bool:
        """Re-read the file and push values back into the widgets only for the reviewed revision."""
        source = self._resolve_source()
        if source.path is None or (expected_revision is not None and source != self._source):
            self._set_status(source.reason or "Reconnect and review the worker settings.", "yellow")
            return False
        data, revision = load_revision(source.path)
        if expected_revision is not None and revision != expected_revision:
            self._set_status("Settings changed again. Review edits before reloading.", "yellow")
            return False
        self._clear_draft()
        if source != self._source:
            self._source = source
            self._config_path = source.path
            self._prefs = EditorPreferences(source.path)
            self._draft_written = self._recovering = False
            self._last_access = None
        self._data, self._revision = data, revision
        for field in _RENDERED_FIELDS:
            value = current_value(field, self._data)
            if field.kind is FieldKind.MODEL_LIST:
                self.query_one(f"#mle-root-{field.key}", ModelListEditor).set_values([str(item) for item in value])
            elif field.kind is FieldKind.SELECT_MULTI:
                chosen = {_normalise_form(str(item)) for item in value}
                for choice in field.choices:
                    self.query_one(f"#cfg-{field.key}-{choice}", Checkbox).value = _normalise_form(choice) in chosen
            else:
                widget = self.query_one(f"#cfg-{field.key}")
                if isinstance(widget, Switch):
                    widget.value = bool(value)
                elif isinstance(widget, Select):
                    selected = str(value)
                    widget.value = selected if selected in field.choices else field.choices[0]
                elif isinstance(widget, TextArea):
                    widget.text = (
                        format_yaml_value(value)
                        if field.kind is FieldKind.YAML
                        else "\n".join(str(item) for item in value)
                    )
                elif isinstance(widget, Input):
                    widget.value = "" if value is None else str(value)
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None:
            gpu_editor.reload(self._data)
        with contextlib.suppress(Exception):
            self._clean_state = self._widget_state()
        self._update_process_preview()
        self._refresh_action_variants()
        self._set_status(
            "Reloaded temporary simulation settings." if source.simulation else "Reloaded from disk.", "green"
        )
        self.update_history_access()
        return True

    def _save(self) -> bool:
        """Validate and write only the fields the operator changed. Returns False on a validation error.

        Saving only changed fields is a deliberate anti-frustration choice: a value that is already
        out of bounds on disk (or that an older config simply omits) cannot block an unrelated edit,
        a no-op Save leaves the file and its mtime untouched so the running worker is not needlessly
        hot-reloaded, and any validation error can only ever concern a field the operator just touched.
        All errors are surfaced together and the editor jumps to the first one, so nothing is hidden on
        another sub-tab.
        """
        if not self._can_edit():
            self._set_status(self._resolve_source().reason or "Worker changed. Reload before saving.", "yellow")
            return False
        try:
            current = self._widget_state()
        except Exception:  # noqa: BLE001 - a DOM read glitch must not strand the operator on an unsaveable form
            current = None
        baseline = self._clean_state
        if current is None or baseline is None:
            # No reliable baseline to diff against: coerce every field rather than risk dropping edits.
            changed_keys = {field.key for field in _RENDERED_FIELDS}
        else:
            changed_keys = {key for key, value in current.items() if baseline.get(key) != value}

        # Toggling the demand-following preset refreshes its three absent pool controls to their effective values.
        # display-only changes must not be persisted as explicit overrides: doing so would freeze the preset's
        # current bundle into YAML and defeat its "operator values win, absent values inherit" contract. A value
        # that differs from the new inherited value is a real operator edit and remains in changed_keys.
        if "max_throughput_mode" in changed_keys:
            mode_enabled = bool(current.get("max_throughput_mode")) if current is not None else False
            for key, bundle_value in MAX_THROUGHPUT_MODE_EFFECTIVE_VALUES.items():
                field = _FIELD_BY_KEY[key]
                if field_key_present(field, self._data) or key not in changed_keys:
                    continue
                inherited_value = bundle_value if mode_enabled else field.default()
                with contextlib.suppress(ValueError):
                    if self._coerce_field(field) == inherited_value:
                        changed_keys.discard(key)

        errors: list[tuple[ConfigField, str]] = []
        coerced: list[tuple[ConfigField, object]] = []
        for field in _RENDERED_FIELDS:
            if field.key not in changed_keys:
                continue
            if field.secret and (self._source.simulation or self._remote_exposed):
                self._set_status("Credential changes are unavailable in this dashboard.", "yellow")
                return False
            try:
                coerced.append((field, self._coerce_field(field)))
            except ValueError as error:
                errors.append((field, str(error)))

        # The worker identity names are validated unconditionally (not only when edited): a blank,
        # still-default, or colliding name is exactly the config that aborts the worker at startup, so
        # the save is blocked until it is fixed even if the operator was editing something else.
        identity_errors = self._identity_name_errors()

        gpu_editor = self._gpu_editor()
        gpu_dirty = gpu_editor.is_dirty() if gpu_editor is not None else False
        # The per-card editor validates and writes its own nested block; an error here aborts the save
        # alongside any flat-field error so the operator sees both at once.
        original = deepcopy(self._data)
        saved_issues = frozenset(validate_config_interlocks(self._merged_config_state([])))
        gpu_errors = gpu_editor.apply_to(self._data) if gpu_editor is not None else []
        validation_issues = validate_config_interlocks(self._merged_config_state(coerced))
        interlock_errors = [
            (_FIELD_BY_KEY.get(issue.field_key, _FIELD_BY_KEY["dreamer"]), issue.message)
            for issue in validation_issues
            if blocks_save(issue, saved_issues)
        ]
        validation_warnings = [
            _advisory_text(issue) for issue in validation_issues if not blocks_save(issue, saved_issues)
        ]

        if errors or identity_errors or gpu_errors or interlock_errors:
            self._data = original
            self._report_save_errors(
                errors + identity_errors + gpu_errors + interlock_errors,
                gpu_error_field_ids={id(field) for field, _message in gpu_errors},
            )
            return False
        if not coerced and not gpu_dirty:
            if validation_warnings:
                warnings_text = " ".join(_sentence(warning) for warning in validation_warnings)
                self._set_status(f"No changes to save. Warnings: {warnings_text}", "yellow")
            else:
                self._set_status("No changes to save.", "green")
            return True

        for field, value in coerced:
            if field_key_present(field, self._data) or value != field.default():
                set_field_value(field, self._data, value)

        if not self._can_edit():
            self._data = original
            self._set_status("Worker changed. Reconnect before saving.", "yellow")
            return False
        try:
            self._revision = save_config(self._data, self._config_path, expected_revision=self._revision)
        except OSError as error:
            self._data = original
            if isinstance(error, FileExistsError) and self._history_allowed():
                self._set_status("Settings changed elsewhere. Use Find / history then Review to keep edits.", "yellow")
            else:
                self._set_status(f"Failed to write {self._config_path}: {error}", "red")
            return False
        with contextlib.suppress(Exception):
            self._clean_state = self._widget_state()
        self._clear_draft()
        if self._recovering:
            validation_warnings.append("An earlier draft still awaits review under Find / history.")
        if self._history_allowed():
            before = history.record(self._config_path, data=original)
            if not history.record(self._config_path, data=self._data) or not before:
                validation_warnings.append("Settings history could not be updated.")
        if gpu_editor is not None:
            gpu_editor.mark_saved()
        self._refresh_action_variants()
        if self._source.simulation:
            saved = "Saved to this simulation only. Temporary settings disappear when the dashboard closes."
        elif gpu_dirty or any(field.requires_restart for field, _ in coerced):
            saved = "Saved. Restart the worker to apply all changes."
        else:
            saved = "Saved. A running worker reloads these changes automatically."
        if validation_warnings:
            warnings_text = " ".join(_sentence(warning) for warning in validation_warnings)
            self._set_status(f"{saved} Warnings: {warnings_text}", "yellow")
        else:
            self._set_status(saved, "green")
        return True

    def _coerce_field(self, field: ConfigField) -> object:
        """Read one field's widget value and coerce it to its typed YAML value (raises ValueError)."""
        if field.kind is FieldKind.MODEL_LIST:
            return coerce_value(field, self.query_one(f"#mle-root-{field.key}", ModelListEditor).values())
        if field.kind is FieldKind.SELECT_MULTI:
            chosen = [
                choice for choice in field.choices if self.query_one(f"#cfg-{field.key}-{choice}", Checkbox).value
            ]
            return coerce_value(field, chosen)

        widget = self.query_one(f"#cfg-{field.key}")
        if isinstance(widget, Switch):
            raw: object = widget.value
        elif isinstance(widget, Select):
            raw = widget.value
        elif isinstance(widget, TextArea):
            raw = widget.text
        elif isinstance(widget, Input):
            raw = widget.value
        else:
            raw = ""
        return coerce_value(field, raw)

    def _merged_config_state(self, coerced_changes: list[tuple[ConfigField, object]]) -> dict[str, object]:
        """Return current config state plus the already-coerced pending flat-field changes."""
        state: dict[str, object] = {}
        for field in _RENDERED_FIELDS:
            try:
                state[field.key] = current_value(field, self._data)
            except Exception:  # noqa: BLE001 - validation should be best-effort for untouched values
                state[field.key] = field.default()
        for field, value in coerced_changes:
            state[field.key] = value
        return state

    def _current_config_state_for_preset(self) -> dict[str, object]:
        """Best-effort live config state for preset previews."""
        state = self._merged_config_state([])
        for field in _RENDERED_FIELDS:
            with contextlib.suppress(Exception):
                state[field.key] = self._coerce_field(field)
        return state

    def _open_preset_modal(self) -> None:
        """Open the built-in preset preview and apply selected changes to live widgets."""
        self.app.push_screen(ConfigPresetModal(self._current_config_state_for_preset()), self._apply_preset_changes)

    def _open_custom_model_builder(self) -> None:
        """Open the custom-model builder and append its result to the YAML field."""
        self.app.push_screen(CustomModelBuilderModal(), self._apply_custom_model_builder_result)

    def _open_text_model_picker(self) -> None:
        """Open the text model catalogue over the folder the form currently names."""
        self.app.push_screen(
            TextModelPickerModal(self._string_widget_value(_TEXT_MODELS_DIR_KEY)),
            self._apply_text_model_choice,
        )

    def _apply_text_model_choice(self, chosen: str | None) -> None:
        """Write the chosen model name into the field's input, leaving the save to the operator."""
        if chosen is None:
            return
        self.query_one(f"#cfg-{_TEXT_MODEL_KEY}", Input).value = chosen
        self._refresh_action_variants()
        self._set_status(f"Set the scribe's model to {chosen!r} in the form. Save to write it.", "yellow")

    def _apply_custom_model_builder_result(self, result: CustomModelBuilderResult | None) -> None:
        """Append a custom model record and optionally add it to the offer list."""
        if result is None:
            return
        editor = self.query_one("#cfg-custom_models", TextArea)
        try:
            editor.text = custom_model_draft(editor.text, result.record)
        except ValueError as error:
            self._set_status(f"Could not add custom model: {error}", "red")
            return
        if result.add_to_models_to_load:
            with contextlib.suppress(Exception):
                self.query_one(f"#mle-root-{MODELS_TO_LOAD_KEY}", ModelListEditor).add_entry(result.record["name"])
        self._refresh_action_variants()
        self._set_status(
            f"Added custom model {result.record['name']!r} to the form. Save and restart to use it.",
            "yellow",
        )

    def _apply_preset_changes(self, changes: dict[str, object] | None) -> None:
        """Apply selected preset values to widgets without saving to disk."""
        if not changes:
            return
        for key, value in changes.items():
            self._set_widget_value(key, value)
        self._update_process_preview()
        self._refresh_action_variants()
        self._set_status(f"Applied {len(changes)} preset setting(s) to the form. Save to write them.", "yellow")

    def _set_widget_value(self, key: str, value: object) -> None:
        """Set one config widget from a preset value."""
        field = _FIELD_BY_KEY.get(key)
        if field is None:
            return
        if field.kind is FieldKind.MODEL_LIST:
            items = value if isinstance(value, list) else []
            with contextlib.suppress(Exception):
                self.query_one(f"#mle-root-{key}", ModelListEditor).set_values([str(item) for item in items])
            return
        if field.kind is FieldKind.SELECT_MULTI:
            selected = {str(item) for item in value} if isinstance(value, list) else {str(value)}
            for choice in field.choices:
                with contextlib.suppress(Exception):
                    self.query_one(f"#cfg-{field.key}-{choice}", Checkbox).value = choice in selected
            return
        widget = self.query_one(f"#cfg-{key}")
        if isinstance(widget, Switch):
            widget.value = bool(value)
        elif isinstance(widget, Select):
            widget.value = str(value)
        elif isinstance(widget, TextArea):
            if field.kind is FieldKind.YAML:
                widget.text = format_yaml_value(value)
            else:
                items = value if isinstance(value, list) else []
                widget.text = "\n".join(str(item) for item in items)
        elif isinstance(widget, Input):
            widget.value = "" if value is None else str(value)

    def _identity_name_errors(self) -> list[tuple[ConfigField, str]]:
        """Validate the worker identity names from the live widgets, mapped onto their ConfigFields.

        Reads each role's toggle and name straight from their widgets so an unsaved edit is judged,
        falling back to the on-disk value if a widget cannot be read. Delegates the actual rules to
        ``validate_identity_names`` and keys each error to its ConfigField so ``_report_save_errors``
        can jump to the right sub-tab.
        """
        dreamer = self._string_widget_value("dreamer_name")
        alchemist_enabled = self._bool_widget_value("alchemist")
        alchemist = self._string_widget_value("alchemist_name")
        scribe_enabled = self._bool_widget_value("scribe")
        scribe = self._string_widget_value("scribe_name")
        return [
            (_FIELD_BY_KEY[key], message)
            for key, message in validate_identity_names(
                dreamer,
                dreamer_enabled=self._bool_widget_value("dreamer"),
                alchemist_enabled=alchemist_enabled,
                alchemist_name=alchemist,
                scribe_enabled=scribe_enabled,
                scribe_name=scribe,
            )
        ]

    def _string_widget_value(self, key: str) -> str:
        """The current text of a string field's input, falling back to the loaded config on a read error."""
        try:
            widget = self.query_one(f"#cfg-{key}", Input)
            return widget.value
        except Exception:  # noqa: BLE001 - a DOM read glitch must fall back, not crash the save
            return str(current_value(_FIELD_BY_KEY[key], self._data))

    def _bool_widget_value(self, key: str) -> bool:
        """The current state of a boolean field's switch, falling back to the loaded config on a read error."""
        try:
            widget = self.query_one(f"#cfg-{key}", Switch)
            return widget.value
        except Exception:  # noqa: BLE001 - a DOM read glitch must fall back, not crash the save
            return bool(current_value(_FIELD_BY_KEY[key], self._data))

    def _report_save_errors(
        self,
        errors: list[tuple[ConfigField, str]],
        *,
        gpu_error_field_ids: set[int] | None = None,
    ) -> None:
        """Surface every validation error at once and jump to the first offending field.

        The operator may have edited fields across several sub-tabs, so a terse message that silently
        referred to a field on a hidden page is exactly the trap this avoids: switch to the first
        offending field's sub-tab, focus it, and list every problem (each message already names its
        field).
        """
        first_field = errors[0][0]
        if gpu_error_field_ids is not None and id(first_field) in gpu_error_field_ids:
            tab_label: str | None = _GPU_SUBTAB_LABEL
            with contextlib.suppress(Exception):
                self.query_one("#config-subtabs", TabbedContent).active = _GPU_SUBTAB_ID
        else:
            tab_label = _SECTION_TO_SUBTAB.get(first_field.section)
            with contextlib.suppress(Exception):
                if tab_label is not None:
                    self.query_one("#config-subtabs", TabbedContent).active = _subtab_id(tab_label)
                self.query_one(f"#cfg-{first_field.key}").focus()
        details = " ".join(_sentence(message) for _field, message in errors)
        location = f" See the {tab_label} tab." if tab_label else ""
        self._set_status(f"Couldn't save. {details}{location}", "red")

    def _set_status(self, message: str, colour: str) -> None:
        """Update the status line with a coloured message."""
        self.query_one("#config-status", Static).update(f"[{colour}]{message}[/]")

    def _restart_locked_dirty(self) -> bool:
        """Whether unsaved edits include a restart-only field or per-GPU structure."""
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None and gpu_editor.is_dirty():
            return True
        try:
            current = self._widget_state()
        except Exception:  # noqa: BLE001 - button colouring is advisory only
            return False
        baseline = self._clean_state
        if baseline is None:
            return False
        restart_keys = {field.key for field in _RENDERED_FIELDS if field.requires_restart}
        return any(key in restart_keys and baseline.get(key) != value for key, value in current.items())

    def _refresh_action_variants(self) -> None:
        """Keep save/restart button emphasis aligned with the current unsaved edit set."""
        with contextlib.suppress(Exception):
            self.query_one("#config-restart", Button).variant = (
                "warning" if self._restart_locked_dirty() else "default"
            )
        self._refresh_config_summaries()
        if self._clean_state and self._history_allowed() and not self._recovering:
            if self._draft_timer:
                self._draft_timer.stop()
            self._draft_timer = self.set_timer(0.7, self._remember_draft)

    def _refresh_config_summaries(self) -> None:
        """Refresh persistent operator guidance above the config tabs."""
        with contextlib.suppress(Exception):
            state = self._current_config_state_for_preset()
            self.query_one("#config-effective-summary", Static).update(self._effective_summary(state))
            self.query_one("#config-change-summary", Static).update(self._change_summary())
            self._refresh_live_warnings(state)

    def _effective_summary(self, state: dict[str, object]) -> Text:
        """A compact, plain-language summary of what this config currently serves."""
        served = [
            label
            for key, label in (("dreamer", "image"), ("alchemist", "alchemy"), ("scribe", "text"))
            if bool(state.get(key))
        ]
        if not served:
            role = "nothing enabled"
        elif len(served) == 1:
            role = "image generation" if served == ["image"] else f"{served[0]} only"
        else:
            role = " + ".join(served)

        raw_load = state.get(MODELS_TO_LOAD_KEY)
        load_rules = [str(item) for item in raw_load] if isinstance(raw_load, list) else []
        model_text = "default TOP 2" if not load_rules else ", ".join(load_rules[:2])
        if len(load_rules) > 2:
            model_text += f" +{len(load_rules) - 2}"

        extra_slow = bool(state.get("extra_slow_worker"))
        processes = estimate_inference_processes_per_card(
            max_threads=self._state_int(state, "max_threads", 1),
            queue_size=self._state_int(state, "queue_size", 0),
            load_entries=load_rules,
            serves_image_generation=True,
            extra_slow_worker=extra_slow,
        )
        process_text = (
            "extra-slow: 1 inference process" if extra_slow else f"about {processes} inference process(es) per GPU"
        )
        feature_bits = [
            f"LoRA {'on' if bool(state.get('allow_lora')) else 'off'}",
            f"ControlNet {'on' if bool(state.get('allow_controlnet')) else 'off'}",
            f"post-processing {'on' if bool(state.get('allow_post_processing')) else 'off'}",
        ]
        if bool(state.get("allow_sdxl_controlnet")):
            feature_bits.append("SDXL ControlNet on")
        if bool(state.get("load_large_models")):
            feature_bits.append("large models allowed")

        if bool(state.get("model_pool_enabled")):
            seat_count = self._state_int(state, "model_pool_seats", 0)
            seat_text = "auto seats" if seat_count == 0 else f"{seat_count} seat(s)"
            raw_pins = state.get("model_pool_pinned")
            pin_count = len(raw_pins) if isinstance(raw_pins, list) else 0
            ranker = "ranker on" if bool(state.get("model_pool_ranker_enabled")) else "ranker off"
            budget = state.get("model_pool_download_budget_gb", 0)
            try:
                budget_value = float(budget) if isinstance(budget, int | float | str) else 0.0
                budget_text = f", {budget_value:g} GB auto-download budget" if budget_value > 0 else ""
            except (TypeError, ValueError):
                budget_text = ""
            pool_text = f"pool: {seat_text}, {pin_count} pin(s), {ranker}{budget_text}"
        else:
            pool_text = "pool: off"

        text = Text("Current: ", style="bold")
        text.append(role, style="cyan" if served else "red")
        if "image" in served:
            # Inference contexts, the image model list, the pool and the image features describe image serving
            # only, so a worker without it is not told it has two inference contexts and a default model set.
            text.append(f"  |  {process_text}  |  models: {model_text}  |  {pool_text}  |  ")
            text.append(" / ".join(feature_bits))
        return text

    def _change_summary(self) -> Text:
        """Show dirty-field names, and separately call out restart-required edits."""
        dirty_labels, restart_labels = self._dirty_field_labels()
        if not dirty_labels:
            return Text("No unsaved changes.", style="grey62")
        text = Text("Unsaved: ", style="bold yellow")
        text.append(self._limited_labels(dirty_labels), style="yellow")
        if restart_labels:
            text.append("  |  restart required for: ", style="bold dark_orange")
            text.append(self._limited_labels(restart_labels), style="dark_orange")
        else:
            text.append("  |  no restart needed", style="grey62")
        return text

    def _dirty_field_labels(self) -> tuple[list[str], list[str]]:
        """Return all dirty field labels and the subset that require restart."""
        try:
            current = self._widget_state()
        except Exception:  # noqa: BLE001 - summary is advisory only
            return [], []
        baseline = self._clean_state
        if baseline is None:
            return [], []
        by_key = {field.key: field for field in _RENDERED_FIELDS}
        dirty: list[str] = []
        restart: list[str] = []
        for key, value in current.items():
            if baseline.get(key) == value:
                continue
            field = by_key.get(key)
            label = field.label if field is not None else key
            dirty.append(label)
            if field is not None and field.requires_restart:
                restart.append(label)
        gpu_editor = self._gpu_editor()
        if gpu_editor is not None and gpu_editor.is_dirty():
            dirty.append("Per-GPU settings")
            restart.append("Per-GPU settings")
        return dirty, restart

    @staticmethod
    def _limited_labels(labels: list[str], *, limit: int = 4) -> str:
        """Compact a label list for single-line summaries."""
        if len(labels) <= limit:
            return ", ".join(labels)
        return f"{', '.join(labels[:limit])} +{len(labels) - limit}"

    @staticmethod
    def _state_int(state: dict[str, object], key: str, default: int) -> int:
        """Read an int-ish value from live state."""
        raw = state.get(key, default) or default
        if not isinstance(raw, int | float | str):
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default

    def _refresh_live_warnings(self, state: dict[str, object]) -> None:
        """Render persistent validation warnings/errors without blocking in-progress edits."""
        issues = validate_config_interlocks(state)
        target = self.query_one("#config-live-warnings", Static)
        if not issues:
            target.display = False
            target.update("")
            return
        target.display = True
        saved_issues = frozenset(validate_config_interlocks(self._merged_config_state([])))
        errors = [issue.message for issue in issues if blocks_save(issue, saved_issues)]
        warnings = [_advisory_text(issue) for issue in issues if not blocks_save(issue, saved_issues)]
        shown = errors[:3] if errors else warnings[:3]
        prefix = "Fix before saving"
        style = "bold red"
        if not errors:
            prefix = "Config warning" if len(shown) == 1 else "Config warnings"
            style = "yellow"
        extra = len(errors or warnings) - len(shown)
        text = Text(f"{prefix}: ", style=style)
        text.append(" ".join(_sentence(message) for message in shown), style=style)
        if extra > 0:
            text.append(f" (+{extra} more)", style=style)
        target.update(text)
