"""Find and compare settings without exposing credentials or bypassing the editor's revision check."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.text import Text
from ruamel.yaml.error import YAMLError
from textual.app import ComposeResult
from textual.containers import Grid, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    OptionList,
    Select,
    SelectionList,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from horde_worker_regen.app_state import APP_STATE_DIR_NAME, ExperienceLevel, _atomic_write_text
from horde_worker_regen.dashboard import configuration, history
from horde_worker_regen.tui.config_form import ConfigField, current_value, field_yaml_path, load_revision
from horde_worker_regen.tui.responsive import ResponsiveModalScreen


class EditorPreferences:
    """Store favorite keys and recoverable edits next to the edited file."""

    def __init__(self, path: Path) -> None:
        """Scope recovery to the selected settings file."""
        self.directory = path.parent / APP_STATE_DIR_NAME
        self.draft = self.directory / f"{path.name}.draft.json"
        self.favorites = self.directory / "terminal-favorites.json"

    def read_favorites(self) -> set[str]:
        """Read saved keys, tolerating removed fields."""
        if not self.favorites.exists():
            return set()
        keys = json.loads(self.favorites.read_text(encoding="utf-8"))
        if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
            raise ValueError("Invalid favorite keys.")
        return set(keys)

    def save_favorites(self, keys: set[str]) -> None:
        """Remember a favorite list without storing any values."""
        self.directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(self.favorites, json.dumps(sorted(keys)))

    def save_draft(self, changes: Mapping[str, object], base: Mapping[str, object], *, omitted: int = 0) -> int:
        """Save constrained values plus the three public worker names, never credentials or paths."""
        safe = history.recoverable_edits(changes)
        skipped = omitted + len(changes) - len(safe)
        if not safe and not skipped:
            self.draft.unlink(missing_ok=True)
            return 0
        self.directory.mkdir(parents=True, exist_ok=True)
        previous = history.recoverable_edits({k: base.get(k) for k in safe})
        _atomic_write_text(
            self.draft, json.dumps({"changes": safe, "base": previous, "omitted": skipped}, allow_nan=False)
        )
        return skipped


@dataclass(frozen=True)
class RecoveredEdits:
    """Previously saved edits chosen for recovery into the unsaved form."""

    revision: str
    values: dict[str, object]


@dataclass(frozen=True)
class MergeEdits:
    """A reviewed subset of existing edits to reapply to a fresh form without saving it."""

    revision: str
    keys: tuple[str, ...]


class ConfigTools(ResponsiveModalScreen[tuple[str, str] | MergeEdits | RecoveredEdits | None]):
    """Search, review and restore settings using the same history checks as the browser."""

    DEFAULT_CSS = """
    ConfigTools { align: center middle; }
    ConfigTools #tools-panel {
        width: 96%; max-width: 112; height: 95%; border: round $primary; background: $surface; padding: 0 1;
    }
    ConfigTools TabbedContent, ConfigTools ContentSwitcher, ConfigTools TabPane { height: auto; }
    ConfigTools Grid { height: auto; grid-size: 2; grid-columns: 1fr 1fr; grid-rows: 3; }
    ConfigTools Button { width: 100%; min-width: 0; }
    ConfigTools OptionList { height: 9; }
    ConfigTools.-short #tools-panel { height: 100%; }
    ConfigTools.-short #tools-list { height: 5; }

    ConfigTools TextArea { height: 6; }
    ConfigTools #tools-note { color: $warning; height: auto; }
    """
    BINDINGS = [("escape", "close", "Back to settings")]

    def __init__(
        self,
        path: Path,
        fields: list[ConfigField],
        values: dict[str, object],
        saved: dict[str, object],
        readings: Callable[[], tuple[dict[str, object], bool]],
        edited: set[str],
        revision: str,
        allowed: Callable[[], bool],
        *,
        dirty: bool,
        recovering: bool,
        gpu_dirty: bool = False,
        hidden: dict[str, ExperienceLevel] | None = None,
    ) -> None:
        """Capture display values with credentials already removed and a live ownership check."""
        super().__init__()
        self._path = path
        self._prefs = EditorPreferences(path)
        self._fields = fields
        self._values = values
        self._saved = saved
        self._readings = readings
        self._live, self._temporary_limit = readings()
        self._edited = edited
        self._revision = revision
        self._allowed = allowed
        self._dirty = dirty
        self._gpu_dirty = gpu_dirty
        self._hidden = hidden or {}
        self._merge_revision: str | None = None
        self._recovering = recovering
        self._favorites: set[str] = set()
        self._matches: list[ConfigField] = []
        self._source: dict[str, object] = {}
        self._checked: dict[str, object] | None = None
        self._draft_changes: dict[str, object] = {}

    def compose(self) -> ComposeResult:
        """Keep keyboard navigation, the comparison and transfer controls in one dialog."""
        with VerticalScroll(id="tools-panel"):
            yield Static("Enter opens a result   |   Tab for actions   |   Esc closes")
            yield Static("", id="tools-note", markup=False)
            with TabbedContent():
                with TabPane("Find", id="tools-find"):
                    yield Input(placeholder="Search names, help and YAML keys", id="tools-search")
                    yield Select(
                        [
                            (s, s)
                            for s in (
                                "All",
                                "Favorites",
                                "Edited",
                                "Non-default",
                                "Needs restart",
                                "Differs from live",
                            )
                        ],
                        value="All",
                        allow_blank=False,
                        id="tools-filter",
                    )
                    yield OptionList(id="tools-list")
                    yield Static("", id="tools-detail", markup=False)
                    with Grid():
                        yield Button("Open field", id="tools-open", variant="primary")
                        yield Button("Favorite", id="tools-favorite")
                        yield Button("Use default", id="tools-default")
                        yield Button("Undo edit", id="tools-undo")
                with TabPane("Review", id="tools-review"):
                    yield Static("Compare disk and draft. Reload keeps checked edits. Conflicts start unchecked.")
                    yield SelectionList[str](id="tools-edits")
                    yield Static("", id="tools-conflicts", markup=False)
                    yield Button("Reload and keep checked edits", id="tools-merge", disabled=True)
                with TabPane("History", id="tools-history"):
                    yield Static(
                        "Portable settings exclude credentials, names, text, models, paths and per-card settings."
                    )
                    yield Select([], prompt="Select a version", id="tools-versions")
                    with Grid():
                        yield Button("Save version", id="tools-capture")
                        yield Button("Compare", id="tools-compare")
                        yield Button("Recover draft", id="tools-recover", disabled=not self._recovering)
                        yield Button("Discard draft", id="tools-discard", disabled=not self._recovering)
                    yield Static("Select changes with Space. Each row shows saved and proposed values.")
                    yield SelectionList[str](id="tools-diff")
                    yield Button("Use checked edits in form", id="tools-use-draft", variant="primary")
                    yield Checkbox("Allow Developer changes to recovery and memory limits", id="tools-developer")
                    with Grid():
                        yield Button("Check changes", id="tools-preview")
                        yield Button("Apply checked", id="tools-restore", disabled=True, variant="success")
                with TabPane("Transfer", id="tools-transfer"):
                    yield Static(
                        "Export saved settings or paste a trusted JSON profile. Check hardware limits before applying."
                    )
                    yield TextArea(id="tools-json")
                    with Grid():
                        yield Button("Export JSON", id="tools-export")
                        yield Button("Compare JSON", id="tools-import")
                        yield Button("Copy JSON", id="tools-copy")
            yield Button("Back to settings", id="tools-close")

    def on_mount(self) -> None:
        """Read only the metadata for this worker and offer a draft if one was left behind."""
        self.set_interval(4, self._refresh_readings)
        self.query_one("#tools-use-draft", Button).display = False
        available = self._allowed()
        self.query_one("#tools-favorite", Button).disabled = not available
        if available:
            try:
                self._favorites = self._prefs.read_favorites()
                self._refresh_versions()
                self._review_edits()
            except (ValueError, OSError, YAMLError):
                self._note("Cannot read saved versions or favorites. Check the worker's state directory.")
        else:
            tabs = self.query_one(TabbedContent)
            tabs.hide_tab("tools-review")
            tabs.hide_tab("tools-history")
            tabs.hide_tab("tools-transfer")
        if self._recovering and available:
            self.query_one(TabbedContent).active = "tools-history"
            self._note("A previous draft is available. Select Recover draft to compare it with saved settings.")
        self._filter()
        if not self._recovering:
            self.query_one("#tools-search", Input).focus()

    def _note(self, message: str) -> None:
        note = self.query_one("#tools-note", Static)
        note.update(message)
        if self.is_mounted:
            self.call_after_refresh(note.scroll_visible)

    def _review_edits(self) -> None:
        if not self._dirty:
            self.query_one("#tools-conflicts", Static).update("No unsaved edits.")
            return
        data, revision = load_revision(self._path)
        options = []
        for field in self._fields:
            key = field.key
            if key not in self._edited or field.secret or field.section == "Multi-GPU":
                continue
            latest = current_value(field, data)
            conflict = latest != self._saved.get(key)
            flag = "Conflict. " if conflict else ""
            restart = " (restart)" if field.requires_restart else ""
            values = f"{latest!r} -> {self._values.get(key)!r}"
            options.append((Text(f"{flag}{field.label}{restart}: {values[:300]}"), key, not conflict))
        self.query_one("#tools-edits", SelectionList).add_options(options)
        if self._gpu_dirty or len(options) != len(self._edited):
            detail = "Undo changes to credentials, per-card or hidden settings before merging."
        elif revision == self._revision:
            detail = "The file has not changed. Use Save in Config when ready."
        else:
            detail = "The file changed. Review the latest values and your edits above."
            self._merge_revision = revision
            self.query_one("#tools-merge", Button).disabled = False
        self.query_one("#tools-conflicts", Static).update(detail)

    def _refresh_versions(self) -> None:
        page = history.view(self._path)
        entries = [
            (
                f"{datetime.fromisoformat(row['date']).astimezone():%Y-%m-%d %H:%M:%S}  ({row['changes']} changes)",
                row["id"],
            )
            for row in page["entries"]
        ]
        versions = self.query_one("#tools-versions", Select)
        versions.set_options(entries)
        if entries:
            versions.value = entries[0][1]
        if page["warning"]:
            self._note(page["warning"])

    def _refresh_readings(self) -> None:
        live, temporary = self._readings() if self._allowed() else ({}, False)
        if (live, temporary) == (self._live, self._temporary_limit):
            return
        self._live, self._temporary_limit = live, temporary
        if self.query_one("#tools-filter", Select).value == "Differs from live":
            self._filter(keep=self._selected())
        else:
            self._detail()

    def _filter(self, *, keep: ConfigField | None = None) -> None:
        query = self.query_one("#tools-search", Input).value.casefold().split()
        group = self.query_one("#tools-filter", Select).value
        self._matches.clear()
        labels: list[Text] = []
        for field in self._fields:
            key = field.key
            match = {
                "Favorites": key in self._favorites,
                "Edited": key in self._edited,
                "Non-default": not field.secret and self._values.get(key) != field.default(),
                "Needs restart": field.requires_restart,
                "Differs from live": key in self._live and self._live[key] != self._saved.get(key),
            }
            keywords = " ".join(
                (
                    key,
                    ".".join(field_yaml_path(field)),
                    field.section,
                    field.label,
                    field.help,
                    configuration.setting_aliases(key),
                )
            ).casefold()
            if not match.get(str(group), True) or not all(word in keywords for word in query):
                continue
            self._matches.append(field)
            labels.append(Text(f"{'* ' if key in self._favorites else ''}{field.label}  ({field.section})"))
        results = self.query_one("#tools-list", OptionList)
        results.clear_options().add_options(labels)
        results.highlighted = self._matches.index(keep) if keep and keep in self._matches else (0 if labels else None)
        self._detail()

    def _selected(self) -> ConfigField | None:
        index = self.query_one("#tools-list", OptionList).highlighted
        return self._matches[index] if index is not None and index < len(self._matches) else None

    def _detail(self) -> None:
        field = self._selected()
        for button in ("open", "default", "undo", "favorite"):
            self.query_one(f"#tools-{button}", Button).disabled = (
                not field
                or (button == "favorite" and not self._allowed())
                or (
                    button in ("default", "undo")
                    and (field.secret or field.key in self._hidden or field.section == "Multi-GPU")
                )
            )
        detail = "No matching settings at this level. Check the Dashboard tab for more detail levels."
        if field:
            key = field.key
            detail = ".".join(field_yaml_path(field)) + (" (restart after changing)" if field.requires_restart else "")
            level = self._hidden.get(key)
            self.query_one("#tools-open", Button).label = f"Open {level.value.title()}" if level else "Open field"
            if field.section == "Multi-GPU":
                detail += "  See the per-GPU page for card selection and overrides."
            elif not field.secret and not level:
                detail += (
                    f"\nDraft {self._values.get(key)!r}   Saved {self._saved.get(key)!r}   Default {field.default()!r}"
                )[:400]
                if key in self._live:
                    detail += f"   Active {self._live[key]!r}"[:150]
                    if key == "max_threads" and self._temporary_limit:
                        detail += " (temporary limit, see Control)"
                else:
                    detail += "   Active value not reported" if self._live else "   Active values unavailable"
            self.query_one("#tools-favorite", Button).label = "Unfavorite" if key in self._favorites else "Favorite"
        self.query_one("#tools-detail", Static).update(detail)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Let Enter open the first result directly from the search box."""
        if event.input.id == "tools-search" and (field := self._selected()):
            self.dismiss(("reveal" if field.key in self._hidden else "open", field.key))

    def on_input_changed(self, event: Input.Changed) -> None:
        """Search across categories as the query changes."""
        if event.input.id == "tools-search":
            self._filter()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Update the filter or discard the previous source's comparison."""
        if event.select.id == "tools-filter":
            self._filter()
        elif event.select.id == "tools-versions" and "id" in self._source and event.value != self._source["id"]:
            self._clear_comparison()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        """Preview only the selected field."""
        if event.option_list.id == "tools-list":
            self._detail()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Enter on a search result jumps to the field."""
        if event.option_list.id == "tools-list" and (field := self._selected()):
            self.dismiss(("reveal" if field.key in self._hidden else "open", field.key))

    def _clear_comparison(self) -> None:
        self._source = {}
        self._draft_changes = {}
        self.query_one("#tools-use-draft", Button).display = False
        self._checked = None
        self.query_one("#tools-restore", Button).disabled = True
        self.query_one("#tools-preview", Button).disabled = False
        self.query_one("#tools-diff", SelectionList).clear_options()

    def _compare(self, source: dict[str, object]) -> None:
        self._clear_comparison()
        rows = history.perform(self._path, {"action": "compare", "revision": self._revision, **source})["rows"]
        self._source = source
        options = []
        for row in rows:
            flags = (" (Developer)" if row["developer"] else "") + (" (restart)" if row["restart"] else "")
            options.append((Text(f"{row['label']}: {row['current']} -> {row['value']}{flags}"), row["key"]))
        self.query_one("#tools-diff", SelectionList).add_options(options)
        self.query_one(TabbedContent).active = "tools-history"
        self._note(f"{len(rows)} differences. Choose changes below." if rows else "No differences.")

    def _review_draft(self) -> None:
        self._clear_comparison()
        data, revision = load_revision(self._path)
        if revision != self._revision:
            raise FileExistsError
        draft = json.loads(self._prefs.draft.read_text(encoding="utf-8"))
        if (
            not isinstance(draft, dict)
            or not isinstance(draft.get("changes"), dict)
            or not isinstance(draft.get("base"), dict)
        ):
            raise ValueError("Invalid recovery draft.")
        base = draft["base"]
        changes = history.recoverable_edits(draft["changes"])
        options = []
        for field in self._fields:
            key = field.key
            if key not in changes or field.section == "Multi-GPU":
                continue
            latest = current_value(field, data)
            if latest == changes[key] and key not in self._edited:
                continue
            conflict = key in self._edited or key not in base or latest != base[key]
            flag = "Conflict. " if conflict else ""
            self._draft_changes[key] = changes[key]
            old = self._values.get(key) if key in self._edited else latest
            options.append((Text(f"{flag}{field.label}: {old!r} -> {changes[key]!r}"), key, not conflict))
        self.query_one("#tools-diff", SelectionList).add_options(options)
        self.query_one("#tools-use-draft", Button).display = bool(options)
        self.query_one("#tools-preview", Button).disabled = True
        skipped = draft.get("omitted", 0)
        detail = f"Re-enter {skipped} omitted edits such as credentials, paths or models." if skipped else ""
        self._note(f"{len(options)} recoverable edits. Conflicting edits are unchecked. {detail}")

    def _perform(self, action: str) -> None:
        if not self._allowed():
            raise ValueError("Reconnect to the worker's confirmed configuration file.")
        if action == "favorite" and (field := self._selected()):
            self._favorites.symmetric_difference_update({field.key})
            self._prefs.save_favorites(self._favorites)
            self._filter()
            return
        if action == "merge" and self._merge_revision:
            selected = self.query_one("#tools-edits", SelectionList).selected
            if not selected:
                raise ValueError("Check edits to keep, or use Reload in Config to discard all edits.")
            self.dismiss(MergeEdits(self._merge_revision, tuple(selected)))
            return
        if action == "discard":
            self._prefs.draft.unlink(missing_ok=True)
            self.dismiss(("discard", ""))
            return
        if action == "recover":
            self._review_draft()
            return
        if action == "use-draft":
            keys = self.query_one("#tools-diff", SelectionList).selected
            if not keys or not self._draft_changes:
                raise ValueError("Choose at least one edit to recover.")
            if (
                any(configuration.editable_fields()[key].risk_level == "dangerous" for key in keys)
                and not self.query_one("#tools-developer", Checkbox).value
            ):
                raise ValueError("Confirm Developer changes before recovering these edits.")
            self.dismiss(RecoveredEdits(self._revision, {key: self._draft_changes[key] for key in keys}))
            return
        if self._dirty:
            raise ValueError("Save or discard your edits before using saved versions.")
        payload: dict[str, Any] = {"revision": self._revision}
        if action == "capture":
            history.perform(self._path, {**payload, "action": "capture"})
            self._refresh_versions()
            self._note("Current settings recorded.")
        elif action == "export":
            profile = history.perform(self._path, {**payload, "action": "export"})
            self.query_one("#tools-json", TextArea).text = json.dumps(profile, indent=2)
            self._note("Copy this profile to transfer your portable settings.")
        elif action == "copy":
            self.app.copy_to_clipboard(self.query_one("#tools-json", TextArea).text)
            self._note("Clipboard request sent. Some terminals require manual selection.")
        elif action == "compare":
            self._compare({"id": self.query_one("#tools-versions", Select).value})
        elif action == "import":
            self._compare({"profile": json.loads(self.query_one("#tools-json", TextArea).text)})
        elif action in ("preview", "restore"):
            payload.update(
                self._source,
                selected=self.query_one("#tools-diff", SelectionList).selected,
                developer=self.query_one("#tools-developer", Checkbox).value,
            )
            if action == "restore" and self._checked != payload:
                raise ValueError("Check this selection before applying it.")
            result = history.perform(self._path, {**payload, "action": action})
            warning = " ".join(result["warnings"])
            if action == "preview":
                self._checked = payload
                self.query_one("#tools-restore", Button).disabled = False
                self._note(
                    f"Checked {len(result['changed'])} edits. {len(result['restart'])} need a restart. {warning}"
                )
            else:
                self.dismiss(("restore", f"Saved changes. {len(result['restart'])} need a restart. {warning}"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Act only on reviewed data and retain the current form on any failure."""
        action = (event.button.id or "").removeprefix("tools-")
        if action == "close":
            self.action_close()
        elif action in ("open", "default", "undo"):
            if field := self._selected():
                self.dismiss(("reveal" if field.key in self._hidden else action, field.key))
        else:
            try:
                self._perform(action)
            except FileExistsError:
                self._note("The file changed. Reload settings from disk before comparing.")
            except ValueError as error:
                self._note(str(error))
            except (OSError, YAMLError):
                self._note("Could not read or save the worker settings. Check file access.")

    def action_close(self) -> None:
        """Return to the editor without applying changes."""
        self.dismiss(None)
