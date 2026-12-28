"""Terminal settings navigation and portable history use the same checks as the browser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, Select, SelectionList, Static, TextArea

from horde_worker_regen.dashboard import history
from horde_worker_regen.tui import config_form
from horde_worker_regen.tui.widgets.config_editor import ConfigEditorView, EditorSource
from horde_worker_regen.tui.widgets.config_tools import ConfigTools, EditorPreferences


@pytest.fixture
def settings(tmp_path: Path) -> Path:
    """A real settings file with portable and private values."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text(
        "dreamer_name: PrivateWorker\napi_key: private-key\nmax_threads: 2\nqueue_size: 1\n",
        encoding="utf-8",
    )
    return path


def test_draft_filters_unsafe_or_invalid_edits(settings: Path) -> None:
    """Local recovery accepts public names but excludes credentials, arbitrary text and invalid values."""
    prefs = EditorPreferences(settings)
    prefs.save_draft(
        {"queue_size": 2, "max_threads": "private", "api_key": "private", "dreamer_name": "PublicWorker"},
        {"queue_size": 1, "dreamer_name": "OldName", "api_key": "private"},
    )
    profile = json.loads(prefs.draft.read_text(encoding="utf-8"))
    assert profile["changes"] == {"queue_size": 2, "dreamer_name": "PublicWorker"}
    assert profile["base"] == {"queue_size": 1, "dreamer_name": "OldName"}
    assert profile["omitted"] == 2
    assert "private" not in prefs.draft.read_text(encoding="utf-8")
    prefs.save_draft({}, {})
    assert not prefs.draft.exists()


async def test_terminal_history_transfer_and_selective_restore(settings: Path) -> None:
    """Exercise actual controls, review, stale selection protection, and the revision-checked writer."""
    app = App()
    data, revision = config_form.load_revision(settings)
    fields = [field for field in config_form.CONFIG_FIELDS if field.key in ("max_threads", "queue_size")]
    connected = True
    live = {"max_threads": 1}
    modal = ConfigTools(
        settings,
        fields,
        dict(data),
        dict(data),
        lambda: (dict(live), True),
        set(),
        revision,
        lambda: connected,
        dirty=False,
        recovering=False,
    )
    async with app.run_test(size=(100, 48)) as pilot:
        app.push_screen(modal)
        await pilot.pause()
        modal.query_one("#tools-search", Input).value = "max_threads"
        await pilot.pause()
        selected = modal._selected()
        assert selected and selected.key == "max_threads"
        assert "Active 1 (temporary limit" in str(modal.query_one("#tools-detail", Static).render())
        modal._perform("favorite")
        assert EditorPreferences(settings).read_favorites() == {"max_threads"}
        modal.query_one("#tools-filter", Select).value = "Differs from live"
        await pilot.pause()
        assert len(modal._matches) == 1
        live.clear()
        modal._refresh_readings()
        assert not modal._matches
        live["max_threads"] = 1
        modal._refresh_readings()
        assert modal._selected() == selected
        modal._perform("capture")
        modal._perform("export")
        profile = modal.query_one("#tools-json", TextArea)
        assert "private" not in profile.text.lower()
        profile.text = json.dumps({"format": history.PROFILE_FORMAT, "settings": {"queue_size": 2, "max_threads": 3}})
        modal._perform("import")
        await pilot.pause()
        diff = modal.query_one("#tools-diff", SelectionList)
        diff.select("queue_size")
        modal._perform("preview")
        assert config_form.load_revision(settings)[1] == revision
        diff.select("max_threads")
        with pytest.raises(ValueError, match="Check"):
            modal._perform("restore")
        diff.deselect("max_threads")
        connected = False
        with pytest.raises(ValueError, match="Reconnect"):
            modal._perform("restore")
        connected = True
        modal._perform("preview")
        modal._perform("restore")
        await pilot.pause()
    saved = config_form.load_config(settings)
    assert saved["queue_size"] == 2 and saved["max_threads"] == 2
    assert saved["api_key"] == "private-key"
    assert len(history.view(settings)["entries"]) == 2


@pytest.mark.slow
async def test_editor_rebases_checked_edits_and_keeps_before_and_after(settings: Path) -> None:
    """A concurrent writer's conflicting edit survives and the reviewed form is only saved explicitly."""

    class Harness(App[None]):
        def compose(self) -> ComposeResult:
            yield ConfigEditorView(config_path=settings, history_allowed=lambda: True)

    from horde_worker_regen.app_state import ExperienceLevel

    app = Harness()
    async with app.run_test(size=(100, 48)) as pilot:
        editor = app.query_one(ConfigEditorView)
        editor.set_experience_level(ExperienceLevel.DEVELOPER)
        editor.query_one("#cfg-max_threads", Input).value = "3"
        editor.query_one("#cfg-queue_size", Input).value = "2"
        await pilot.pause()
        editor._remember_draft()
        assert EditorPreferences(settings).draft.is_file()
        disk = config_form.load_config(settings)
        disk["max_threads"] = 4
        config_form.save_config(disk, settings)
        assert not editor._save()
        editor._open_tools()
        await pilot.pause()
        tools = app.screen
        assert isinstance(tools, ConfigTools)
        assert tools.query_one("#tools-edits", SelectionList).selected == ["queue_size"]
        tools._perform("merge")
        await pilot.pause()
        assert editor.query_one("#cfg-max_threads", Input).value == "4"
        assert editor.query_one("#cfg-queue_size", Input).value == "2"
        assert config_form.load_config(settings)["queue_size"] == 1
        assert editor._save()
        assert not EditorPreferences(settings).draft.exists()
        versions = history.view(settings)["entries"]
        assert [item["changes"] for item in versions] == [0, 1]


@pytest.mark.slow
async def test_late_attach_recovers_as_unsaved_form_and_resumes_drafting(settings: Path) -> None:
    """Wait for confirmed access, recover next to fresh edits, and keep conflicting values unchecked."""
    allowed = False

    class Harness(App[None]):
        def compose(self) -> ComposeResult:
            yield ConfigEditorView(config_path=settings, history_allowed=lambda: allowed)

    prefs = EditorPreferences(settings)
    prefs.save_draft({"queue_size": 2, "dreamer_name": "Former"}, {"queue_size": 1, "dreamer_name": "Different"})
    app = Harness()
    async with app.run_test(size=(100, 48)) as pilot:
        editor = app.query_one(ConfigEditorView)
        assert not editor._recovering
        allowed = True
        editor.update_history_access()
        assert editor._recovering
        editor.query_one("#cfg-max_threads", Input).value = "3"
        editor._open_tools()
        await pilot.pause()
        tools = app.screen
        assert isinstance(tools, ConfigTools)
        assert "gpu_overrides" in {field.key for field in tools._fields}
        assert "gpu_pop_balance_threshold" in tools._hidden
        tools._perform("recover")
        assert tools.query_one("#tools-diff", SelectionList).selected == ["queue_size"]
        tools._perform("use-draft")
        await pilot.pause()
        assert not editor._recovering
        assert editor.query_one("#cfg-queue_size", Input).value == "2"
        assert editor.query_one("#cfg-max_threads", Input).value == "3"
        assert editor.query_one("#cfg-dreamer_name", Input).value == "PrivateWorker"
        assert config_form.load_config(settings)["queue_size"] == 1
        assert json.loads(prefs.draft.read_text(encoding="utf-8"))["changes"] == {"queue_size": 2, "max_threads": 3}
        assert editor._save()
        assert not prefs.draft.exists()


@pytest.mark.slow
async def test_file_access_changes_while_editing(settings: Path) -> None:
    """Wait for confirmation, preserve edits on disconnect, and check again at Save."""
    source = EditorSource(None, reason="Waiting for host")

    class Harness(App[None]):
        def compose(self) -> ComposeResult:
            yield ConfigEditorView(config_path=settings, source=lambda: source, history_allowed=lambda: True)

    original = settings.read_bytes()
    app = Harness()
    async with app.run_test(size=(100, 48)) as pilot:
        editor = app.query_one(ConfigEditorView)
        name = editor.query_one("#cfg-dreamer_name", Input)
        save = editor.query_one("#config-save", Button)
        assert name.value != "PrivateWorker"
        assert save.disabled and not editor._save()
        source = EditorSource(settings)
        editor.update_history_access()
        await pilot.pause()
        assert not save.disabled and name.value == "PrivateWorker"
        name.value = "Reviewed"
        source = EditorSource(None, reason="Disconnected")
        assert not editor._save()
        editor.update_history_access()
        assert save.disabled and settings.read_bytes() == original
        source = EditorSource(settings)
        editor.update_history_access()
        assert name.value == "Reviewed" and editor._save()
        assert config_form.load_revision(settings)[0]["dreamer_name"] == "Reviewed"
