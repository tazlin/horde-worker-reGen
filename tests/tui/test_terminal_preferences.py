"""Exercise the terminal dashboard's launch choices, help and independent reading controls."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
from textual.widgets import Select, TabbedContent

from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerConfigSummary, WorkerStateSnapshot
from horde_worker_regen.tui.app import HordeWorkerTUI
from horde_worker_regen.tui.widgets.gpus import GpusView
from horde_worker_regen.tui.widgets.live_view import LiveView
from horde_worker_regen.tui.widgets.logs import LogsView
from horde_worker_regen.tui.widgets.stats import StatsView
from horde_worker_regen.tui.worker_launcher import WorkerProcessMode
from tests.tui._fake_supervisor import FakeSupervisor
from tests.tui.test_experience_levels import _make_app, _screen_text


@pytest.mark.slow
async def test_terminal_launch_help_and_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first tab survives a session. Narrow terminals can reach support without leaving Home."""
    fake, app = _make_app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        bundle = Mock()
        monkeypatch.setattr(app.query_one(LogsView), "action_support_bundle", bundle)
        await pilot.press("f2", "ctrl+b")
        assert fake.pause_calls == 1
        bundle.assert_called_once()
        app.query_one("#experience-first-tab", Select).value = "live"
        await pilot.pause()
        assert not app._config_is_dirty()
        assert app._app_state_store.load().terminal_first_tab == "live"
        await pilot.press("?", "end")
        await pilot.wait_for_scheduled_animations()
        assert "Getting help" in _screen_text(app)

    relaunched = HordeWorkerTUI(
        FakeSupervisor(mode=WorkerProcessMode.REAL),
        app_state_store=app._app_state_store,
        config_path=tmp_path / "bridgeData.yaml",
        gpu_probe=list,
    )
    async with relaunched.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert relaunched.query_one("#main-tabs", TabbedContent).active == "tab-live"
        commands = [command.title for command in relaunched.get_system_commands(relaunched.screen)]
        assert any("Refresh readings now" in title for title in commands)
        assert any("Support bundle" in title for title in commands)
        await pilot.press("f8")
        assert "Readings frozen" in _screen_text(relaunched)
        relaunched.query_one("#experience-browser", Select).value = "native"
        await pilot.pause()
        assert app._app_state_store.load().browser_dashboard == "native"
        assert not relaunched._config_is_dirty()


@pytest.mark.slow
async def test_worker_context_fits_narrow_status_bar(tmp_path: Path) -> None:
    """A long worker name stays visible as literal text beside the connection and simulation indicators."""
    fake, app = _make_app(tmp_path)
    config = WorkerConfigSummary(worker_version="test", dreamer_name="[red]Ginkgo Garden Volunteer run")
    async with app.run_test(size=(52, 24)) as pilot:
        await pilot.pause()
        fake.latest_snapshot = WorkerStateSnapshot(config=config, timestamp=1)
        app._tick()
        await pilot.pause()
        status = _screen_text(app).splitlines()[0]
        assert "Simulation" in status and "Local [red]Ginkgo" in status and "…" in status


@pytest.mark.slow
async def test_freeze_only_holds_the_selected_tabs_readings(tmp_path: Path) -> None:
    """Hold stale numbers visibly while a changing export control, status and other tabs remain live."""
    fake, app = _make_app(tmp_path)
    config = WorkerConfigSummary(worker_version="test", dreamer_name="Example")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        initial = WorkerStateSnapshot(config=config, timestamp=1)
        fake.latest_snapshot = initial
        app._tick()
        app._navigate_to("tab-stats")
        await pilot.pause()
        await pilot.press("f8")
        newer = WorkerStateSnapshot(config=config, timestamp=2)
        newer.stats_export.enabled = True
        fake.latest_snapshot = newer
        app._tick()
        await pilot.pause()
        stats = app.query_one(StatsView)
        assert stats._snapshot is initial
        assert stats._export_enabled
        assert "Readings frozen" in _screen_text(app)
        await pilot.press("shift+f8")
        app._tick()
        assert stats._snapshot is newer
        assert app._readings["tab-stats"].frozen
        await pilot.press("f9")
        assert app._app_state_store.load().terminal_refresh_seconds == {"tab-stats": 3}
        assert not app._readings["tab-stats"].frozen
        app._navigate_to("tab-overview")
        await pilot.pause()
        assert "Readings every" not in _screen_text(app)
        assert all(action != "freeze_readings" for _, _, action in app.keyboard_actions())


@pytest.mark.slow
async def test_layout_changes_redraw_the_frozen_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing the level or pressing F6 must not fetch fresh numbers through a frozen tab."""
    from horde_worker_regen.app_state import ExperienceLevel

    fake, app = _make_app(tmp_path)
    config = WorkerConfigSummary(worker_version="test", dreamer_name="Example")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        held = WorkerStateSnapshot(config=config, timestamp=1)
        fake.latest_snapshot = held
        app._tick()
        app._readings["tab-gpus"].frozen = app._readings["tab-live"].frozen = True
        gpu, live = Mock(), Mock()
        monkeypatch.setattr(app.query_one(GpusView), "update_view", gpu)
        monkeypatch.setattr(app.query_one(LiveView), "update_snapshot", live)
        fake.latest_snapshot = WorkerStateSnapshot(config=config, timestamp=2)
        app._commit_experience_level(ExperienceLevel.ADVANCED)
        assert gpu.call_args.args[0] is held and not gpu.call_args.kwargs["simple"]
        await pilot.press("f6")
        assert live.call_args.args[0] is held and live.call_args.kwargs["detailed"]
        assert gpu.call_count == 2
