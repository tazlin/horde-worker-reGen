"""Headless end-to-end smoke test for the TUI app against the fake worker."""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

import pytest
from loguru import logger
from textual.app import App
from textual.command import CommandPalette
from textual.widgets import Button, Input, Static, TabbedContent, Tabs

from horde_worker_regen.app_state import (
    AppStateStore,
    ExperienceLevel,
    OnboardingChoice,
    OverviewTrendWindow,
    OverviewViewMode,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    SUPERVISOR_PROTOCOL_VERSION,
    HordeWorkerDetailsSnapshot,
    WorkerConfigSummary,
    WorkerStateSnapshot,
)
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.run_worker import WorkerLaunchOptions
from horde_worker_regen.tui import app as app_module
from horde_worker_regen.tui.app import (
    _COMPACT_TAB_LABELS,
    REMOTE_EXPOSED_CLASS,
    HordeWorkerTUI,
    ServerMaintenanceModal,
)
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.health import WorkerPhase, derive
from horde_worker_regen.tui.widgets.config_editor import ConfigEditorView
from horde_worker_regen.tui.widgets.onboarding import WorkerStartModal
from horde_worker_regen.tui.widgets.overview import OverviewView
from horde_worker_regen.tui.worker_launcher import WorkerProcessMode, WorkerSupervisor
from tests.tui._fake_supervisor import FakeSupervisor

pytestmark = pytest.mark.slow

# Headless run_test throttles timers, so the test drives the app's tick directly.
_LIVE_PHASES = {
    WorkerPhase.WARMING_UP,
    WorkerPhase.SERVING,
    WorkerPhase.READY,
    WorkerPhase.IDLE,
    WorkerPhase.MAINTENANCE,
    WorkerPhase.PAUSED,
    WorkerPhase.DISCONNECTED,
}


def test_attached_launch_flow_waits_for_the_hosts_first_status() -> None:
    """Pre-status STOPPED defaults must not trigger the start/download/stay-stopped modal."""
    attached = object.__new__(AttachedWorkerSupervisor)
    attached._lifecycle_resolved = False
    assert HordeWorkerTUI._attached_lifecycle_pending(attached)

    attached._lifecycle_resolved = True
    assert not HordeWorkerTUI._attached_lifecycle_pending(attached)


def _capture_messages(level: str) -> tuple[list[tuple[str, bool]], int]:
    """Attach a loguru sink recording ``(message, has a traceback)`` and return it with its sink id."""
    records: list[tuple[str, bool]] = []
    sink_id = logger.add(
        lambda message: records.append((message.record["message"], message.record["exception"] is not None)),
        level=level,
    )
    return records, sink_id


def test_an_exception_textual_catches_reaches_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A handler crash Textual absorbs is logged with its traceback before Textual's own handling runs.

    Textual prints that traceback only to the terminal and returns normally from ``run()``, so without the
    log line the worker is stopped with nothing on disk saying why.
    """
    delegated: list[Exception] = []
    monkeypatch.setattr(App, "_handle_exception", lambda _app, error: delegated.append(error))
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    app = HordeWorkerTUI(FakeSupervisor(), config_path=tmp_path / "bridgeData.yaml", app_state_store=store)
    error = RuntimeError("handler failed")

    records, sink_id = _capture_messages("ERROR")
    try:
        app._handle_exception(error)
    finally:
        logger.remove(sink_id)

    assert delegated == [error]
    assert app.logged_unhandled_exception is True
    assert records == [("The worker TUI caught an unhandled exception and is exiting.", True)]


def test_a_non_zero_return_code_without_a_logged_exception_is_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An app that exits with a failure code by any other path still leaves a line in the log."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    supervisor = FakeSupervisor()

    def _build_app(built_supervisor: FakeSupervisor, **_kwargs: object) -> HordeWorkerTUI:
        app = HordeWorkerTUI(built_supervisor, config_path=tmp_path / "bridgeData.yaml", app_state_store=store)
        monkeypatch.setattr(app, "run", lambda: setattr(app, "_return_code", 1))
        return app

    monkeypatch.setattr(app_module, "_build_supervisor", lambda _args: supervisor)
    monkeypatch.setattr(app_module, "HordeWorkerTUI", _build_app)
    args = argparse.Namespace(
        config=tmp_path / "bridgeData.yaml", load_config_from_env_vars=False, remote_exposed=False
    )

    records, sink_id = _capture_messages("ERROR")
    try:
        app_module._run_app(args)
    finally:
        logger.remove(sink_id)

    assert records == [("The worker TUI exited with return code 1.", False)]


def test_title_uses_the_worker_session_start_instead_of_the_frontend_attach_time(tmp_path: Path) -> None:
    """Reopening a browser keeps the worker's elapsed session clock."""
    app, _, supervisor = _overview_app(tmp_path)
    supervisor.latest_snapshot = WorkerStateSnapshot(
        session_start_time=time.time() - 3665,
        config=WorkerConfigSummary(dreamer_name="Clock", worker_version="0"),
    )

    assert "[01:01:05]" in app._build_title()


async def test_phone_start_modal_fits_and_has_touch_sized_buttons(tmp_path: Path) -> None:
    """The first-launch dialog must neither overflow a phone nor leave one-row tap targets."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    app = HordeWorkerTUI(FakeSupervisor(), config_path=tmp_path / "bridgeData.yaml", app_state_store=store)

    async with app.run_test(size=(55, 40)) as pilot:
        await pilot.pause()
        assert isinstance(app.screen, WorkerStartModal)
        assert app.screen.has_class("-phone"), app.screen.classes
        dialog = app.screen.query_one("#worker-start-dialog")
        button = app.screen.query_one("#worker-start-now", Button)
        assert dialog.size.width <= 53
        assert button.outer_size.height >= 4


@pytest.mark.e2e
async def test_app_boots_renders_and_cycles_tabs(tmp_path: Path) -> None:
    """The app boots the fake worker, renders the status hero, and cycles all tabs without error."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)  # opt in so the worker auto-starts instead of prompting
    # Cycles every tab expecting the operator widgets to be the ones rendered.
    store.set_experience_level(ExperienceLevel.ADVANCED)
    supervisor = WorkerSupervisor(WorkerLaunchOptions(worker_name="SmokeApp"), mode=WorkerProcessMode.FAKE)
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            for _ in range(30):
                app._tick()
                await pilot.pause()
                await asyncio.sleep(0.12)

            # The 30 ticks above exercised update_view (hero + health checklist + cards) without raising.
            assert supervisor.latest_snapshot is not None, "no snapshot reached the app"
            assert supervisor.latest_snapshot.processes, "no processes in snapshot"

            for tab in (
                "tab-control",
                "tab-live",
                "tab-downloads",
                "tab-logs",
                "tab-config",
                "tab-insights",
                "tab-overview",
            ):
                app.query_one("#main-tabs", TabbedContent).active = tab
                app._tick()
                await pilot.pause()
                await asyncio.sleep(0.1)

            snapshot = supervisor.latest_snapshot
            report = derive(snapshot, supervisor.status, time.time() - snapshot.timestamp)
            assert report.phase in _LIVE_PHASES, f"unexpected phase {report.phase}"

            # The F6 view-mode toggle cycles normal -> details -> thin, renders each without error,
            # and persists the active mode.
            assert app._view_mode is OverviewViewMode.NORMAL
            app.action_cycle_view_mode()
            await pilot.pause()
            assert app._view_mode is OverviewViewMode.DETAILS
            # At 120 cols the overview lays out two-up (columns are width-driven now, in every density mode).
            assert app.query_one(OverviewView).has_class("-cols-2")
            assert store.load().overview_view_mode is OverviewViewMode.DETAILS
            app.action_cycle_view_mode()
            await pilot.pause()
            assert app._view_mode is OverviewViewMode.THIN
            app.action_cycle_view_mode()
            await pilot.pause()
            assert app._view_mode is OverviewViewMode.NORMAL
    finally:
        supervisor.stop(timeout=10.0)
    assert not supervisor.is_alive()


async def test_trend_window_cycle_does_not_soft_reset_existing_history(tmp_path: Path) -> None:
    """Changing the trend span is a view change; only the explicit reset action moves the trend epoch."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    fake = FakeSupervisor(alive=True)
    fake.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="Trend", worker_version="0.0.0")
    )
    app = HordeWorkerTUI(fake, config_path=Path("bridgeData.yaml"), app_state_store=store)

    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        await pilot.pause()
        overview = app.query_one(OverviewView)
        overview._trend_epoch = 123.0

        app.action_cycle_trend_window()
        await pilot.pause()

        assert app._trend_window is OverviewTrendWindow.THIRTY_MINUTES
        assert overview.trend_window() is OverviewTrendWindow.THIRTY_MINUTES
        assert overview._trend_epoch == 123.0
        assert store.load().overview_trend_window is OverviewTrendWindow.THIRTY_MINUTES


async def test_reset_trends_clears_all_display_buffers(tmp_path: Path) -> None:
    """The explicit reset action empties every (display-only) trend buffer, not just the render epoch."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    fake = FakeSupervisor(alive=True)
    fake.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="Reset", worker_version="0.0.0")
    )
    app = HordeWorkerTUI(fake, config_path=Path("bridgeData.yaml"), app_state_store=store)

    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        await pilot.pause()
        overview = app.query_one(OverviewView)
        overview._kudos_history.append((10.0, 100.0, 60.0))
        overview._jobs_history.append((10.0, 3))
        overview._forms_history.append((10.0, 2))
        overview._gpu_duty_history.append((10.0, 50.0))

        app.action_reset_trends()
        await pilot.pause()

        assert not overview._kudos_history
        assert not overview._jobs_history
        assert not overview._forms_history
        assert not overview._gpu_duty_history


async def test_config_search_opens_hidden_gpu_controls(tmp_path: Path) -> None:
    """The settings index can reveal advanced per-card controls without editing the configuration."""
    from horde_worker_regen.tui.widgets.config_tools import ConfigTools

    store = AppStateStore(tmp_path / "state.json")
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    app = HordeWorkerTUI(FakeSupervisor(alive=True), app_state_store=store)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-config"
        await pilot.pause()
        editor = app.query_one(ConfigEditorView)
        editor._open_tools()
        await pilot.pause()
        assert isinstance(app.screen, ConfigTools)
        search = app.screen.query_one("#tools-search", Input)
        search.value = "gpu_pop_balance_threshold"
        search.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._experience_level is ExperienceLevel.ADVANCED
        assert editor.query_one("#config-subtabs", TabbedContent).active == "cfgtab-per-gpu"
        assert not editor.is_dirty()


async def test_control_schedule_and_temporary_image_cap(tmp_path: Path) -> None:
    """An owning terminal can set and remove independent pauses and adjust image concurrency."""
    store = AppStateStore(tmp_path / "state.json")
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    fake = FakeSupervisor(alive=True)
    fake.latest_snapshot = WorkerStateSnapshot(
        session_start_time=time.time(),
        config=WorkerConfigSummary(
            dreamer_name="Control", worker_version="test", max_threads=1, max_threads_ceiling=3
        ),
    )
    fake.last_liveness_wall_time = time.time()
    app = HordeWorkerTUI(fake, app_state_store=store)
    async with app.run_test(size=(120, 48)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-control"
        app._tick()
        await pilot.wait_for_scheduled_animations()
        assert await pilot.click("#quiet-set")
        await pilot.click("#break-set")
        app._tick()
        await pilot.pause()
        assert fake.pause_calls == 1
        assert not app.query_one("#quiet-clear", Button).disabled
        await pilot.click("#quiet-clear")
        await pilot.click("#break-clear")
        app.query_one("#image-limit", Input).value = "2"
        await pilot.click("#image-limit-set")
        app._tick()
        await pilot.pause()
        assert fake.resume_calls == 1
        assert fake.set_concurrency_calls == [(None, 2)]
        fake.latest_snapshot.timestamp -= 3600
        app._tick()
        await pilot.pause()
        assert not app.query_one("#image-limit-row").display
        assert "fresh" in str(app.query_one("#image-limit-status", Static).render())


async def test_control_tab_forwards_relegated_controls(tmp_path: Path) -> None:
    """The Control tab owns local pause, auto-start, and horde-maintenance controls."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    fake = FakeSupervisor(alive=True)
    fake.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="Control", worker_version="0.0.0")
    )
    fake.last_liveness_wall_time = time.time()
    app = HordeWorkerTUI(fake, config_path=Path("bridgeData.yaml"), app_state_store=store)

    async with app.run_test(size=(120, 40)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-control"
        app._tick()
        await pilot.pause()

        await pilot.click("#control-pause")
        await pilot.pause()
        await pilot.click("#control-autostart")
        await pilot.pause()
        await pilot.click("#control-maintenance")
        await pilot.pause()

    assert fake.pause_calls == 1
    assert store.load().auto_start_worker is False
    assert fake.server_maintenance == [True]


@pytest.mark.e2e
async def test_view_mode_density_propagates_to_every_tab(tmp_path: Path) -> None:
    """F6 density is app-wide: thin trims Downloads/Logs/Config/Benchmark; details restores them."""
    from textual.widgets import Static

    from horde_worker_regen.tui.config_form import CONFIG_SUBTABS
    from horde_worker_regen.tui.widgets.benchmark import BenchmarkView
    from horde_worker_regen.tui.widgets.config_editor import ConfigEditorView, _subtab_id
    from horde_worker_regen.tui.widgets.downloads import DownloadsView
    from horde_worker_regen.tui.widgets.logs import LogsView

    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)
    # The density contract this asserts is an operator one, and the experience level narrows the same
    # config sub-tabs. Stating the level makes that precondition explicit instead of leaving the result
    # to depend on which of the two wrote sub-tab visibility last.
    store.set_experience_level(ExperienceLevel.ADVANCED)
    supervisor = FakeSupervisor(alive=True)
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)
    essentials_id = _subtab_id(CONFIG_SUBTABS[0][0])
    advanced_id = _subtab_id(CONFIG_SUBTABS[-1][0])
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            for _ in range(8):
                app._tick()
                await pilot.pause()
                await asyncio.sleep(0.1)

            downloads = app.query_one(DownloadsView)
            logs = app.query_one(LogsView)
            config = app.query_one(ConfigEditorView)
            benchmark = app.query_one(BenchmarkView)
            from textual.widgets import TabbedContent as _TC

            cfg_tabs = config.query_one("#config-subtabs", _TC)

            # Normal: everything visible.
            assert downloads.query_one("#downloads-queue", Static).display is True
            assert logs.query_one("#log-controls").display is True
            assert benchmark.query_one("#benchmark-setup").display is True

            # Thin: the trimmed essentials.
            app._view_mode = OverviewViewMode.THIN
            app._tick()
            await pilot.pause()
            assert downloads.query_one("#downloads-queue", Static).display is False
            assert logs.query_one("#log-controls").display is False
            assert benchmark.query_one("#benchmark-setup").display is False
            assert cfg_tabs.active == essentials_id
            assert cfg_tabs.get_tab(advanced_id).display is False

            # Details: the fullest view (the log tally appears; all config sub-tabs return).
            app._view_mode = OverviewViewMode.DETAILS
            app._tick()
            await pilot.pause()
            assert logs.query_one("#log-tally").display is True
            assert benchmark.query_one("#benchmark-setup").display is True
            assert cfg_tabs.get_tab(advanced_id).display is True
    finally:
        supervisor.stop(timeout=10.0)
    assert not supervisor.is_alive()


async def test_tick_judges_responsiveness_on_liveness_not_snapshot_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh liveness frame keeps the worker responsive even when the last full snapshot is old.

    Regression guard for the liveness/snapshot decoupling: ``_tick`` must feed ``derive`` the liveness
    age (loop progress), not the snapshot age (data freshness), so a coalesced or briefly-failing
    snapshot build cannot read as UNRESPONSIVE.
    """
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    supervisor = WorkerSupervisor(WorkerLaunchOptions(worker_name="LivenessApp"), mode=WorkerProcessMode.FAKE)
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)

    now = time.time()
    stale_snapshot = WorkerStateSnapshot(config=WorkerConfigSummary(dreamer_name="L", worker_version="12.0.0"))
    stale_snapshot.timestamp = now - 100.0  # far past any staleness budget
    supervisor.latest_snapshot = stale_snapshot

    captured: list[float | None] = []

    def _recording_derive(snapshot: object, status: object, age: float | None, **kwargs: object) -> object:
        captured.append(age)
        return derive(snapshot, status, age, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("horde_worker_regen.tui.app.derive", _recording_derive)

    async with app.run_test(size=(120, 40)):
        # Fresh liveness despite the 100s-old snapshot: the age fed to derive must reflect liveness.
        supervisor.last_liveness_wall_time = time.time()
        app._tick()
        assert captured, "derive was not called"
        assert captured[-1] is not None and captured[-1] < 5.0

        # With no liveness frame ever seen, it falls back to the (old) snapshot age and reads as stale.
        supervisor.last_liveness_wall_time = None
        app._tick()
        assert captured[-1] is not None and captured[-1] > 90.0


async def test_downloads_tab_label_badges_active_download(tmp_path: Path) -> None:
    """The Downloads tab label gains a live ready/total badge while a download is in flight, then clears."""
    from horde_worker_regen.process_management.ipc.supervisor_channel import (
        CurrentDownloadStatus,
        DownloadPhase,
        DownloadPlanSummary,
        DownloadStatusSnapshot,
    )

    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    supervisor = WorkerSupervisor(WorkerLaunchOptions(worker_name="TabBadge"), mode=WorkerProcessMode.FAKE)
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)

    downloading = WorkerStateSnapshot(config=WorkerConfigSummary(dreamer_name="T", worker_version="0.0.0"))
    downloading.download_plan = DownloadPlanSummary(num_present=1, num_to_download=2)
    downloading.downloads = DownloadStatusSnapshot(
        phase=DownloadPhase.DOWNLOADING,
        current=CurrentDownloadStatus(
            model_name="BigModel",
            feature="image model",
            target_dir="/models",
            downloaded_bytes=512,
            total_bytes=1024,
            speed_bps=4096.0,
        ),
    )

    async with app.run_test(size=(120, 40)) as pilot:
        tabs = app.query_one("#main-tabs", TabbedContent)

        supervisor.latest_snapshot = downloading
        app._tick()
        await pilot.pause()
        # plan: 1 present + 2 to download => 1 of 3 ready (single-sourced from on-disk presence).
        label = tabs.get_tab("tab-downloads").label_text
        assert "Downloads" in label and "1/3" in label and "⬇" in label

        idle = WorkerStateSnapshot(config=WorkerConfigSummary(dreamer_name="T", worker_version="0.0.0"))
        idle.downloads = DownloadStatusSnapshot(phase=DownloadPhase.IDLE)
        supervisor.latest_snapshot = idle
        app._tick()
        await pilot.pause()
        assert tabs.get_tab("tab-downloads").label_text == "Downloads"


async def test_saved_setup_is_recorded_as_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A save from Getting started marks setup done, so the worker is never sent back to it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bridgeData.yaml").write_text("api_key: real-key\ndreamer_name: MyWorker\n", encoding="utf-8")
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    supervisor = WorkerSupervisor(WorkerLaunchOptions(worker_name="FocusTest"), mode=WorkerProcessMode.FAKE)
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert store.load().setup_complete is False
        app._on_getting_started_closed(True, demo=True)
        assert store.load().setup_complete is False
        monkeypatch.setattr(supervisor, "_mode", WorkerProcessMode.REAL)
        app._on_getting_started_closed(True)
        await pilot.pause()
        assert store.load().setup_complete is True
        editor = app.query_one(ConfigEditorView)
        assert editor.query_one("#cfg-dreamer_name", Input).value == "MyWorker"
        key = editor.query_one("#cfg-api_key", Input)
        assert not key.disabled and key.value == "real-key"


async def test_tick_clears_optimistic_maintenance_after_successful_pop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful job pop is authoritative evidence that optimistic maintenance is no longer active."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    supervisor = FakeSupervisor(alive=True)
    requested_at = time.time() - 30.0
    supervisor.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="T", worker_version="0.0.0"),
        timestamp=time.time(),
        seconds_since_last_pop_per_workload={WorkloadKind.IMAGE_GENERATION: 5.0},
    )
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)
    app._intended_server_maintenance = {WorkloadKind.IMAGE_GENERATION: True}
    app._server_maintenance_intent_at = {WorkloadKind.IMAGE_GENERATION: requested_at}

    captured: list[bool] = []

    def _recording_derive(snapshot: object, status: object, age: float | None, **kwargs: object) -> object:
        captured.append(bool(kwargs.get("optimistic_server_maintenance")))
        return derive(snapshot, status, age, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("horde_worker_regen.tui.app.derive", _recording_derive)

    async with app.run_test(size=(120, 40)):
        app._tick()

    assert app._intended_server_maintenance == {}
    assert app._server_maintenance_intent_at == {}
    assert captured[-1] is False


def _overview_app(tmp_path: Path) -> tuple[HordeWorkerTUI, AppStateStore, FakeSupervisor]:
    """Build a TUI over a fake, already-running worker with a minimal snapshot for overview tests."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    # These assert the operator Overview's layout, which is the Advanced presentation of this
    # destination; Simple shows its own plain-language home there instead.
    store.set_experience_level(ExperienceLevel.ADVANCED)
    supervisor = FakeSupervisor(alive=True)
    supervisor.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="Layout", worker_version="0.0.0"),
    )
    app = HordeWorkerTUI(supervisor, config_path=Path("bridgeData.yaml"), app_state_store=store)
    return app, store, supervisor


async def test_overview_hide_persists_masks_and_reveal_toggles(tmp_path: Path) -> None:
    """Hiding an element persists and masks its node; the reveal toggle un-suppresses it, then re-hides."""
    app, store, _ = _overview_app(tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        await pilot.pause()
        trends = app.query_one(OverviewView).query_one("#overview-trends", Static)
        assert trends.display is True

        app._on_overview_layout_chosen(frozenset({"trends"}))
        await pilot.pause()
        assert store.load().overview_hidden_elements == ["trends"]
        assert trends.display is False

        app.action_toggle_hidden_reveal()  # 'h': reveal
        await pilot.pause()
        assert trends.display is True

        app.action_toggle_hidden_reveal()  # 'h' again: re-hide
        await pilot.pause()
        assert trends.display is False


async def test_customize_modal_saves_selection(tmp_path: Path) -> None:
    """The 'c' modal opens, a toggled element is persisted on escape (save), and the node is masked."""
    from textual.widgets import Checkbox

    from horde_worker_regen.tui.widgets.overview_layout import OverviewLayoutModal

    app, store, _ = _overview_app(tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        await pilot.pause()

        app.action_customize_overview()
        await pilot.pause()
        assert isinstance(app.screen, OverviewLayoutModal)
        app.screen.query_one("#layout-cb-health", Checkbox).value = True
        await pilot.pause()
        await pilot.press("escape")  # save & close
        await pilot.pause()

        assert store.load().overview_hidden_elements == ["health"]
        assert app.query_one(OverviewView).query_one("#overview-health", Static).display is False


@pytest.mark.parametrize(
    ("width", "expect_cols2", "expect_cols3"),
    [(55, False, False), (80, False, False), (120, True, False), (200, True, True)],
)
async def test_overview_column_classes_track_width(
    tmp_path: Path, width: int, expect_cols2: bool, expect_cols3: bool
) -> None:
    """The overview stamps -cols-2/-cols-3 from its width, so narrow stays single-column and wide spreads."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(width, 40)) as pilot:
        app._tick()
        await pilot.pause()
        overview = app.query_one(OverviewView)
        assert overview.has_class("-cols-2") is expect_cols2
        assert overview.has_class("-cols-3") is expect_cols3


@pytest.mark.parametrize(
    ("width", "expected_class"),
    [(55, "-phone"), (80, "-narrow"), (120, "-normal"), (200, "-wide")],
)
async def test_screen_carries_one_width_band_class(tmp_path: Path, width: int, expected_class: str) -> None:
    """Textual stamps exactly one width band, so the phone band replaces (not joins) the narrow one."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(width, 40)) as pilot:
        app._tick()
        await pilot.pause()
        bands = {"-phone", "-narrow", "-normal", "-wide"} & set(app.screen.classes)
        assert bands == {expected_class}


async def test_phone_width_compacts_the_tab_strip_and_restores_it(tmp_path: Path) -> None:
    """Compact labels limit phone overflow while leaving a scrollable sliver as a swipe affordance."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(44, 40)) as pilot:
        app._tick()
        await pilot.pause()
        tabs = app.query_one("#main-tabs", TabbedContent)
        assert tabs.get_tab("tab-benchmark").label_text == "Bmk"
        # The compact strip has to fit the width a phone browser is served at, including the two cells
        # of padding Textual gives every tab.
        strip_width = sum(len(label) + 2 for label in _COMPACT_TAB_LABELS.values())
        minimum_phone_columns = int(320 / (12 * 0.6))
        assert strip_width > minimum_phone_columns
        assert strip_width - minimum_phone_columns <= 8
        strip = tabs.query_one(Tabs)
        scrolling_strip = strip.query_one("#tabs-scroll")
        assert scrolling_strip.virtual_size.width > scrolling_strip.size.width

        await pilot.press("alt+ctrl+right")
        await pilot.pause()
        assert tabs.active == "tab-stats"
        await pilot.press("alt+ctrl+left")
        await pilot.pause()
        assert tabs.active == "tab-overview"

        tabs.active = "tab-config"
        await pilot.pause()
        subtabs = app.query_one("#config-subtabs", TabbedContent)
        original_subtab = subtabs.active
        await pilot.press("alt+ctrl+shift+right")
        await pilot.pause()
        assert subtabs.active != original_subtab

        await pilot.resize_terminal(120, 40)
        await pilot.pause()
        assert tabs.get_tab("tab-benchmark").label_text == "Benchmark"


async def test_phone_dock_command_hides_and_restores_main_tabs(tmp_path: Path) -> None:
    """The browser dock's private key reclaims the tab strip without changing the active destination."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(44, 40)) as pilot:
        app._tick()
        await pilot.pause()
        tabs = app.query_one("#main-tabs", TabbedContent)
        strip = tabs.query_one(Tabs)
        tabs.active = "tab-stats"

        await pilot.press("alt+ctrl+shift+up")
        await pilot.pause()
        assert strip.display is False
        assert tabs.active == "tab-stats"

        await pilot.press("alt+ctrl+shift+up")
        await pilot.pause()
        assert strip.display is True
        assert tabs.active == "tab-stats"

        await pilot.press("alt+ctrl+shift+down")
        await pilot.pause()
        assert isinstance(app.screen, CommandPalette)


async def test_phone_config_scrolls_its_preamble_away_with_the_fields(tmp_path: Path) -> None:
    """Config actions and summaries must not remain pinned above the phone's only field scroller."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(55, 40)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-config"
        await pilot.pause()
        config = app.query_one(ConfigEditorView)

        assert str(config.styles.overflow_y) == "auto"
        assert config.virtual_size.height > config.size.height
        config.scroll_end(animate=False)
        await pilot.pause()
        assert config.scroll_y > 0


async def test_phone_toolbars_keep_every_control_inside_the_viewport(tmp_path: Path) -> None:
    """Desktop-width action rows reflow instead of leaving their later controls untappable off-screen."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(44, 40)) as pilot:
        tabs = app.query_one("#main-tabs", TabbedContent)
        toolbar_tabs = {
            "tab-control": "#control-actions",
            "tab-downloads": "#downloads-controls",
            "tab-logs": "#log-controls",
            "tab-diagnostics": "#diag-controls",
            "tab-benchmark": "#benchmark-actions",
        }
        for tab_id, toolbar_id in toolbar_tabs.items():
            tabs.active = tab_id
            await pilot.pause()
            toolbar = app.query_one(toolbar_id)
            assert toolbar.size.height <= 16
            for child in toolbar.children:
                if child.display:
                    assert child.region.x >= toolbar.content_region.x, (toolbar_id, child.id)
                    assert child.region.right <= toolbar.content_region.right, (toolbar_id, child.id)


async def test_phone_resize_reveals_the_focused_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A keyboard-height resize asks Textual to expose the focused control in the reduced viewport."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(55, 40)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-config"
        await pilot.pause()
        field = app.query_one("#cfg-dreamer_name", Input)
        field.focus()
        calls: list[bool] = []
        monkeypatch.setattr(field, "scroll_visible", lambda *, animate, top: calls.append(animate or not top))

        await pilot.resize_terminal(55, 20)
        await pilot.pause()

        assert calls == [False]


async def test_phone_reclaims_header_chrome(tmp_path: Path) -> None:
    """Every phone viewport hides redundant title and terminal shortcut chrome."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(55, 40)) as pilot:
        app._tick()
        await pilot.pause()

        assert app.screen.has_class("-phone")
        assert app.query_one("Header").display is False
        assert app.query_one("#footer-bar").display is False


async def test_phone_overview_scrolls_hero_away_with_the_page(tmp_path: Path) -> None:
    """The hero is ordinary phone content, not a sticky block above an undersized nested scroller."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(44, 24)) as pilot:
        app._tick()
        await pilot.pause()
        overview = app.query_one(OverviewView)
        body = overview.query_one("#overview-body")

        assert str(overview.styles.overflow_y) == "auto"
        assert str(body.styles.overflow_y) == "hidden"
        assert overview.virtual_size.height > overview.size.height
        overview.scroll_end(animate=False)
        await pilot.pause()
        assert overview.scroll_y > 0


async def test_credentials_are_withheld_only_from_a_network_exposed_session(tmp_path: Path) -> None:
    """A dashboard served off loopback hides the API key field; a loopback one still offers it."""
    for remote_exposed, expect_visible in ((False, True), (True, False)):
        app, _, _ = _overview_app(tmp_path)
        app._remote_exposed = remote_exposed
        async with app.run_test(size=(120, 40)) as pilot:
            app._tick()
            await pilot.pause()
            assert app.screen.has_class(REMOTE_EXPOSED_CLASS) is remote_exposed
            api_key_field = app.query_one("#cfg-api_key", Input).parent
            assert api_key_field is not None
            assert api_key_field.parent is not None
            # The group includes the tag. The withheld state is the whole field group vanishing.
            assert api_key_field.parent.has_class("field-secret")
            assert api_key_field.parent.display is expect_visible


async def test_a_withheld_credential_keeps_its_value_for_the_next_save(tmp_path: Path) -> None:
    """Withholding is presentational: the loaded key stays in the widget, so a save cannot blank it."""
    config_path = tmp_path / "bridgeData.yaml"
    config_path.write_text("api_key: super-secret-key\n", encoding="utf-8")
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    store.set_experience_level(ExperienceLevel.ADVANCED)
    app = HordeWorkerTUI(
        FakeSupervisor(alive=True, mode=WorkerProcessMode.REAL),
        config_path=config_path,
        app_state_store=store,
        remote_exposed=True,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.query_one("#cfg-api_key", Input).value == "super-secret-key"


async def test_trends_panel_gets_a_wide_band_when_multicolumn(tmp_path: Path) -> None:
    """Regression: Trends spans the full grid width (not a squeezed fractional column) on a wide terminal."""
    app, _, _ = _overview_app(tmp_path)
    async with app.run_test(size=(200, 45)) as pilot:
        app._tick()
        await pilot.pause()
        overview = app.query_one(OverviewView)
        assert overview.has_class("-cols-3")
        trends = overview.query_one("#overview-trends", Static)
        health = overview.query_one("#overview-health", Static)
        # Trends must be far wider than the fractional core column Health sits in: it has a ~48-char
        # sparkline and would scrunch if squeezed into a 1/3 slot.
        assert trends.size.width > health.size.width


async def test_the_maintenance_key_opens_a_per_worker_modal_for_two_roles(tmp_path: Path) -> None:
    """A dreamer plus scribe host has two workers on the horde; the modal offers one press per worker."""
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.set_auto_start_worker(True)
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    fake = FakeSupervisor(alive=True)
    config = WorkerConfigSummary(dreamer_name="Dreamer", worker_version="0.0.0", scribe=True, scribe_name="Scribe")
    fake.latest_snapshot = WorkerStateSnapshot(
        config=config,
        timestamp=time.time(),
        worker_details_maintenance=True,
        worker_details_by_workload={
            WorkloadKind.IMAGE_GENERATION: HordeWorkerDetailsSnapshot(worker_name="Dreamer", registered=True),
            WorkloadKind.TEXT_GENERATION: HordeWorkerDetailsSnapshot(
                worker_name="Scribe", registered=True, maintenance=True
            ),
        },
    )
    app = HordeWorkerTUI(fake, config_path=Path("bridgeData.yaml"), app_state_store=store)

    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        await pilot.pause()

        app.action_toggle_server_maintenance()
        await pilot.pause()

        assert isinstance(app.screen, ServerMaintenanceModal)
        scribe_button = app.screen.query_one("#maintenance-text_generation", Button)
        assert str(scribe_button.label) == "Take out of maintenance"
        scribe_button.press()
        await pilot.pause()

        assert not isinstance(app.screen, ServerMaintenanceModal)
        assert fake.server_maintenance == [False]
        assert fake.server_maintenance_workloads == [(WorkloadKind.TEXT_GENERATION,)]
        assert app._intended_server_maintenance == {WorkloadKind.TEXT_GENERATION: False}


async def test_environment_settings_block_file_actions(tmp_path: Path) -> None:
    """Even a queued benchmark restore cannot write a file the worker is ignoring."""
    from horde_worker_regen.app_state import KnownGoodSettings, KnownGoodSource
    from horde_worker_regen.tui.widgets.benchmark import BenchmarkView

    path = tmp_path / "bridgeData.yaml"
    path.write_text("api_key: private-key\nqueue_size: 1\n", encoding="utf-8")
    original = path.read_bytes()
    store = AppStateStore(tmp_path / "state.json")
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    store.record_known_good(
        KnownGoodSettings(
            config_digest="test",
            config_snapshot={"queue_size": 2},
            validated_at=1,
            worker_version="test",
            source=KnownGoodSource.BENCHMARK,
        )
    )
    supervisor = FakeSupervisor(mode=WorkerProcessMode.REAL, alive=True)
    app = HordeWorkerTUI(supervisor, config_path=path, app_state_store=store, load_config_from_env_vars=True)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        editor = app.query_one(ConfigEditorView)
        assert editor.query_one("#cfg-api_key", Input).value != "private-key"
        assert not editor._save()
        assert not app._setup_allowed(demo=False)
        app.on_benchmark_view_restore_known_good_requested(BenchmarkView.RestoreKnownGoodRequested())
        assert path.read_bytes() == original
        assert not supervisor.requests


async def test_late_local_attachment_configures_catalog_and_preserves_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late host status must precede catalog warmup and preserve a prior session's draft."""
    from horde_worker_regen.tui.widgets.config_tools import EditorPreferences

    monkeypatch.setattr(AttachedWorkerSupervisor, "_read_loop", lambda self: None)
    monkeypatch.setattr(AttachedWorkerSupervisor, "connected", property(lambda self: True))
    monkeypatch.setattr(AttachedWorkerSupervisor, "_identify_local_process", lambda self, message: (1, 1.0))
    for key in (
        "AIWORKER_CACHE_HOME",
        "HORDELIB_BETA_MODELS_API_KEY",
        "HORDELIB_BETA_MODEL_CATEGORIES",
        "HORDE_MODEL_REFERENCE_PRIMARY_API_URL",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    path = tmp_path / "bridgeData.yaml"
    path.write_text(
        "dreamer_name: Local\napi_key: test-key\ncache_home: test-volume\nqueue_size: 1\n", encoding="utf-8"
    )
    prefs = EditorPreferences(path)
    prefs.save_draft({"queue_size": 2}, {"queue_size": 1})
    original = prefs.draft.read_bytes()
    store = AppStateStore(tmp_path / "state.json")
    store.set_setup_complete(True)
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    supervisor = AttachedWorkerSupervisor(("127.0.0.1", 0))
    app = HordeWorkerTUI(supervisor, config_path=path, app_state_store=store)
    warmed: list[tuple[str | None, str | None]] = []

    def warm() -> None:
        warmed.append((os.getenv("AIWORKER_CACHE_HOME"), os.getenv("HORDELIB_BETA_MODELS_API_KEY")))

    monkeypatch.setattr(app, "_warm_model_catalog", warm)
    try:
        async with app.run_test(size=(100, 48)) as pilot:
            await pilot.pause()
            editor = app.query_one(ConfigEditorView)
            key_field = editor.query_one("#cfg-api_key", Input)
            assert key_field.disabled and key_field.value != "test-key"
            assert not warmed and "AIWORKER_CACHE_HOME" not in os.environ
            supervisor._apply_status(
                {
                    "status": "running",
                    "worker_running": True,
                    "mode": WorkerProcessMode.REAL.value,
                    "editable_config_path": str(path),
                    "protocol_version": SUPERVISOR_PROTOCOL_VERSION,
                }
            )
            app._tick()
            await pilot.pause()
            app._tick()
            assert warmed == [("test-volume", "test-key")]
            assert not key_field.disabled and key_field.value == "test-key"
            assert editor.has_pending_changes() and editor._recovering
            assert "earlier draft" in str(editor.query_one("#config-status", Static).render())
            assert prefs.draft.read_bytes() == original
    finally:
        supervisor.close()
