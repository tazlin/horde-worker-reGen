"""Behavioural cover for the progressive experience levels.

These assert the properties the design rests on: navigation keeps its shape at every level, a changed
default is announced rather than applied silently, settings a level does not show survive a save, and
the liveness indicator draws only on signals a wedged worker cannot produce.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import yaml
from textual.app import App, ComposeResult
from textual.widgets import Button, Collapsible, TabbedContent, TabPane

from horde_worker_regen.app_state import (
    APP_STATE_SCHEMA_VERSION,
    AppStateStore,
    DisplayDensity,
    ExperienceLevel,
    OnboardingChoice,
    OverviewViewMode,
    WorkerAppState,
)
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    TEXT_BACKEND_PROCESS_ID,
    CurrentDownloadStatus,
    DownloadPhase,
    DownloadStatusSnapshot,
    ProcessSnapshot,
    RecentJobRecord,
    StatsHistoryBackfill,
    StatsSample,
    TextBackendDetail,
    WorkerConfigSummary,
    WorkerEvent,
    WorkerEventKind,
    WorkerEventPayload,
    WorkerStateSnapshot,
    WorkLedgerEntry,
    WorkLedgerProgressUnit,
    WorkLedgerStage,
)
from horde_worker_regen.process_management.scheduling.workload_flow import WorkloadKind
from horde_worker_regen.tui.app import HordeWorkerTUI
from horde_worker_regen.tui.config_form import CONFIG_FIELDS
from horde_worker_regen.tui.health import (
    TEXT_BACKEND_CHECK_NAME,
    TEXT_GENERATION_CHECK_NAME,
    HealthCheck,
    HealthReport,
    HealthStatus,
    WorkerPhase,
)
from horde_worker_regen.tui.widgets.config_editor import ConfigEditorView, _subtab_id
from horde_worker_regen.tui.widgets.experience import ExperienceIntroductionModal
from horde_worker_regen.tui.widgets.simple import (
    LivenessIndicator,
    SimpleActivityView,
    SimpleHomeView,
    SimpleModelStatusView,
    TabPrimer,
    _identity_words,
    _offer_words,
    _posture_words,
    _text_posture_words,
    _text_request_progress,
    job_progress_fraction,
)
from horde_worker_regen.tui.widgets.stats import StatsView
from tests.tui._fake_supervisor import FakeSupervisor

ALL_TABS = [
    "tab-overview",
    "tab-stats",
    "tab-control",
    "tab-gpus",
    "tab-live",
    "tab-downloads",
    "tab-logs",
    "tab-config",
    "tab-insights",
    "tab-diagnostics",
    "tab-benchmark",
]


def _make_app(tmp_path: Path, *, level: ExperienceLevel | None = None) -> tuple[FakeSupervisor, HordeWorkerTUI]:
    """Build a TUI over a fake worker, optionally pinned to an experience level."""
    config_path = tmp_path / "bridgeData.yaml"
    config_path.write_text("api_key: test\ndreamer_name: TestWorker\n", encoding="utf-8")
    store = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    store.record_onboarding_choice(OnboardingChoice.DECLINED)
    store.set_auto_start_worker(True)
    if level is not None:
        store.set_experience_level(level)
    fake = FakeSupervisor()
    return fake, HordeWorkerTUI(fake, config_path=config_path, app_state_store=store)


def _screen_text(app: HordeWorkerTUI) -> str:
    """Return the whole composited screen as plain text, as the terminal would show it."""
    strips = app.screen._compositor.render_strips()
    return "\n".join("".join(segment.text for segment in strip) for strip in strips)


def _rendered_row(app: HordeWorkerTUI, *, row: int) -> str:
    """Return one row of the composited screen as plain text, as the terminal would show it."""
    strips = app.screen._compositor.render_strips()
    return "".join(segment.text for segment in strips[row]).rstrip()


class _Process:
    """A stand-in carrying only the progress fields the Simple helpers read."""

    def __init__(
        self,
        steps: int = 0,
        percent: int | None = None,
        current: int | None = None,
        total: int | None = None,
        heartbeat: float = 0.0,
        is_external: bool = False,
    ) -> None:
        """Store the reported progress counters."""
        self.heartbeats_inference_steps = steps
        self.last_heartbeat_percent_complete = percent
        self.last_current_step = current
        self.last_total_steps = total
        self.last_heartbeat_timestamp = heartbeat
        # The Simple helpers read only the worker's own children here; a supervised external program is
        # skipped, so the stand-in includes the discriminator that says which it is.
        self.is_external = is_external


class _Snapshot:
    """A stand-in carrying only the fields the liveness indicator reads.

    ``heartbeat`` is the child's last heartbeat of any kind and ``steps`` its sampling counter. The
    worker advances the two independently, and :class:`LivenessIndicator` reads both. A text generation
    has no child at all, so its progress rides the work ledger and is counted from there.
    """

    def __init__(
        self,
        *,
        steps: int,
        timestamp: float,
        jobs_in_progress: int,
        heartbeat: float = 0.0,
        text_jobs_in_flight: int = 0,
        text_progress: int | None = None,
    ) -> None:
        """Store one frame of worker state."""
        self.processes = [_Process(steps, heartbeat=heartbeat)]
        self.timestamp = timestamp
        self.jobs_in_progress = jobs_in_progress
        self.text_jobs_in_flight = text_jobs_in_flight
        self.work_ledger = (
            []
            if text_progress is None
            else [
                WorkLedgerEntry(
                    job_id="text-1",
                    stage=WorkLedgerStage.INFERENCE,
                    workload=WorkloadKind.TEXT_GENERATION,
                    progress_current=text_progress,
                    progress_unit=WorkLedgerProgressUnit.CHUNKS,
                ),
            ]
        )


@pytest.mark.slow
@pytest.mark.parametrize("level", list(ExperienceLevel))
async def test_every_destination_exists_at_every_level(tmp_path: Path, level: ExperienceLevel) -> None:
    """No level hides, merges, or reorders a destination; the level changes depth in place."""
    _fake, app = _make_app(tmp_path, level=level)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._commit_experience_level(level)
        await pilot.pause()
        tabs = app.query_one("#main-tabs", TabbedContent)

        present = [pane.id for pane in tabs.query("TabPane") if (pane.id or "").startswith("tab-")]
        assert present == ALL_TABS

        # Present is not enough: a hidden tab is unreachable even though its pane still exists.
        for tab_id in ALL_TABS:
            assert tabs.get_tab(tab_id).display, f"{tab_id} is not reachable at {level}"

        # Every destination can actually be activated.
        for tab_id in ALL_TABS:
            tabs.active = tab_id
            await pilot.pause()
            assert tabs.active == tab_id

        # Both directions are asserted: the palette offers every destination and invents none. A
        # one-way check would pass while a newly composed tab went unreachable by name.
        assert [tab_id for _label, tab_id in app.destinations()] == ALL_TABS


@pytest.mark.slow
async def test_density_mode_does_not_reveal_what_the_level_withholds(tmp_path: Path) -> None:
    """The density mode and the experience level constrain the same sub-tabs and must not fight.

    Written independently, the two settings fight: whichever runs last wins, so cycling the view mode in
    Simple re-shows every tuning page that level withholds, and choosing a level while thin undoes thin.
    A single arbiter reading both inputs makes the order irrelevant.
    """
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        editor = app.query_one(ConfigEditorView)
        subtabs = editor.query_one("#config-subtabs", TabbedContent)
        withheld = _subtab_id("Throughput")

        assert not subtabs.get_tab(withheld).display

        for _ in range(len(OverviewViewMode)):
            app.action_cycle_view_mode()
            await pilot.pause()
            assert not subtabs.get_tab(withheld).display, "cycling density must not reveal a withheld page"

        app._commit_experience_level(ExperienceLevel.ADVANCED)
        await pilot.pause()
        assert subtabs.get_tab(withheld).display


@pytest.mark.slow
async def test_simple_withholds_only_shortcuts_whose_subject_is_hidden(tmp_path: Path) -> None:
    """Simple must not offer a key that acts on an operator view it does not display.

    Customising the Overview, revealing elements hidden from it, and cycling its density all address a
    widget Simple replaces. Advertising them promises a control that would appear to do nothing. Every
    other shortcut, and every destination, stays available.
    """
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        simple_actions = {action for _keys, _description, action in app.keyboard_actions()}
        assert not (simple_actions & app._OPERATOR_VIEW_ACTIONS)
        assert "start_stop_worker" in simple_actions, "the primary action must survive"

        app._commit_experience_level(ExperienceLevel.ADVANCED)
        await pilot.pause()
        advanced_actions = {action for _keys, _description, action in app.keyboard_actions()}
        assert advanced_actions >= app._OPERATOR_VIEW_ACTIONS


@pytest.mark.slow
async def test_simple_and_operator_views_swap_without_both_showing(tmp_path: Path) -> None:
    """Each shared destination shows exactly one of its two presentations, never both or neither."""
    from horde_worker_regen.tui.widgets.downloads import DownloadsView
    from horde_worker_regen.tui.widgets.live_view import LiveView
    from horde_worker_regen.tui.widgets.overview import OverviewView

    _fake, app = _make_app(tmp_path)
    pairs = [(SimpleHomeView, OverviewView), (SimpleActivityView, LiveView), (SimpleModelStatusView, DownloadsView)]
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for level in ExperienceLevel:
            app._commit_experience_level(level)
            await pilot.pause()
            simple = level is ExperienceLevel.SIMPLE
            for simple_view, operator_view in pairs:
                assert app.query_one(simple_view).display is simple
                assert app.query_one(operator_view).display is not simple


@pytest.mark.slow
async def test_pre_level_state_is_offered_the_choice_exactly_once(tmp_path: Path) -> None:
    """An installation predating the levels is told the default changed, and only the first time."""
    state_path = tmp_path / ".horde_worker_regen" / "state.json"
    state_path.parent.mkdir(parents=True)
    # A genuine v1 file: no experience keys, and accumulated state worth preserving.
    state_path.write_text(
        json.dumps({"schema_version": 1, "auto_start_worker": True, "setup_complete": True}),
        encoding="utf-8",
    )
    config_path = tmp_path / "bridgeData.yaml"
    config_path.write_text("api_key: test\ndreamer_name: TestWorker\n", encoding="utf-8")

    store = AppStateStore(state_path)
    assert store.load().needs_experience_introduction is True

    app = HordeWorkerTUI(FakeSupervisor(), config_path=config_path, app_state_store=store)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert isinstance(app.screen, ExperienceIntroductionModal)
        app.screen.dismiss(ExperienceLevel.ADVANCED)
        await pilot.pause()

    reloaded = store.load()
    assert reloaded.experience_level is ExperienceLevel.ADVANCED
    assert reloaded.needs_experience_introduction is False
    assert reloaded.auto_start_worker is True, "answering the notice must not discard accumulated state"

    # A second launch must not ask again.
    app2 = HordeWorkerTUI(FakeSupervisor(), config_path=config_path, app_state_store=store)
    async with app2.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert not isinstance(app2.screen, ExperienceIntroductionModal)


def test_fresh_install_is_not_offered_the_upgrade_notice(tmp_path: Path) -> None:
    """A new contributor has no prior experience to be surprised by, so nothing is announced."""
    store = AppStateStore(tmp_path / "state.json")
    assert store.load().needs_experience_introduction is False
    assert store.load().experience_level is ExperienceLevel.SIMPLE


def test_loading_an_old_state_preserves_it_and_stamps_the_version(tmp_path: Path) -> None:
    """Bumping the schema must not discard accumulated state."""
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "auto_start_worker": True,
                "overview_trend_window": "60m",
                "overview_hidden_elements": ["a", "b"],
                "worker_version_last_ran": "17.0.0",
                "detailed_info": True,
            },
        ),
        encoding="utf-8",
    )
    state = AppStateStore(path).load()
    assert state.auto_start_worker is True
    assert state.overview_trend_window.value == "60m"
    assert state.overview_hidden_elements == ["a", "b"]
    assert state.worker_version_last_ran == "17.0.0"
    assert state.overview_view_mode.value == "details", "the pre-existing detailed_info migration still applies"
    assert state.schema_version == APP_STATE_SCHEMA_VERSION


def test_unknown_theme_falls_back_rather_than_failing_the_load(tmp_path: Path) -> None:
    """A theme this build cannot restore must not block startup."""
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"schema_version": 2, "theme_name": "not-a-real-theme"}), encoding="utf-8")
    assert AppStateStore(path).load().theme_name == "horde-dark"

    store = AppStateStore(tmp_path / "other.json")
    store.set_theme_name("not-a-real-theme")
    assert store.load().theme_name == "horde-dark"
    store.set_theme_name("horde-light")
    assert store.load().theme_name == "horde-light"


@pytest.mark.slow
async def test_settings_withheld_in_simple_survive_a_save(tmp_path: Path) -> None:
    """A field the current level does not show must still be written back, not dropped."""
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    config_path = tmp_path / "bridgeData.yaml"
    data = yaml.safe_load(config_path.read_text()) or {}
    data["max_threads"] = 2
    data["queue_size"] = 3
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.query_one("#main-tabs", TabbedContent).active = "tab-config"
        await pilot.pause()
        editor = app.query_one(ConfigEditorView)
        assert editor._save() is True
        await pilot.pause()

    after = yaml.safe_load(config_path.read_text()) or {}
    assert after["max_threads"] == 2
    assert after["queue_size"] == 3
    assert after["api_key"] == "test"


@pytest.mark.slow
async def test_simple_config_always_offers_the_way_back(tmp_path: Path) -> None:
    """The Dashboard page is never withheld, so the level can always be changed from the editor."""
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.query_one("#main-tabs", TabbedContent).active = "tab-config"
        await pilot.pause()
        subtabs = app.query_one(ConfigEditorView).query_one("#config-subtabs", TabbedContent)
        assert subtabs.get_tab("cfgtab-dashboard").display

        offered = [p.id for p in subtabs.query("TabPane") if subtabs.get_tab(p.id).display]
        assert "cfgtab-advanced" not in offered
        assert "cfgtab-per-gpu" not in offered

        app._commit_experience_level(ExperienceLevel.ADVANCED)
        await pilot.pause()
        offered_advanced = [p.id for p in subtabs.query("TabPane") if subtabs.get_tab(p.id).display]
        assert "cfgtab-advanced" in offered_advanced
        assert "cfgtab-per-gpu" in offered_advanced


@pytest.mark.slow
async def test_every_shortcut_is_discoverable_though_the_footer_truncates(tmp_path: Path) -> None:
    """The footer shows only what fits, so the palette and help must include the complete set."""
    _fake, app = _make_app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        actions = app.keyboard_actions()
        assert actions, "there are bindings to discover"

        titles = [command.title for command in app.get_system_commands(app.screen)]
        for _keys, description, _action in actions:
            assert any(title.startswith(description) for title in titles), f"{description} missing from the palette"
        for label, _tab_id in app.destinations():
            assert f"Go to {label}" in titles

        # The shortcut is shown alongside the command, so the palette teaches the key.
        assert any("(f3)" in title for title in titles)

        # Exactly one command-palette key: Textual pins its own, so declaring another duplicates it.
        assert sum(1 for _k, _d, action in actions if action == "command_palette") == 0


def test_liveness_freezes_when_the_worker_wedges() -> None:
    """A wedged worker must not be able to satisfy the indicator meant to expose it.

    Both signals a healthy supervisor produces are supplied here: the snapshot timestamp advances every
    frame, and the dashboard's render loop is running. Only the child is dead. An indicator driven by
    either signal would keep animating over it.
    """
    indicator = LivenessIndicator()
    markers = []
    for tick in range(60):
        snapshot = _Snapshot(steps=100, timestamp=1000.0 + tick, jobs_in_progress=1, heartbeat=900.0)
        indicator.update(snapshot, is_alive=True)
        markers.append(str(indicator.marker(snapshot, is_alive=True)))

    assert len(set(markers)) == 1, "the indicator must not animate while the child reports nothing"


def test_liveness_does_not_read_a_model_load_as_a_wedge() -> None:
    """A busy non-sampling stage is not a stall, and must keep animating.

    The worker resets ``heartbeats_inference_steps`` to zero on every heartbeat that is not a sampling
    step, so it is pinned at zero for the whole of a model load or a post-processing pass, and those
    routinely run for tens of seconds. An indicator watching only that counter freezes during ordinary
    healthy operation, and any stall verdict built on it reports a fault to a contributor whose worker
    is working.
    """
    indicator = LivenessIndicator()
    markers = []
    for tick in range(30):
        snapshot = _Snapshot(steps=0, timestamp=1000.0 + tick, jobs_in_progress=1, heartbeat=1000.0 + tick)
        indicator.update(snapshot, is_alive=True)
        markers.append(str(indicator.marker(snapshot, is_alive=True)))

    assert len(set(markers)) > 1, "a heartbeating child mid-load must still read as working"


def test_liveness_advances_only_on_real_inference_progress() -> None:
    """The indicator advances when the worker's own step counter advances."""
    indicator = LivenessIndicator()
    markers = []
    for tick in range(6):
        snapshot = _Snapshot(steps=100 + tick * 7, timestamp=1000.0 + tick, jobs_in_progress=1)
        indicator.update(snapshot, is_alive=True)
        markers.append(str(indicator.marker(snapshot, is_alive=True)))

    assert len(set(markers)) > 1


def test_liveness_defers_to_the_health_report_for_the_alarm() -> None:
    """The glyph escalates on the health report's verdict, which this class takes rather than forms."""
    indicator = LivenessIndicator()
    snapshot = _Snapshot(steps=100, timestamp=1000.0, jobs_in_progress=1, heartbeat=1000.0)
    indicator.update(snapshot, is_alive=True)

    assert str(indicator.marker(snapshot, is_alive=True, concerning=False)) != "!"
    assert str(indicator.marker(snapshot, is_alive=True, concerning=True)) == "!"


def test_liveness_shows_an_idle_worker_as_alive() -> None:
    """With no work in hand the step counter is legitimately static, which is not a stall."""
    indicator = LivenessIndicator()
    markers = []
    for tick in range(6):
        snapshot = _Snapshot(steps=100, timestamp=2000.0 + tick, jobs_in_progress=0)
        indicator.update(snapshot, is_alive=True)
        markers.append(str(indicator.marker(snapshot, is_alive=True)))

    assert len(set(markers)) > 1, "a responsive idle worker must still breathe"
    assert len(set(markers)) > 1, "an idle but responsive worker still reads as alive"


def test_liveness_is_inert_when_the_worker_is_not_running() -> None:
    """A stopped worker reads as stopped rather than as a fault."""
    indicator = LivenessIndicator()
    for _ in range(50):
        indicator.update(None, is_alive=False)
    assert str(indicator.marker(None, is_alive=False)) == "○"


def test_progress_is_reported_not_invented() -> None:
    """Progress comes from the worker; an unreported job is indeterminate rather than guessed."""
    assert job_progress_fraction(_Process(percent=50)) == pytest.approx(0.5)
    assert job_progress_fraction(_Process(current=5, total=20)) == pytest.approx(0.25)
    assert job_progress_fraction(_Process(percent=90, current=1, total=20)) == pytest.approx(0.9)
    assert job_progress_fraction(_Process()) is None
    assert job_progress_fraction(_Process(current=5, total=0)) is None


@pytest.mark.slow
async def test_simple_renders_at_the_eighty_by_twentyfour_floor(tmp_path: Path) -> None:
    """The smallest supported terminal must render Simple without the body scrolling sideways."""
    fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._tick()
        await pilot.pause()
        home = app.query_one(SimpleHomeView)
        assert home.display is True
        assert home.region.width <= 80
        # The level stays legible in the footer rather than costing a content row, and both gateways
        # into the complete shortcut lists survive the footer's truncation at this width.
        footer_row = _rendered_row(app, row=23)
        assert "Simple" in footer_row
        assert "? Help" in footer_row
        assert "palette" in footer_row


@pytest.mark.slow
async def test_density_and_theme_round_trip(tmp_path: Path) -> None:
    """Density and theme are applied and persisted."""
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.ADVANCED)
    store = app._app_state_store
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.set_display_density(DisplayDensity.COMPACT)
        await pilot.pause()
        assert app.screen.has_class("density-compact")
        app.set_theme_name("horde-light")
        await pilot.pause()
        assert app.theme == "horde-light"

    assert store.load().display_density is DisplayDensity.COMPACT
    assert store.load().theme_name == "horde-light"


def test_state_defaults_keep_simple_for_new_installs() -> None:
    """The shipped default is Simple, with no notice owed."""
    state = WorkerAppState()
    assert state.experience_level is ExperienceLevel.SIMPLE
    assert state.needs_experience_introduction is False
    assert state.display_density is DisplayDensity.COMFORTABLE


@pytest.mark.slow
@pytest.mark.parametrize(
    ("level", "expect_visible"),
    [(ExperienceLevel.ADVANCED, False), (ExperienceLevel.DEVELOPER, True)],
)
async def test_developer_shows_the_safety_levers_advanced_does_not(
    tmp_path: Path,
    level: ExperienceLevel,
    expect_visible: bool,
) -> None:
    """Developer earns its warning by showing the internal safety levers Advanced holds back.

    The tier covers the fuses, floors and breakers that protect the worker from itself: hung-process
    timeouts, the VRAM and RAM budget, the fault breakers. Set carelessly they either remove a protection
    silently or fire on healthy work, which is a different hazard from a setting that trades throughput.
    Without a populated tier the two levels render identically and the Developer warning promises
    nothing.
    """
    dangerous_keys = {field.key for field in CONFIG_FIELDS if field.risk_level == "dangerous"}
    assert dangerous_keys, "the tier has to be populated for the level to mean anything"

    _fake, app = _make_app(tmp_path, level=level)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._commit_experience_level(level)
        await pilot.pause()
        editor = app.query_one(ConfigEditorView)
        tagged = editor.query(".field-dangerous")
        assert len(tagged) >= len(dangerous_keys), "every dangerous field carries the gating class"
        for widget in tagged:
            assert widget.display is expect_visible, f"{widget} at {level}"


@pytest.mark.slow
async def test_a_fully_withheld_section_takes_its_heading_with_it(tmp_path: Path) -> None:
    """A section whose fields are all withheld must not leave a titled, empty block behind.

    The heading, rule and guidance are composed as siblings of the fields, so gating only the fields
    renders a labelled section with nothing under it.
    """
    from textual.widgets import Label

    _fake, app = _make_app(tmp_path, level=ExperienceLevel.ADVANCED)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        editor = app.query_one(ConfigEditorView)
        gated_headings = editor.query("Label.config-section.field-dangerous")
        assert gated_headings, "a section of entirely Developer-only fields tags its heading"
        assert not any(heading.display for heading in gated_headings)

        # An ungated heading is unaffected, so this gates by tier rather than hiding headings wholesale.
        plain_headings = [
            heading
            for heading in editor.query(Label)
            if heading.has_class("config-section") and not heading.has_class("field-dangerous")
        ]
        assert any(heading.display for heading in plain_headings)

        app._commit_experience_level(ExperienceLevel.DEVELOPER)
        await pilot.pause()
        assert all(heading.display for heading in gated_headings)


@pytest.mark.slow
async def test_every_technical_destination_is_explained(tmp_path: Path) -> None:
    """No destination that keeps its operator widget is left without a Simple framing.

    Overview, Live and Downloads swap in a bespoke Simple view instead, so they are the only tabs that
    need no primer. Anything else reaching Simple unframed is a page of operator vocabulary with nothing
    to orient a first-time contributor.
    """
    bespoke = {"tab-overview", "tab-live", "tab-downloads", "tab-config"}
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        tabs = app.query_one("#main-tabs", TabbedContent)
        for pane in tabs.query(TabPane):
            if not pane.id or not pane.id.startswith("tab-") or pane.id in bespoke:
                continue
            assert pane.query(TabPrimer), f"{pane.id} reaches Simple with no framing"


@pytest.mark.slow
async def test_the_activity_table_prices_each_request(tmp_path: Path) -> None:
    """Recent requests carry what each one earned, and a dash where nothing was earned.

    The session total says how much came in; only a per-request figure says which work produced it. A
    request with no known reward has to read as unknown rather than as a zero-kudos payout.
    """
    fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    fake.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0"),
        recent_jobs=[
            RecentJobRecord(job_id="paid", model_name="Deliberate", e2e_seconds=8.0, kudos_reward=12.5),
            RecentJobRecord(job_id="lost", model_name="Deliberate", e2e_seconds=3.0, faulted=True),
        ],
    )
    async with app.run_test(size=(120, 40)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-live"
        app._tick()
        for _ in range(4):
            await pilot.pause()
        rendered = _screen_text(app)

    assert "Kudos" in rendered
    assert "12.5" in rendered
    faulted_row = next(line for line in rendered.splitlines() if "Not completed" in line)
    assert faulted_row.strip().strip("│").rstrip().endswith("-"), "a request that earned nothing shows no figure"


def _nominal_stats_snapshot() -> WorkerStateSnapshot:
    """A worker getting on with its work: plenty submitted, nothing a contributor need act on."""
    return WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0"),
        num_jobs_submitted=1204,
        num_jobs_faulted=0,
    )


def _faulting_stats_snapshot() -> WorkerStateSnapshot:
    """A worker faulting a share of its work large enough to be worth explaining."""
    return WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0"),
        num_jobs_submitted=1204,
        num_jobs_faulted=96,
    )


@pytest.mark.slow
async def test_the_callout_speaks_only_when_the_figures_warrant_it(tmp_path: Path) -> None:
    """The callout appears on the worker's own anomalous figures and is absent otherwise.

    A block that is always present teaches a contributor to skip it, so an unremarkable worker has to
    leave the framing line standing alone. A displayed callout's text must include the live
    figures: an invented number drifts from the table beneath it the moment either changes.
    """
    fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    fake.latest_snapshot = _nominal_stats_snapshot()
    async with app.run_test(size=(120, 40)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-stats"
        app._tick()
        for _ in range(4):
            await pilot.pause()
        callout = app.query_one("#tab-stats", TabPane).query_one(TabPrimer).query_one(Collapsible)
        assert not callout.display, "a worker with nothing to report shows the framing line alone"
        # Read the composited screen: what a contributor sees, not what the widget was handed.
        assert "What these numbers say right now" not in _screen_text(app)

        fake.latest_snapshot = _faulting_stats_snapshot()
        app._tick()
        for _ in range(4):
            await pilot.pause()
        assert callout.display, "a notable fault share has to surface without being unfolded"
        rendered = _screen_text(app)
        assert "96 of 1,300 requests" in rendered, "the sentence quotes the worker's own counts"


@pytest.mark.slow
async def test_folding_the_callout_gives_the_screen_back(tmp_path: Path) -> None:
    """A speaking callout must be dismissible, because it can outrun what the 80x24 floor can spare.

    It opens expanded, which is right for something surfaced because it applies right now, and collapsing
    it has to return the operator widget the framing describes.
    """
    fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    fake.latest_snapshot = _faulting_stats_snapshot()
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#main-tabs", TabbedContent).active = "tab-stats"
        app._tick()
        for _ in range(4):
            await pilot.pause()
        stats = app.query_one(StatsView)
        collapsible = app.query_one("#tab-stats", TabPane).query_one(TabPrimer).query_one(Collapsible)

        assert collapsible.display and not collapsible.collapsed, "it opens expanded so it is read first"
        collapsible.collapsed = True
        for _ in range(4):
            await pilot.pause()
        assert stats.region.height > 0, "collapsing must return the widget the framing describes"


def test_the_home_trend_charts_pace_rather_than_the_running_total() -> None:
    """A worker that stops finishing work must flatline, which a cumulative counter can never do.

    The counters only rise, so a sparkline drawn from them plateaus at whatever the session reached and
    goes on reading as a full chart through an outage. Both Home trends therefore chart the per-interval
    delta, and the assertion here is the one that separates the two: the tail of a stalled worker's
    series is zero.
    """
    home = SimpleHomeView()
    start = time.time() - 890.0
    home._trend_epoch = start
    for index in range(41):
        moment = start + index * 10.0
        home._completed_history.append((moment, index))
        home._kudos_history.append((moment, index * 25.0, moment - start))
    # The counters stay exactly where they stood: the worker is up and reporting, and earning nothing.
    for index in range(47):
        moment = start + 410.0 + index * 10.0
        home._completed_history.append((moment, 40))
        home._kudos_history.append((moment, 1000.0, moment - start))

    completed = home._completed_series()
    kudos = home._kudos_series()
    assert len(completed) == len(kudos) == 24
    assert sum(completed[:12]) == pytest.approx(40.0), "the growth is charted where it happened"
    assert sum(kudos[:12]) == pytest.approx(1000.0)
    assert completed[12:] == [0.0] * 12, "a stall reads as zero, not as the plateau it reached"
    assert kudos[12:] == [0.0] * 12


def test_home_restores_worker_owned_trends_after_a_frontend_reconnect() -> None:
    """Home's pace charts retain the running worker's history when the browser session is replaced."""
    home = SimpleHomeView()
    snapshot = WorkerStateSnapshot(
        session_start_time=100.0,
        config=WorkerConfigSummary(dreamer_name="Test", worker_version="0"),
        stats_history_backfill=StatsHistoryBackfill(
            recent_samples=[
                StatsSample(timestamp=110.0, jobs_submitted=2, kudos_this_session=5.0),
                StatsSample(timestamp=120.0, jobs_submitted=4, kudos_this_session=11.0),
            ]
        ),
    )

    home._restore_worker_trends(snapshot)

    assert list(home._completed_history) == [(110.0, 2), (120.0, 4)]
    assert [sample[:2] for sample in home._kudos_history] == [(110.0, 5.0), (120.0, 11.0)]
    assert home._trend_epoch == 100.0


def _finished_event(
    sequence: int,
    *,
    workload: WorkloadKind = WorkloadKind.IMAGE_GENERATION,
    model: str | None = None,
    duration: float | None = None,
    kudos: float | None = None,
    tokens: int | None = None,
    faulted: bool = False,
) -> WorkerEvent:
    """Create the ring entry a finished (or faulted) request produces, as run metrics records it."""
    return WorkerEvent(
        sequence=sequence,
        kind=WorkerEventKind.JOB_FAULTED if faulted else WorkerEventKind.JOB_FINISHED,
        workload=workload,
        model=model,
        duration_seconds=duration,
        kudos=kudos,
        payload=WorkerEventPayload(count=tokens),
    )


def _events_snapshot(*events: WorkerEvent) -> WorkerStateSnapshot:
    """Create a snapshot carrying exactly ``events`` on its ring."""
    return WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0"),
        recent_events=list(events),
    )


def test_the_ticker_says_which_model_earned_what() -> None:
    """A finished-request line names the model and the kudos the horde paid for it.

    "Finished an image request" alone tells a contributor nothing about which of their models is
    carrying the session or what the work was worth, which is the whole reason to watch the feed.
    """
    home = SimpleHomeView()
    home._record_events(
        _events_snapshot(
            _finished_event(1, model="Deliberate", duration=24.0, kudos=8.25),
            _finished_event(2, workload=WorkloadKind.ALCHEMY, model="strip_background", duration=2.0),
            _finished_event(3, model="Deliberate", duration=5.0, faulted=True),
        ),
    )

    lines = list(home._ticker)
    assert lines[0] == "Finished an image request with Deliberate in 24s (+8.2 kudos)"
    # An unpaid reward is simply absent: alchemy here has no figure, and a faulted request never earns one.
    assert lines[1] == "Finished an alchemy request with strip_background in 2s"
    assert "kudos" not in lines[2]


def test_the_feed_says_what_the_worker_did_besides_finishing_requests() -> None:
    """Each transition the ring carries gets one plain sentence, from the event's own numbers.

    A feed of finished requests alone leaves a contributor with nothing to read while the worker loads a
    model, obtains a backend or recovers a process, which is exactly when they are watching it.
    """
    home = SimpleHomeView()
    home._record_events(
        _events_snapshot(
            WorkerEvent(sequence=1, kind=WorkerEventKind.PRELOAD_STARTED, model="Deliberate"),
            WorkerEvent(sequence=2, kind=WorkerEventKind.PRELOAD_READY, model="Deliberate"),
            WorkerEvent(sequence=3, kind=WorkerEventKind.BACKEND_READY, duration_seconds=18.4),
            WorkerEvent(
                sequence=4,
                kind=WorkerEventKind.BACKEND_RELAUNCHED,
                payload=WorkerEventPayload(count=3),
            ),
            WorkerEvent(
                sequence=5,
                kind=WorkerEventKind.PROCESS_RECOVERED,
                payload=WorkerEventPayload(process_id=2, device_index=1),
            ),
            WorkerEvent(sequence=6, kind=WorkerEventKind.DOWNLOAD_FINISHED, model="Deliberate"),
        ),
    )

    assert list(home._ticker) == [
        "Started loading Deliberate",
        "Deliberate is ready to serve",
        "Text backend ready after 18 s",
        "Text backend restarted (launch 3)",
        "Recovered the inference process on GPU 1",
        "Finished downloading Deliberate",
    ]


def test_the_feed_says_who_held_the_requests_back_and_when_they_returned() -> None:
    """A local pause and the horde's maintenance both stop work, and must not be read as each other.

    The horde refuses a flow's pops and the event carries that flow; the operator's pause is worker-wide
    and carries none, which is what separates "they stopped sending" from "you stopped asking".
    """
    home = SimpleHomeView()
    home._record_events(
        _events_snapshot(
            WorkerEvent(
                sequence=1,
                kind=WorkerEventKind.MAINTENANCE_ON,
                workload=WorkloadKind.IMAGE_GENERATION,
            ),
            WorkerEvent(
                sequence=2,
                kind=WorkerEventKind.MAINTENANCE_OFF,
                workload=WorkloadKind.IMAGE_GENERATION,
            ),
            WorkerEvent(sequence=3, kind=WorkerEventKind.MAINTENANCE_ON),
            WorkerEvent(sequence=4, kind=WorkerEventKind.MAINTENANCE_OFF),
            WorkerEvent(sequence=5, kind=WorkerEventKind.POP_BACKOFF_ENTERED),
            WorkerEvent(sequence=6, kind=WorkerEventKind.POP_BACKOFF_LEFT),
        ),
    )

    assert list(home._ticker) == [
        "The horde is holding requests back (maintenance)",
        "Requests are flowing again",
        "Paused on this computer, so no new requests are being taken",
        "Resumed on this computer, and requests are flowing again",
        "Backing off from the horde after errors",
        "Back to normal polling",
    ]


def test_the_feed_leaves_pops_and_first_launches_unsaid() -> None:
    """One line per accepted request would crowd out every kind that explains the session.

    Both kinds stay on the ring for the operator surfaces; this is about what the six-line feed spends its
    lines on.
    """
    home = SimpleHomeView()
    home._record_events(
        _events_snapshot(
            WorkerEvent(sequence=1, kind=WorkerEventKind.JOB_POPPED, model="Deliberate", job_id="job-1"),
            WorkerEvent(sequence=2, kind=WorkerEventKind.BACKEND_LAUNCHED, payload=WorkerEventPayload(count=1)),
            WorkerEvent(sequence=3, kind=WorkerEventKind.PRELOAD_READY, model="Deliberate"),
        ),
    )

    assert list(home._ticker) == ["Deliberate is ready to serve"]


def test_the_feed_shows_each_event_once_across_snapshots_and_survives_a_gap() -> None:
    """The ring rides every snapshot, so a feed that did not dedupe would repeat it every second.

    A frontend away longer than the ring's bound comes back to events it never saw and a lowest sequence
    above what it has shown; it shows what arrived rather than inventing the ones that were evicted.
    """
    home = SimpleHomeView()
    first = _finished_event(7, model="Deliberate", duration=3.0)
    second = _finished_event(8, model="Deliberate", duration=4.0)

    home._record_events(_events_snapshot(first, second))
    home._record_events(_events_snapshot(first, second))

    assert len(home._ticker) == 2
    assert home._highest_event_sequence == 8

    home._record_events(_events_snapshot(_finished_event(64, model="Deliberate", duration=5.0)))

    assert len(home._ticker) == 3, "an event above the highest shown is new, whatever was missed before it"


def test_the_home_trend_survives_having_no_history_yet() -> None:
    """Before two samples exist there is no rate to draw, which must render rather than raise."""
    home = SimpleHomeView()
    assert home._completed_series() == [0.0] * 24
    assert home._kudos_series() == [0.0] * 24


@pytest.mark.slow
async def test_home_names_the_worker_and_what_it_offers(tmp_path: Path) -> None:
    """The landing screen has to say whose worker this is and what it is contributing.

    Totals alone do not tell a contributor that the machine in front of them is the one earning them,
    nor what it is offering the horde on their behalf.
    """
    fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    fake.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(
            dreamer_name="AuroraBox",
            worker_version="9.9.9",
            horde_username="aurora#1",
            num_models=12,
            max_threads=2,
            allow_lora=True,
            allow_post_processing=True,
            allow_img2img=False,
        ),
        session_start_time=time.time() - 3661.0,
        kudos_per_hour=4321.0,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        for _ in range(4):
            await pilot.pause()
        rendered = _screen_text(app)
        # The action buttons are the point of the landing screen, so nothing added above them may push
        # them off a terminal the view is designed to fit.
        assert app.query_one("#simple-start-stop").region.bottom <= app.query_one(SimpleHomeView).region.bottom

    assert "AuroraBox, version 9.9.9, contributing as aurora#1" in rendered
    assert "LoRA styles" in rendered
    assert "post-processing" in rendered
    assert "image-to-image" not in rendered, "a capability that is off must not be advertised"
    assert "Serving 12 models, up to 2 requests at once" in rendered
    assert "1h 01m" in rendered, "the session's uptime is on the landing screen"
    assert "4,321 per working hour" in rendered


@pytest.mark.slow
async def test_home_surfaces_an_abnormal_posture_and_stays_quiet_otherwise(tmp_path: Path) -> None:
    """Maintenance, backoff and absorbed restarts explain a worker earning nothing; silence is nominal."""
    fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    nominal = WorkerConfigSummary(dreamer_name="AuroraBox", worker_version="9.9.9")
    fake.latest_snapshot = WorkerStateSnapshot(
        config=nominal,
        maintenance_mode=True,
        in_error_backoff=True,
        num_process_recoveries=3,
        last_process_recovery_time=time.time() - 2,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        app._tick()
        for _ in range(4):
            await pilot.pause()
        abnormal_render = _screen_text(app)
        assert app.query_one("#simple-attention").display is True

        fake.latest_snapshot = WorkerStateSnapshot(
            config=nominal, num_process_recoveries=3, last_process_recovery_time=time.time() - 3600
        )
        app._tick()
        for _ in range(4):
            await pilot.pause()
        nominal_render = _screen_text(app)

    assert "Paused for maintenance" in abnormal_render
    assert "trouble reaching the horde" in abnormal_render
    assert "Restarted 3 stuck worker processes" in abnormal_render
    for phrase in ("Paused for maintenance", "trouble reaching the horde", "Restarted 3 stuck worker"):
        assert phrase not in nominal_render, "a nominal worker adds no noise"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("button_id", "destination"),
    [("#simple-show-activity", "tab-live"), ("#simple-show-models", "tab-downloads")],
)
async def test_simple_home_navigation_lands_and_stays(tmp_path: Path, button_id: str, destination: str) -> None:
    """A Home link's destination survives the focus reset that hiding the outgoing pane triggers.

    Hiding the Overview pane blurs the clicked button, and Textual's focus reset then lands on a
    visible sibling still inside that pane, whose ``TabPane.Focused`` reactivates the tab being left
    unless navigation drops focus before switching.
    """
    _fake, app = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    async with app.run_test(size=(120, 40)) as pilot:
        # Let the layout settle fully before clicking: the click is hit-tested against the compositor's
        # map, and a click dispatched while a re-layout is pending lands on whichever card previously
        # occupied the button's row.
        for _ in range(4):
            await pilot.pause()
        await pilot.click(button_id)
        for _ in range(4):
            await pilot.pause()
        assert app.query_one("#main-tabs", TabbedContent).active == destination


def test_the_hero_names_text_generation_and_the_model_serving_it() -> None:
    """Naming the workload alone does not say which of a contributor's models answers the requests."""
    scribe = WorkerConfigSummary(dreamer_name="AuroraBox", worker_version="9.9.9", scribe=True)

    named = _offer_words(scribe, text_model_name="koboldcpp/Llama-3.2-3B-Instruct-Q4_K_M")
    unnamed = _offer_words(scribe)
    dreamer_only = _offer_words(WorkerConfigSummary(dreamer_name="AuroraBox", worker_version="9.9.9"))

    assert "text generation with" in named
    assert "Llama-3.2-3B" in named
    assert unnamed.endswith("text generation"), "a backend that has not answered names no model"
    assert "text generation" not in dreamer_only


def test_the_identity_line_names_only_the_roles_the_operator_enabled() -> None:
    """Every role's name defaults to something, so naming the unselected ones invents workers."""
    scribe_only = WorkerConfigSummary(
        dreamer_name="AuroraBox",
        dreamer=False,
        alchemist_name="An Awesome Alchemist",
        scribe_name="AuroraBox-Scribe",
        worker_version="9.9.9",
        scribe=True,
    )
    dreamer_and_scribe = scribe_only.model_copy(update={"dreamer": True})
    alchemist_only = scribe_only.model_copy(update={"scribe": False, "alchemist": True})

    assert _identity_words(scribe_only, uptime=0.0).startswith("AuroraBox-Scribe, version")
    assert _identity_words(dreamer_and_scribe, uptime=0.0).startswith("AuroraBox and AuroraBox-Scribe, version")
    assert _identity_words(alchemist_only, uptime=0.0).startswith("An Awesome Alchemist, version")


def test_the_offers_line_claims_image_work_only_for_a_dreamer() -> None:
    """The image flags default on, so a scribe-only worker would otherwise advertise image-to-image."""
    scribe_only = WorkerConfigSummary(
        dreamer_name="AuroraBox",
        dreamer=False,
        scribe_name="AuroraBox-Scribe",
        worker_version="9.9.9",
        scribe=True,
        allow_img2img=True,
        allow_post_processing=True,
        allow_lora=True,
    )
    alchemist_only = scribe_only.model_copy(update={"scribe": False, "alchemist": True})

    assert _offer_words(scribe_only) == "text generation"
    assert _offer_words(alchemist_only) == "alchemy"
    assert "image-to-image" in _offer_words(scribe_only.model_copy(update={"dreamer": True}))


def test_liveness_advances_on_text_arriving_and_not_on_the_supervisor_timestamp() -> None:
    """A scribe's generation runs in a program the supervisor keeps stamping snapshots over.

    The supervisor's own loop stays healthy while a backend stops mid-generation, so the timestamp is
    exactly the signal the failure can satisfy. Only the text arriving may advance the frame while a
    generation is in hand.
    """
    indicator = LivenessIndicator()
    arriving = []
    for tick in range(6):
        snapshot = _Snapshot(
            steps=0,
            timestamp=1000.0 + tick,
            jobs_in_progress=0,
            text_jobs_in_flight=1,
            text_progress=3 * tick,
        )
        indicator.update(snapshot, is_alive=True)
        arriving.append(str(indicator.marker(snapshot, is_alive=True)))

    stalled_indicator = LivenessIndicator()
    stalled = []
    for tick in range(20):
        snapshot = _Snapshot(
            steps=0,
            timestamp=2000.0 + tick,
            jobs_in_progress=0,
            text_jobs_in_flight=1,
            text_progress=17,
        )
        stalled_indicator.update(snapshot, is_alive=True)
        stalled.append(str(stalled_indicator.marker(snapshot, is_alive=True)))

    assert len(set(arriving)) > 1, "text arriving is the worker's own proof that it is working"
    assert len(set(stalled)) == 1, "a backend producing nothing must not be animated by the supervisor"


def test_a_text_request_shows_the_count_it_has_rather_than_a_fraction_it_lacks() -> None:
    """A backend counting tokens has a length to measure against; one counting records has arrival only."""
    counted = WorkLedgerEntry(
        job_id="a",
        stage=WorkLedgerStage.INFERENCE,
        workload=WorkloadKind.TEXT_GENERATION,
        progress_current=40,
        progress_total=160,
        progress_unit=WorkLedgerProgressUnit.TOKENS,
    )
    uncounted = WorkLedgerEntry(
        job_id="b",
        stage=WorkLedgerStage.INFERENCE,
        workload=WorkloadKind.TEXT_GENERATION,
        progress_current=12,
        progress_unit=WorkLedgerProgressUnit.CHUNKS,
    )
    waiting = WorkLedgerEntry(
        job_id="c",
        stage=WorkLedgerStage.QUEUED,
        workload=WorkloadKind.TEXT_GENERATION,
    )

    assert _text_request_progress(counted)[1].plain == "25%"
    assert _text_request_progress(uncounted)[1].plain == "12 chunks"
    assert "?" in _text_request_progress(uncounted)[0].plain
    assert _text_request_progress(waiting)[0].plain == "waiting"


def test_the_ticker_names_the_model_and_the_token_count_of_a_text_request() -> None:
    """A text request has no resolution or step count, so the tokens are the only size it can state."""
    home = SimpleHomeView()
    home._record_events(
        _events_snapshot(
            _finished_event(
                1,
                workload=WorkloadKind.TEXT_GENERATION,
                model="koboldcpp/Llama-3.2-3B",
                tokens=160,
                duration=2.0,
                kudos=4.0,
            ),
            _finished_event(
                2,
                workload=WorkloadKind.TEXT_GENERATION,
                model="koboldcpp/Llama-3.2-3B",
                duration=2.0,
            ),
        ),
    )

    lines = list(home._ticker)
    assert lines[0] == "Finished a text request with koboldcpp/Llama-3.2-3B, 160 tokens in 2s (+4.0 kudos)"
    assert lines[1] == "Finished a text request with koboldcpp/Llama-3.2-3B in 2s", "no count is left unsaid"


def test_the_idle_sentence_explains_every_workload_the_worker_serves() -> None:
    """A worker idle on two flows is idle for two reasons, and one sentence can only give one of them."""
    home = SimpleHomeView()
    snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(
            dreamer_name="TestWorker",
            worker_version="0.0.0",
            dreamer=True,
            scribe=True,
            scribe_name="TestScribe",
        ),
        text_backend_ready=True,
    )

    detail = home._idle_detail(snapshot)

    assert "No image generation requests in progress." in detail
    assert "No text requests in progress." in detail


def test_a_download_the_worker_is_waiting_for_is_named() -> None:
    """A phase word alone says nothing for an hour; the file in flight is what a contributor can act on."""
    home = SimpleHomeView()
    snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0", dreamer=True),
        downloads=DownloadStatusSnapshot(
            phase=DownloadPhase.DOWNLOADING,
            current=CurrentDownloadStatus(model_name="Deliberate", feature="image", target_dir="models"),
        ),
    )

    assert home._idle_detail(snapshot) == "Waiting for the download of Deliberate."


def test_a_starting_text_backend_is_only_given_a_number_once_one_has_been_measured() -> None:
    """The estimate is the last launch's own duration, which the feed learns from the readiness event.

    Before a launch has completed there is nothing to estimate from, and a guessed number would be read as
    a promise the worker never made.
    """
    home = SimpleHomeView()
    config = WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0", dreamer=False, scribe=True)
    snapshot = WorkerStateSnapshot(config=config)

    assert home._idle_detail(snapshot) == "The text backend is starting."

    home._record_events(
        WorkerStateSnapshot(
            config=config,
            recent_events=[WorkerEvent(sequence=1, kind=WorkerEventKind.BACKEND_READY, duration_seconds=18.4)],
        ),
    )

    assert home._idle_detail(snapshot) == "The text backend is starting, ready in about 18 s."


def test_maintenance_explains_the_whole_worker_rather_than_each_flow() -> None:
    """Maintenance holds every flow's pops, so saying it once per workload would only repeat itself."""
    home = SimpleHomeView()
    snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(
            dreamer_name="TestWorker",
            worker_version="0.0.0",
            dreamer=True,
            scribe=True,
        ),
        maintenance_mode=True,
    )

    assert home._idle_detail(snapshot) == "Maintenance is holding requests back."


def test_the_posture_line_states_contact_the_last_pop_and_what_is_loaded() -> None:
    """These three separate "nothing to do" from "not asking" and from "nothing loaded to serve with".

    Unconditional, so a contributor can check a healthy worker against it rather than only meeting it when
    something has gone wrong.
    """
    snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(
            dreamer_name="TestWorker",
            worker_version="0.0.0",
            dreamer=True,
            scribe=True,
            num_models=3,
        ),
        seconds_since_last_pop=12.0,
        processes=[
            ProcessSnapshot(
                process_id=0,
                process_type="inference",
                last_process_state="waiting_for_job",
                is_alive=True,
                is_busy=False,
                loaded_horde_model_name="Deliberate",
            ),
            ProcessSnapshot(
                process_id=TEXT_BACKEND_PROCESS_ID,
                process_type="text_backend",
                last_process_state="serving",
                is_alive=True,
                is_busy=False,
                is_external=True,
                display_state="serving",
                text_backend=TextBackendDetail(kind="koboldcpp"),
            ),
        ],
    )

    line = _posture_words(snapshot, connected=True)

    assert (
        line
        == "In contact with the worker · last asked the horde 12s ago · 1 of 3 models loaded · text backend serving"
    )


def test_the_posture_line_says_when_the_worker_has_not_been_asked_or_reached() -> None:
    """A dashboard that lost its channel, and a worker that has never popped, both have to say so."""
    snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0", dreamer=False),
    )

    assert _posture_words(snapshot, connected=False).startswith("Not in contact with the worker")
    assert "has not asked the horde yet" in _posture_words(snapshot, connected=False)
    assert _posture_words(None, connected=False) == "Not in contact with the worker"


class _SimpleHomeHarness(App[None]):
    """Mount a SimpleHomeView alone so one frame of its own rendering can be read."""

    def compose(self) -> ComposeResult:
        """Lay out the home view under test."""
        yield SimpleHomeView()


async def test_the_home_screen_shows_the_posture_line_the_feed_and_the_idle_sentence() -> None:
    """The three additions have to reach the rendered screen, not only the helpers that build them."""
    app = _SimpleHomeHarness()
    report = HealthReport(
        phase=WorkerPhase.IDLE,
        severity=HealthStatus.OK,
        headline="Idle",
        detail="",
        checks=[],
        animated=False,
    )
    snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0.0", dreamer=True, num_models=2),
        seconds_since_last_pop=9.0,
        recent_events=[_finished_event(1, model="Deliberate", duration=7.0, kudos=3.0)],
    )

    async with app.run_test(size=(120, 50)) as pilot:
        view = app.query_one(SimpleHomeView)
        view.update_view(report, snapshot, is_alive=True, connected=True)
        await pilot.pause()
        rendered = _screen_text(app)
        view.update_view(report, snapshot, is_alive=True, connected=False)
        await pilot.pause()
        assert "The worker may still be running" in _screen_text(app)
        assert app.query_one("#simple-start-stop", Button).disabled

    assert "In contact with the worker" in rendered
    assert "last asked the horde 9s ago" in rendered
    assert "0 of 2 models loaded" in rendered
    assert "No image generation requests in progress." in rendered
    assert "Finished an image request with Deliberate in 7s (+3.0 kudos)" in rendered


def test_the_attention_card_rewords_the_two_text_findings() -> None:
    """Simple takes the verdict from the health report; reaching a second one would split the dashboard."""
    unready = HealthReport(
        phase=WorkerPhase.READY,
        severity=HealthStatus.WARN,
        headline="",
        detail="",
        checks=[HealthCheck(TEXT_BACKEND_CHECK_NAME, HealthStatus.WARN, "operator wording")],
        animated=False,
    )
    stalled = HealthReport(
        phase=WorkerPhase.READY,
        severity=HealthStatus.WARN,
        headline="",
        detail="",
        checks=[HealthCheck(TEXT_GENERATION_CHECK_NAME, HealthStatus.WARN, "operator wording")],
        animated=False,
    )
    nominal = HealthReport(
        phase=WorkerPhase.READY,
        severity=HealthStatus.OK,
        headline="",
        detail="",
        checks=[HealthCheck(TEXT_BACKEND_CHECK_NAME, HealthStatus.OK, "fine")],
        animated=False,
    )

    assert "is not ready" in _text_posture_words(unready)[0]
    assert "stopped producing text" in _text_posture_words(stalled)[0]
    assert _text_posture_words(nominal) == []
