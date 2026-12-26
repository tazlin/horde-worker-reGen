"""Verify scheduling ownership, session caps and the dashboard's live settings boundary."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from horde_worker_regen.app_state import AppStateStore
from horde_worker_regen.dashboard.server import DashboardServer
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    SupervisorCommand,
    SupervisorControlMessage,
    WorkerConfigSummary,
    WorkerStateSnapshot,
)
from horde_worker_regen.tui import socket_protocol as sp
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.availability import Availability, AvailabilityRequest
from horde_worker_regen.tui.worker_host import WorkerHost
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode, WorkerSupervisor


def _running() -> Mock:
    supervisor = Mock(spec=WorkerSupervisor)
    supervisor.status = SupervisorStatus.RUNNING
    supervisor.mode = WorkerProcessMode.REAL
    supervisor.is_alive.return_value = True
    supervisor.latest_snapshot = WorkerStateSnapshot(
        session_start_time=100,
        config=WorkerConfigSummary(
            worker_version="test",
            dreamer_name="Test",
            max_threads=2,
            max_threads_ceiling=3,
            custom_models=True,
            allow_lora=True,
            effective_allow_lora=False,
        ),
    )
    return supervisor


@pytest.mark.parametrize("value", [0, -1, 1441, True, 1.2, "60", None])
def test_invalid_duration(value: object) -> None:
    """A malformed command never becomes a timer or cancellation."""
    with pytest.raises(ValidationError):
        AvailabilityRequest.model_validate({"action": "pause_for", "minutes": value})


def test_only_once_and_only_owner_resumes() -> None:
    """Expiry releases only the single pause sent by the timer."""
    supervisor = _running()
    timer = Availability()
    timer.configure(AvailabilityRequest(action="pause_for", minutes=5), 100)
    timer.tick(supervisor, 100)
    timer.tick(supervisor, 101)
    supervisor.request_pause.assert_called_once()
    supervisor.latest_snapshot.supervisor_paused = True
    timer.tick(supervisor, 399)
    supervisor.request_resume.assert_not_called()
    supervisor.request_resume.return_value = False
    timer.tick(supervisor, 400)
    supervisor.request_resume.return_value = True
    timer.tick(supervisor, 401)
    timer.tick(supervisor, 402)
    assert supervisor.request_resume.call_count == 2
    assert not timer.status(402)["owned"]


@pytest.mark.parametrize("restarted", [True, False])
def test_never_releases_an_existing_pause(restarted: bool) -> None:
    """The timer does not release a manual pause or send a resume to a replacement session."""
    supervisor = _running()
    supervisor.latest_snapshot.supervisor_paused = not restarted
    timer = Availability()
    timer.configure(AvailabilityRequest(action="pause_for", minutes=1), 100)
    timer.tick(supervisor, 100)
    if restarted:
        supervisor.latest_snapshot.session_start_time = 300
    timer.tick(supervisor, 301)
    supervisor.request_resume.assert_not_called()


def test_manual_command_overrides_quiet_hours() -> None:
    """Manual commands preserve a recurring window, including overnight schedules."""
    host = WorkerHost(_running())
    host._enqueue_request(
        {"type": sp.MSG_AVAILABILITY, "schedule": {"action": "quiet", "start": "22:00", "end": "06:00"}}
    )
    host._drain_requests()
    for hour in (5, 6, 12, 22, 23):
        now = time.mktime((2026, 2, 1, hour, 0, 0, 0, 0, -1))
        assert host._availability.active(now) == (hour < 6 or hour >= 22)
    host._enqueue_request(sp.command_message(SupervisorControlMessage(command=SupervisorCommand.PAUSE)))
    host._drain_requests()
    assert host._availability.start == "22:00"
    assert WorkerHost(_running())._availability.start == "22:00"


def _hour(day: int, hour: int) -> float:
    return time.mktime((2026, 2, day, hour, 0, 0, 0, 0, -1))


def test_quiet_hours_and_break_overlap_and_restore(tmp_path: Path) -> None:
    """The last window to end releases the one pause. Only daily hours survive a host restart."""
    store = AppStateStore(tmp_path / "state.json")
    timer = Availability.load(store)
    supervisor = _running()
    timer.configure(AvailabilityRequest(action="quiet", start="22:00", end="06:00"), _hour(1, 21))
    timer.configure(AvailabilityRequest(action="pause_for", minutes=120), _hour(1, 21))
    timer.tick(supervisor, _hour(1, 21))
    supervisor.latest_snapshot.supervisor_paused = True
    overlap = str(timer.status(_hour(1, 22))["reason"])
    assert "Break ends" in overlap and "Quiet hours end at 06:00" in overlap
    timer.tick(supervisor, _hour(1, 23))
    assert timer.status(_hour(1, 23))["reason"] == "Quiet hours end at 06:00 on the worker."
    supervisor.request_pause.assert_called_once()
    supervisor.request_resume.assert_not_called()
    timer.tick(supervisor, _hour(2, 6))
    supervisor.request_resume.assert_called_once_with(scheduled=True)
    restored = Availability.load(store)
    assert not restored.active(_hour(1, 21))
    assert restored.active(_hour(1, 23))
    restored.configure(AvailabilityRequest(action="pause_for", minutes=120), _hour(2, 5))
    restored.configure(AvailabilityRequest(action="clear_quiet"), _hour(2, 5))
    assert restored.active(_hour(2, 6))
    assert not Availability.load(store).start


def test_resume_skips_only_current_overnight_period() -> None:
    """Sleeping across the next start or midnight must not reapply or lose the wrong occurrence."""
    timer = Availability()
    timer.configure(AvailabilityRequest(action="quiet", start="22:00", end="06:00"), _hour(1, 21))
    timer.configure(AvailabilityRequest(action="pause_for", minutes=120), _hour(1, 23))
    timer.manual(_hour(1, 23), _running(), resume=True)
    assert timer.status(_hour(2, 0))["skipped"]
    assert not timer.active(_hour(2, 0))
    assert timer.active(_hour(2, 22))
    timer.configure(AvailabilityRequest(action="pause_for", minutes=120), _hour(2, 22))
    timer.configure(AvailabilityRequest(action="clear_break"), _hour(2, 23))
    assert timer.active(_hour(2, 23))


def test_manual_pause_during_quiet_hours_cannot_be_reclaimed() -> None:
    """A delayed snapshot cannot put a manual pause back under schedule ownership."""
    timer = Availability()
    supervisor = _running()
    timer.configure(AvailabilityRequest(action="quiet", start="22:00", end="06:00"), _hour(1, 21))
    timer.manual(_hour(1, 23), supervisor, resume=False)
    timer.tick(supervisor, _hour(1, 23))
    supervisor.latest_snapshot.supervisor_paused = True
    timer.tick(supervisor, _hour(2, 6))
    supervisor.request_pause.assert_not_called()
    supervisor.request_resume.assert_not_called()


def test_quiet_hours_save_failure_keeps_prior_schedule() -> None:
    """The displayed and durable preferences cannot silently diverge."""
    store = Mock(spec=AppStateStore)
    store.set_quiet_hours.side_effect = OSError("read-only")
    timer = Availability(store=store, start="21:00", end="07:00")
    timer.configure(AvailabilityRequest(action="clear_quiet"), _hour(1, 23))
    assert timer.active(_hour(1, 23))
    assert timer.error


def test_corrupt_schedule_fields_preserve_unrelated_state(tmp_path: Path) -> None:
    """Discard invalid preferences individually even when the other schedule and theme are valid."""
    store = AppStateStore(tmp_path / "state.json")
    store.path.write_text(
        '{"auto_start_worker": true, "quiet_hours": ["12:00"], "device_pauses": {"idle_minutes": -1}}',
        encoding="utf-8",
    )
    store.set_setup_complete(True)
    state = store.load()
    assert state.auto_start_worker
    assert state.setup_complete
    assert state.quiet_hours is None
    assert not state.device_pauses.enabled


def test_invalid_schedule_message_is_ignored() -> None:
    """An unrecognised schedule command must not disconnect a dashboard viewer."""
    host = WorkerHost(_running())
    host._enqueue_request({"type": sp.MSG_AVAILABILITY, "schedule": {"action": "unsupported"}})
    assert host._requests.empty()


def test_legacy_host_does_not_overwrite_schedule() -> None:
    """New scheduling controls refuse an older host that only supports one window."""
    server = DashboardServer(("127.0.0.1", 1))
    host = Mock(spec=AttachedWorkerSupervisor)
    host.status = SupervisorStatus.RUNNING
    host.availability = {"start": "22:00", "end": "07:00"}
    with pytest.raises(ValueError, match="Restart"):
        server._availability(host, {"action": "pause_for", "minutes": 15})
    host.request_availability.assert_not_called()


def test_session_change_expires_restart_notice() -> None:
    """Only reported settings are live, and restart reminders belong to one session."""
    server = DashboardServer(("127.0.0.1", 1), config_path=Path("bridgeData.yaml"))
    host = _running()
    host.connected = host.lifecycle_resolved = True
    # The double is specified from the launcher's supervisor, which does not have a schedule.
    host.availability = None
    server.supervisor = host
    live = server.effective(host)
    assert live["allow_lora"] is False
    assert live["max_threads"] == 2
    assert "custom_models" not in live
    assert "max_power" not in live
    server._note_save(host, {"restart": ["dreamer_name"]})
    assert server.status(host)["pending_restart"] == ["dreamer_name"]
    host.latest_snapshot.session_start_time += 1
    assert server.status(host)["pending_restart"] == []


def test_reject_over_provisioned_cap() -> None:
    """Reject out-of-range limits before a live command reaches the host."""
    server = DashboardServer(("127.0.0.1", 1))
    host = Mock(spec=AttachedWorkerSupervisor)
    host.status = SupervisorStatus.RUNNING
    host.latest_snapshot = _running().latest_snapshot
    with pytest.raises(ValueError, match="within"):
        server._availability(host, {"action": "concurrency", "threads": 4})
    host.request_set_concurrency.assert_not_called()
    server._availability(host, {"action": "concurrency", "threads": 1})
    host.request_set_concurrency.assert_called_once_with(target_threads=1)


def test_break_racing_a_manual_pause_is_refused() -> None:
    """The local pause wins even if its acknowledgement has not reached the dashboard yet."""
    timer = Availability()
    supervisor = _running()
    timer.manual(100, supervisor, resume=False)
    timer.configure(AvailabilityRequest(action="pause_for", minutes=15), 101, supervisor)
    assert timer.error and not timer.until


@pytest.mark.parametrize("name", ["../game.exe", "C:\\game.exe", "*.exe", ".", "  ", "a,b", "a" * 101])
def test_device_rule_rejects_invalid_names(name: str) -> None:
    """Activity rules accept executable names only."""
    with pytest.raises(ValidationError):
        AvailabilityRequest(action="device", applications=(name,))


def test_device_pause_ownership_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only configured rules persist. A resume skips current holds until they clear."""
    from horde_worker_regen.tui import device_activity

    signals = Mock(side_effect=[("Battery",), (), ("Battery",)])
    monkeypatch.setattr(device_activity, "detect_holds", signals)
    supervisor = _running()
    store = AppStateStore(tmp_path / "state.json")
    timer = Availability.load(store)
    timer.tick(supervisor, 99)
    signals.assert_not_called()
    rule = AvailabilityRequest.model_validate({"action": "device", "on_battery": True, "applications": ["game.exe"]})
    timer.configure(rule, 100)
    timer = Availability.load(store)
    assert timer.policy.applications == ("game.exe",)
    for index in range(3):
        timer._next_probe = 0
        timer.tick(supervisor, 100 + index)
        assert timer._probe is not None
        timer._probe.result(timeout=5)
        timer.tick(supervisor, 100 + index)
        if index == 0:
            assert timer.device_holds == ("Battery",)
            timer.manual(100, supervisor, resume=True)
        assert bool(timer.device_holds) == (index == 2)
    assert supervisor.request_pause.call_count == 2
    timer.configure(AvailabilityRequest(action="pause_for", minutes=1), 102)
    timer.configure(AvailabilityRequest(action="device"), 102)
    timer.tick(supervisor, 103)
    supervisor.request_resume.assert_not_called()
    timer.tick(supervisor, 162)
    supervisor.request_resume.assert_called_once_with(scheduled=True)
    assert not Availability.load(store).policy.enabled


async def test_control_refresh_preserves_edits_and_legacy_clear() -> None:
    """Canonical device edits stay in sync and an older host's single schedule can still be cancelled."""
    from textual.app import App, ComposeResult
    from textual.widgets import Button, Input

    from horde_worker_regen.tui.widgets.control import ControlView

    requests: list[AvailabilityRequest] = []

    class Harness(App[None]):
        def compose(self) -> ComposeResult:
            yield ControlView()

        def on_control_view_schedule_requested(self, message: ControlView.ScheduleRequested) -> None:
            requests.append(message.request)

    app = Harness()
    async with app.run_test(size=(80, 48)) as pilot:
        view = app.query_one(ControlView)
        legacy = {"start": "23:30", "end": "06:00"}
        view._update_schedule(dict(legacy), None, True)
        await pilot.pause()
        assert view.query_one("#quiet-start", Input).value == "23:30"
        assert not view.query_one("#legacy-clear", Button).disabled
        await pilot.click("#legacy-clear")
        assert requests[-1].action == "clear"
        schedule: dict[str, object] = {
            "independent": True,
            "device": {"supports_idle": True, "idle_minutes": 0, "applications": []},
        }
        view._update_schedule(schedule, None, True)
        view.query_one("#idle-minutes", Input).value = "05"
        apps = view.query_one("#pause-applications", Input)
        apps.value = "a.exe,b.exe"
        view._update_schedule(schedule, None, True)
        assert apps.value == "a.exe,b.exe"
        view._schedule_request("device-set")
        await pilot.pause()
        assert requests[-1].applications == ("a.exe", "b.exe")
        assert apps.value == "a.exe, b.exe"
        schedule["device"] = {"supports_idle": True, "idle_minutes": 5, "applications": ["a.exe", "b.exe"]}
        view._update_schedule(schedule, None, True)
        schedule["device"] = {"supports_idle": False, "applications": ["editor.exe"]}
        view._update_schedule(schedule, None, True)
        assert apps.value == "editor.exe"
        assert not view.query_one("#idle-row").display
