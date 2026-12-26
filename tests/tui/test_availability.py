"""Verify scheduling ownership, session caps and the dashboard's live settings boundary."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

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
    """Manual commands cancel a recurring window, including overnight schedules."""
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
    assert host._availability.start == ""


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
