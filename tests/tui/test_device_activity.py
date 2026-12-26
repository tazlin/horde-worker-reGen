"""Test opt-in local activity checks without reading the actual machine."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from horde_worker_regen.tui import device_activity as activity


def test_disabled_checks_never_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default policy does not inspect input timing, power or running processes."""
    forbidden = Mock(side_effect=AssertionError("unexpected probe"))
    monkeypatch.setattr(activity, "_idle_seconds", forbidden)
    monkeypatch.setattr(activity.psutil, "sensors_battery", forbidden, raising=False)
    monkeypatch.setattr(activity.psutil, "process_iter", forbidden)
    assert activity.detect_holds(idle_minutes=0, on_battery=False, applications=()) == ()


def test_matching_holds_are_private_and_release_at_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare exact executable names, including case variants, without echoing them in the reasons."""
    monkeypatch.setattr(activity, "_idle_seconds", lambda: 59)
    battery = SimpleNamespace(power_plugged=False)
    monkeypatch.setattr(activity.psutil, "sensors_battery", lambda: battery, raising=False)
    processes = Mock(return_value=[SimpleNamespace(info={"name": "PRIVATE.EXE"})])
    monkeypatch.setattr(activity.psutil, "process_iter", processes)
    holds = activity.detect_holds(idle_minutes=1, on_battery=True, applications=("private.exe",))
    processes.assert_called_once_with(["name"])
    assert len(holds) == 3
    assert "private" not in str(holds).lower()
    battery.power_plugged = True
    monkeypatch.setattr(activity, "_idle_seconds", lambda: 60)
    assert activity.detect_holds(idle_minutes=1, on_battery=True, applications=("priv",)) == ()
    monkeypatch.setattr(activity.sys, "platform", "win32")
    assert activity.detect_holds(idle_minutes=1, on_battery=True, applications=("private",)) == (holds[-1],)


def test_unavailable_signals_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing reading cannot silently release an opted-in pause."""
    monkeypatch.setattr(activity, "supports_idle", lambda: False)
    monkeypatch.setattr(activity.psutil, "sensors_battery", lambda: None, raising=False)
    assert activity.detect_holds(idle_minutes=0, on_battery=True, applications=()) == ()
    monkeypatch.setattr(activity.psutil, "sensors_battery", Mock(side_effect=OSError()))
    monkeypatch.setattr(activity.psutil, "process_iter", Mock(side_effect=activity.psutil.AccessDenied()))
    holds = activity.detect_holds(idle_minutes=10, on_battery=True, applications=("example",))
    assert len(holds) == 3 and all("Could not check" in reason for reason in holds)
