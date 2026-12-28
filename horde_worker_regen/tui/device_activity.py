"""Read only the device signals a volunteer has opted into. Never return process names or input data."""

from __future__ import annotations

import ctypes
import sys

import psutil


def supports_idle() -> bool:
    """Whether this platform supports checking idle time in the worker host's login session."""
    return sys.platform == "win32"


class _LastInputInfo(ctypes.Structure):
    _fields_ = (("cbSize", ctypes.c_uint32), ("dwTime", ctypes.c_uint32))


def _idle_seconds() -> float | None:
    """Read the session's last input tick, accounting for the 32-bit millisecond counter wrapping."""
    if not supports_idle():
        return None
    info = _LastInputInfo()
    info.cbSize = ctypes.sizeof(info)
    # ``windll`` exists only on Windows, and the platform check above guards these reads.
    windll = ctypes.windll  # pyrefly: ignore[missing-attribute]
    if not windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    return ((windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000


def _executable_key(name: str) -> str:
    folded = name.casefold()
    return folded.removesuffix(".exe") if sys.platform == "win32" else folded


def _application_hold(applications: tuple[str, ...]) -> str | None:
    """Match whole executable names only. Protected processes may lack a readable name."""
    wanted = {_executable_key(item) for item in applications}
    seen_name = False
    try:
        for process in psutil.process_iter(["name"]):
            name = process.info.get("name")
            if name:
                seen_name = True
                if _executable_key(name) in wanted:
                    return "A selected application is running."
    except (OSError, psutil.Error):
        return "Could not check running applications."
    return None if seen_name else "Could not check running applications."


def detect_holds(*, idle_minutes: int, on_battery: bool, applications: tuple[str, ...]) -> tuple[str, ...]:
    """Return reasons to pause new requests, including unavailable signals, without probing disabled rules."""
    reasons: list[str] = []
    if idle_minutes:
        try:
            idle = _idle_seconds()
        except (AttributeError, OSError):
            idle = None
        if idle is None:
            reasons.append("Could not check how long the worker's Windows session has been idle.")
        elif idle < idle_minutes * 60:
            reasons.append("Waiting for the worker's Windows session to be idle.")
    if on_battery:
        try:
            battery = psutil.sensors_battery()
        except (AttributeError, NotImplementedError, OSError, psutil.Error):
            reasons.append("Could not check whether the worker computer is on battery power.")
        else:
            # psutil returns None on a machine without a battery.
            if battery is not None and battery.power_plugged is None:
                reasons.append("Could not check whether the worker computer is on battery power.")
            elif battery is not None and not battery.power_plugged:
                reasons.append("The worker computer is on battery power.")
    if applications and (reason := _application_hold(applications)):
        reasons.append(reason)
    return tuple(reasons)
