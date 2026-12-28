"""The Control tab: less-common worker commands without global keybinding clutter."""

from __future__ import annotations

import time

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalGroup, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Checkbox, Input, Static

from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerStateSnapshot
from horde_worker_regen.tui.availability import AvailabilityRequest
from horde_worker_regen.tui.formatters import held_workers_phrase
from horde_worker_regen.tui.health import snapshot_is_stale
from horde_worker_regen.tui.worker_launcher import SupervisorStatus


def _maintenance_label(snapshot: WorkerStateSnapshot | None) -> str:
    """The maintenance button's label: off, on, or on for the named workers when only some are held."""
    if snapshot is None or not snapshot.worker_details_maintenance:
        return "Horde maintenance: off"
    held = held_workers_phrase(snapshot)
    return f"Horde maintenance: on ({held})" if held else "Horde maintenance: on"


class ControlView(VerticalScroll):
    """Operator controls that are important but not worth occupying global keybindings."""

    DEFAULT_CSS = """
    ControlView #control-actions {
        height: auto;
        margin-bottom: 1;
    }
    ControlView #control-actions Button {
        margin: 0 1 1 0;
        min-width: 16;
    }
    ControlView .schedule-row {
        height: auto;
    }
    ControlView .schedule-row Input {
        width: 11;
    }
    ControlView .schedule-row Button {
        min-width: 12;
    }
    ControlView #control-summary {
        height: auto;
    }
    """

    class ScheduleRequested(Message):
        """An edit to one schedule window."""

        def __init__(self, request: AvailabilityRequest) -> None:
            """Carry a validated pause request to the worker owner."""
            super().__init__()
            self.request = request

    class LimitRequested(Message):
        """A session-only image job limit."""

        def __init__(self, threads: int) -> None:
            """Carry the chosen image limit to the supervisor."""
            super().__init__()
            self.threads = threads

    class TogglePauseRequested(Message):
        """Posted when the operator asks to pause or resume local job popping."""

    class ToggleAutoStartRequested(Message):
        """Posted when the operator toggles launch-time auto-start."""

    class StartStopRequested(Message):
        """Posted when the operator asks to start or gracefully stop the worker."""

    class RestartRequested(Message):
        """Posted when the operator asks to restart the worker."""

    class ToggleServerMaintenanceRequested(Message):
        """Posted when the operator toggles horde-side maintenance."""

    def __init__(self) -> None:
        """Initialize cached state used for button labels before the first worker snapshot arrives."""
        super().__init__()
        self._quiet_fields = ("22:00", "07:00")
        self._device_fields = ("0", False, "")
        self._ceiling = 0
        self._paused = False
        self._running = False
        self._auto_start = False
        self._server_maintenance = False

    def compose(self) -> ComposeResult:
        """Lay out the action row and current control-state summary."""
        with Horizontal(id="control-actions", classes="responsive-toolbar"):
            yield Button("Start worker", id="control-start-stop", variant="primary")
            yield Button("Pause worker", id="control-pause")
            yield Button("Auto-start: off", id="control-autostart")
            yield Button("Restart", id="control-restart", variant="warning")
            yield Button("Horde maintenance", id="control-maintenance")
        yield Static(id="control-summary")
        yield Static(id="schedule-status", markup=False)
        yield Button("Clear schedule", id="legacy-clear", disabled=True)
        yield Static("Timed break in minutes (1 to 1440). Pause or Resume cancels the timer.")
        with Horizontal(classes="schedule-row responsive-toolbar"):
            yield Input("60", placeholder="Minutes", type="integer", id="break-minutes", tooltip="Minutes (1 to 1440)")
            yield Button("Start break", id="break-set")
            yield Button("End timed break", id="break-clear")
        yield Static("Daily quiet hours on worker clock (24-hour start and end). Resume skips this period.")
        with Horizontal(classes="schedule-row responsive-toolbar"):
            yield Input("22:00", id="quiet-start", tooltip="Start (HH:MM)")
            yield Input("07:00", id="quiet-end", tooltip="End (HH:MM)")
            yield Button("Set quiet hours", id="quiet-set")
            yield Button("Remove hours", id="quiet-clear")
        yield Static(id="image-limit-status")
        with Horizontal(classes="schedule-row responsive-toolbar", id="image-limit-row"):
            yield Input(placeholder="Jobs", type="integer", id="image-limit")
            yield Button("Set image limit", id="image-limit-set")
        with VerticalGroup(id="device-pauses"):
            yield Static("Automatic pauses on the worker computer. Resume skips the current conditions.")
            yield Static(id="device-status", markup=False)
            yield Checkbox("Pause on battery power", id="pause-battery")
            with Horizontal(classes="schedule-row responsive-toolbar", id="idle-row"):
                yield Input("0", type="integer", id="idle-minutes", tooltip="0 disables, 1 to 1440 minutes")
                yield Static("Minutes idle in the worker’s Windows session (0 disables)")
            yield Static("Pause while these applications run (up to 12 executable names, separated by commas)")
            yield Input(placeholder="game.exe, editor.exe", id="pause-applications")
            yield Button("Save automatic pauses", id="device-set")

    def update_view(
        self,
        snapshot: WorkerStateSnapshot | None,
        *,
        supervisor_status: SupervisorStatus,
        is_alive: bool,
        restart_attempts: int,
        auto_start: bool,
        availability: dict[str, object] | None = None,
    ) -> None:
        """Refresh button labels and the state summary from the latest app/worker state."""
        self._running = is_alive and supervisor_status is not SupervisorStatus.STOPPED
        self._paused = bool(snapshot is not None and snapshot.supervisor_paused)
        self._auto_start = auto_start
        self._server_maintenance = bool(snapshot is not None and snapshot.worker_details_maintenance)

        # A stop already draining gets its own label: the button still routes to stop (a repeat press
        # re-sends the request), but the operator is told the stop is under way rather than being offered
        # an action that reads as though nothing happened.
        if supervisor_status is SupervisorStatus.STOPPING:
            start_stop_label = "Stopping…"
        else:
            start_stop_label = "Stop worker" if self._running else "Start worker"
        self.query_one("#control-start-stop", Button).label = start_stop_label
        self.query_one("#control-pause", Button).label = "Resume worker" if self._paused else "Pause worker"
        self.query_one("#control-autostart", Button).label = f"Auto-start: {'on' if auto_start else 'off'}"
        self.query_one("#control-maintenance", Button).label = _maintenance_label(snapshot)
        self.query_one("#control-summary", Static).update(
            self._render_summary(snapshot, supervisor_status, restart_attempts),
        )

        self._update_schedule(availability, snapshot, supervisor_status is SupervisorStatus.RUNNING)

    def _update_schedule(
        self,
        schedule: dict[str, object] | None,
        snapshot: WorkerStateSnapshot | None,
        running: bool,
    ) -> None:
        a = schedule or {}
        available = bool(a.get("independent"))
        legacy = self.query_one("#legacy-clear", Button)
        legacy.display = bool(a and not available)
        legacy.disabled = not (legacy.display and (a.get("start") or a.get("until")))
        parts = [f"Worker clock {a['clock']}"] if a.get("clock") else []
        if a.get("manual") or (self._paused and not a.get("owned")):
            parts.append("Manually paused")
        self._sync_fields(a)
        until = a.get("until")
        if isinstance(until, (float, int)):
            parts.append(f"Break ends {time.strftime('%a %d %b %H:%M %Z', time.localtime(until))} (viewer time)")
        if a.get("start"):
            parts.append(f"Quiet hours {a['start']} to {a['end']}")
            if a.get("skipped"):
                parts.append("Skipping this quiet period")
        else:
            parts.append("No quiet hours")
        if a.get("error"):
            parts.append(str(a["error"]))
        self.query_one("#schedule-status", Static).update(
            " · ".join(parts) if a else "Waiting for the worker host to report schedule support."
        )
        self.query_one("#quiet-set", Button).disabled = not available
        self.query_one("#quiet-clear", Button).disabled = not (available and a.get("start"))
        self.query_one("#break-set", Button).disabled = not (
            available and running and not a.get("manual") and (not self._paused or a.get("owned"))
        )
        self.query_one("#break-clear", Button).disabled = not (available and until)
        stale = bool(snapshot and running and snapshot_is_stale(snapshot, time.time() - snapshot.timestamp))
        config = snapshot.config if snapshot and running and not stale else None
        self._ceiling = (config.max_threads_ceiling or 0) if config and config.dreamer else 0
        self.query_one("#image-limit-row").display = bool(self._ceiling)
        limit = "Waiting for a fresh image limit reading." if stale and snapshot and snapshot.config.dreamer else ""
        if config and self._ceiling:
            limit = f"Concurrent image jobs: {config.max_threads} (1 to {self._ceiling})"
            if config.temporary_image_limit:
                limit += f" · Temporary limit. Configured: {config.configured_max_threads}"
            limit += ". Changes last until restart or settings reload."
        self.query_one("#image-limit-status", Static).update(limit)

    def _sync_fields(self, schedule: dict[str, object]) -> None:
        """Load confirmed preferences without replacing edits in progress between status updates."""
        start, end = self.query_one("#quiet-start", Input), self.query_one("#quiet-end", Input)
        saved = str(schedule.get("start") or "22:00"), str(schedule.get("end") or "07:00")
        current = start.value, end.value
        if current == saved:
            self._quiet_fields = saved
        elif current == self._quiet_fields and not (start.has_focus or end.has_focus):
            start.value, end.value = self._quiet_fields = saved

        device = schedule.get("device")
        self.query_one("#device-pauses").display = isinstance(device, dict)
        if not isinstance(device, dict):
            return
        self.query_one("#idle-row").display = bool(device.get("supports_idle"))
        reasons = device.get("reasons") or []
        self.query_one("#device-status", Static).update(", ".join(reasons))
        idle = self.query_one("#idle-minutes", Input)
        battery = self.query_one("#pause-battery", Checkbox)
        apps = self.query_one("#pause-applications", Input)
        policy = (
            str(device.get("idle_minutes", 0)),
            bool(device.get("on_battery")),
            ", ".join(device.get("applications", [])),
        )
        fields = idle.value, battery.value, apps.value
        if fields == policy:
            self._device_fields = policy
        elif fields == self._device_fields and not (idle.has_focus or battery.has_focus or apps.has_focus):
            idle.value, battery.value, apps.value = self._device_fields = policy

    def _schedule_request(self, button: str) -> None:
        try:
            if button == "device-set":
                names = self.query_one("#pause-applications", Input).value.split(",")
                request = AvailabilityRequest(
                    action="device",
                    idle_minutes=int(self.query_one("#idle-minutes", Input).value),
                    on_battery=self.query_one("#pause-battery", Checkbox).value,
                    applications=tuple(name.strip() for name in names if name.strip()),
                )
                self.query_one("#idle-minutes", Input).value = str(request.idle_minutes)
                self.query_one("#pause-applications", Input).value = ", ".join(request.applications)
            elif button == "legacy-clear":
                request = AvailabilityRequest(action="clear")
            elif button == "break-set":
                request = AvailabilityRequest(
                    action="pause_for", minutes=int(self.query_one("#break-minutes", Input).value)
                )
            elif button == "quiet-set":
                request = AvailabilityRequest(
                    action="quiet",
                    start=self.query_one("#quiet-start", Input).value,
                    end=self.query_one("#quiet-end", Input).value,
                )
            elif button == "break-clear":
                request = AvailabilityRequest(action="clear_break")
            else:
                request = AvailabilityRequest(action="clear_quiet")
        except ValueError:
            warning = (
                "Use 0 to 1440 idle minutes and at most 12 executable names of up to 100 characters, without paths."
                if button == "device-set"
                else "Enter 1 to 1440 minutes or two different times in HH:MM format."
            )
            self.notify(warning, severity="warning")
            return
        self.post_message(self.ScheduleRequested(request))

    def _render_summary(
        self,
        snapshot: WorkerStateSnapshot | None,
        supervisor_status: SupervisorStatus,
        restart_attempts: int,
    ) -> Panel:
        """Render the current control posture as a compact key/value panel."""
        table = Table.grid(padding=(0, 2))
        compact = self.size.width < 64
        for _ in range(1 if compact else 2):
            table.add_column(justify="right", style="bold cyan", no_wrap=True)
            table.add_column()

        local_pause = "paused" if self._paused else "serving allowed"
        server_maintenance = "on" if self._server_maintenance else "off"
        auto_start = "on" if self._auto_start else "off"
        worker = snapshot.config.worker_display_name if snapshot is not None else "-"
        for label, value, other_label, other_value in (
            ("Worker", worker, "Supervisor", supervisor_status.value),
            ("Local pause", local_pause, "Horde maintenance", server_maintenance),
            ("Auto-start", auto_start, "Restart attempts", str(restart_attempts)),
        ):
            if compact:
                table.add_row(label, value)
                table.add_row(other_label, other_value)
            else:
                table.add_row(label, value, other_label, other_value)

        help_text = Text(
            "Pause stops new requests and lets current work finish. "
            "Horde maintenance pauses jobs being sent to the worker.",
            style="grey62",
        )
        return Panel(Group(table, help_text), title="Control state", title_align="left", border_style="grey37")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Translate button presses into app-level control messages."""
        if event.button.id in ("break-set", "break-clear", "quiet-set", "quiet-clear", "device-set", "legacy-clear"):
            self._schedule_request(event.button.id)
        elif event.button.id == "image-limit-set":
            value = self.query_one("#image-limit", Input).value
            if value.isdecimal() and len(value) < 10 and 1 <= int(value) <= self._ceiling:
                self.post_message(self.LimitRequested(int(value)))
            else:
                self.notify(f"Choose a number between 1 and {self._ceiling}.", severity="warning")
        elif event.button.id == "control-pause":
            self.post_message(self.TogglePauseRequested())
        elif event.button.id == "control-autostart":
            self.post_message(self.ToggleAutoStartRequested())
        elif event.button.id == "control-start-stop":
            self.post_message(self.StartStopRequested())
        elif event.button.id == "control-restart":
            self.post_message(self.RestartRequested())
        elif event.button.id == "control-maintenance":
            self.post_message(self.ToggleServerMaintenanceRequested())
