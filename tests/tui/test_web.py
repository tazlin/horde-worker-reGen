"""Tests for the web launcher's wiring: the served command must attach sessions to the worker host."""

from __future__ import annotations

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import textual_serve.server
from aiohttp.test_utils import TestClient, TestServer
from textual import events
from textual._xterm_parser import XTermParser

from horde_worker_regen.app_state import AppStateStore
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerFatalConfigError
from horde_worker_regen.run_worker import WorkerLaunchOptions
from horde_worker_regen.tui import socket_protocol as sp
from horde_worker_regen.tui import web
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.web import _rewrite_page_origin
from horde_worker_regen.tui.worker_host import WorkerHost
from horde_worker_regen.tui.worker_launcher import WorkerProcessMode, WorkerSupervisor


@pytest.fixture(autouse=True)
def _isolated_dashboard_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run each launcher test from a directory with no bridgeData.yaml.

    ``main`` resolves the bind address from the config file in the working directory, so a checkout whose
    own bridgeData.yaml binds the network would otherwise send these tests down the serve path (spawning
    a worker host) instead of the branch under test. Tests that want configured values pass an explicit
    path, which this does not affect.
    """
    monkeypatch.chdir(tmp_path)


def test_served_command_attaches_to_host() -> None:
    """The per-session dashboard command points at the host socket and includes the worker mode."""
    args = web._parse_args(["--process-mode", "fake"])
    command = web._build_served_command(args, 7717, remote_exposed=False)
    # Invoked via ``python -m`` so cmd.exe cannot shadow it with the repo's horde-worker.cmd launcher.
    assert command.startswith(f'"{sys.executable}" -m horde_worker_regen.tui.app ')
    assert "--attach 127.0.0.1:7717" in command
    assert "--process-mode fake" in command


async def test_desktop_shortcut_reopens_bound_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second shortcut must open the live server, never start another or stop a running worker."""
    server = web._build_server(
        "ignored",
        host="127.0.0.1",
        port=8000,
        title="Test",
        host_address=("127.0.0.1", 0),
        session_processes=web._DashboardSessionProcesses(),
        dashboard="native",
    )
    marker = Path("bin") / f"desktop-{'e' * 32}.ready"
    marker.parent.mkdir(exist_ok=True)
    monkeypatch.setenv("HORDE_WORKER_DESKTOP", "e" * 32)
    monkeypatch.setattr(web, "_is_graphical_environment", lambda: True)
    monkeypatch.setattr(web, "_query_host_status", lambda addr: {"worker_running": True})
    opened = []
    monkeypatch.setattr(web, "_open_dashboard", lambda url, **kwargs: opened.append(url) or True)
    monkeypatch.setattr(web, "_spawn_host", lambda *args: pytest.fail("existing launcher must be reused"))
    async with TestServer(await server._make_app()) as live:
        await asyncio.to_thread(web.main, ["--port", str(live.port)])
        assert opened == [f"http://127.0.0.1:{live.port}/open"]
        assert marker.read_text() == "opened"


async def test_desktop_first_start_waits_for_host_and_provides_a_manual_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """If no browser can open, leave the started server available and give the user the working address."""
    server = web._build_server(
        "ignored",
        host="127.0.0.1",
        port=8000,
        title="Test",
        host_address=("127.0.0.1", 0),
        session_processes=web._DashboardSessionProcesses(),
        dashboard="native",
    )
    marker = Path("desktop.ready")
    statuses = iter([None, {"worker_running": False}])
    monkeypatch.setattr(web, "_query_host_status", lambda addr: next(statuses))
    monkeypatch.setattr(web, "_open_dashboard", lambda url, **kwargs: False)
    monkeypatch.setattr(server, "request_threadsafe_exit", lambda: pytest.fail("server should stay up"))
    async with TestServer(await server._make_app()) as live:
        assert live.port is not None
        await asyncio.to_thread(
            web._desktop_wait, marker, "127.0.0.1", live.port, ("127.0.0.1", 0), threading.Event(), server
        )
        assert f"http://127.0.0.1:{live.port}/open" in marker.read_text()
        assert not marker.with_suffix(".tmp").exists()


def test_desktop_shortcut_refuses_hidden_network_exposure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A desktop shortcut must never hide a warning about unauthenticated network access."""
    marker = Path("bin") / f"desktop-{'a' * 32}.ready"
    marker.parent.mkdir(exist_ok=True)
    monkeypatch.setenv("HORDE_WORKER_DESKTOP", "a" * 32)
    monkeypatch.setattr(web, "_spawn_host", lambda *args: pytest.fail("unexpected network server"))
    web.main(["--host", "0.0.0.0"])
    assert marker.read_text() == "console"


def test_desktop_timeout_reports_an_action_before_stopping(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed start must never look like a successful exit with code zero."""
    marker = Path("desktop.ready")
    monkeypatch.setattr(web, "_HOST_WATCH_STARTUP_GRACE_SECONDS", 0)
    server = Mock()
    web._desktop_wait(marker, "127.0.0.1", 0, ("127.0.0.1", 0), threading.Event(), server)
    assert "open AI Horde Worker again" in marker.read_text()
    server.request_threadsafe_exit.assert_called_once()


@pytest.mark.parametrize("greeting_id", ["ours", "competing", None])
def test_launcher_shutdown_only_asks_its_own_host(greeting_id: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A launcher losing a bind race cannot shut down the winner, even if its own child is still exiting."""
    child = Mock()
    child.poll.return_value = None
    client, host = socket.socketpair()
    with client, host:
        host.settimeout(1)
        monkeypatch.setattr(web.socket, "create_connection", lambda *args, **kwargs: client)
        sp.send_frame(host, sp.hello_message(greeting_id))
        web._shutdown_host(child, ("127.0.0.1", 0), "ours")
        assert sp.recv_frame(host) == (sp.lifecycle_message(sp.LIFECYCLE_SHUTDOWN) if greeting_id == "ours" else None)
        child.wait.assert_called_once()
        child.terminate.assert_not_called()


def test_local_auto_start_runs_once_on_launch_and_never_when_switching_views() -> None:
    """Opening another dashboard must leave a deliberately stopped worker stopped."""
    args = web._parse_args(["--dashboard", "native", "--process-mode", "fake"])
    assert not web._host_auto_start(args, local=True)
    AppStateStore().set_auto_start_worker(True)
    assert web._host_auto_start(args, local=True)
    assert "--host-manages-auto-start" in web._build_served_command(args, 7717, remote_exposed=False)
    assert not web._host_auto_start(web._parse_args([]), local=True)  # Missing real worker configuration
    assert not web._host_auto_start(args, local=False)
    args.no_browser = True
    assert not web._host_auto_start(args, local=True)


@pytest.mark.parametrize("dashboard", [None, "native", "textual"])
@pytest.mark.parametrize("host", ["127.0.0.1", "192.0.2.1"])
async def test_tray_redirect_uses_launch_override_before_preference(dashboard: str | None, host: str) -> None:
    """The stored preference applies immediately and explicit launch overrides never rewrite it."""
    server = web._build_server(
        "ignored",
        host=host,
        port=8000,
        title="Test",
        host_address=("127.0.0.1", 0),
        session_processes=web._DashboardSessionProcesses(),
        dashboard=dashboard,
    )
    async with TestClient(TestServer(await server._make_app())) as client:
        response = await client.get("/open", allow_redirects=False)
        assert response.headers["Location"] == ("/native" if dashboard == "native" else "/")
        AppStateStore().set_browser_dashboard("native")
        response = await client.get("/open", allow_redirects=False)
        assert response.headers["Location"] == ("/" if dashboard == "textual" else "/native")
        assert AppStateStore().load().browser_dashboard == "native"


def test_host_config_identity_and_fatal_error_survive_attach(monkeypatch: pytest.MonkeyPatch) -> None:
    """An old host, file mismatch, fake worker or environment source must never authorize native edits."""
    monkeypatch.setattr(AttachedWorkerSupervisor, "_read_loop", lambda self: None)
    client = AttachedWorkerSupervisor(("127.0.0.1", 0))
    sock = Mock()
    client._socket = sock
    sock.getpeername.return_value = ("192.0.2.1", 9000)
    path = Path("bridgeData.yaml")
    supervisor = WorkerSupervisor(WorkerLaunchOptions())
    supervisor.last_fatal_error = WorkerFatalConfigError(title="Worker name problem", detail="Name in use.")
    host = WorkerHost(supervisor)
    frame = host._status_message()
    client._apply(frame)
    assert client.remote_peer
    assert not client.can_edit_config(path)
    sock.getpeername.return_value = ("127.0.0.1", 9000)
    client._apply({**frame, "host_started": 0.1})
    assert not client.can_edit_config(path)
    client._apply({**frame, "host_pid": None})
    assert not client.can_edit_config(path)
    frame["public_worker_names"] = ["Garden", "Orchard"]
    client._apply(frame)
    assert client.public_worker_names == ("Garden", "Orchard")
    assert client.confirmed_local
    assert client.can_edit_config(path)
    assert not client.can_edit_config(Path("different.yaml"))
    assert client.last_fatal_error == supervisor.last_fatal_error
    client._mark_disconnected()
    assert not client.public_worker_names
    assert not client.confirmed_local
    assert not client.can_edit_config(path)
    assert client.last_fatal_error is None
    frame.pop("protocol_version")
    frame.pop("fatal_error")
    client._apply(frame)
    assert not client.can_edit_config(path)
    assert client.last_fatal_error is None
    for other in (
        WorkerSupervisor(WorkerLaunchOptions(load_config_from_env_vars=True)),
        WorkerSupervisor(WorkerLaunchOptions(), mode=WorkerProcessMode.FAKE),
    ):
        client._apply(WorkerHost(other)._status_message())
        assert not client.can_edit_config(path)


def test_served_command_forwards_config() -> None:
    """A configured bridgeData path is forwarded (quoted) to the dashboard sessions."""
    args = web._parse_args(["--config", "my config.yaml"])
    command = web._build_served_command(args, 9000, remote_exposed=False)
    assert '--config "my config.yaml"' in command


def test_served_command_marks_sessions_exposed_only_when_bound_off_loopback() -> None:
    """The credential-withholding flag reaches the dashboard exactly when the bind is not loopback."""
    args = web._parse_args([])
    assert "--remote-exposed" not in web._build_served_command(args, 7717, remote_exposed=False)
    assert "--remote-exposed" in web._build_served_command(args, 7717, remote_exposed=True)


def test_host_port_resolution_prefers_flag_then_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host-port resolution is flag, then environment, then the protocol default."""
    monkeypatch.delenv("HORDE_WORKER_HOST_PORT", raising=False)
    assert web._resolve_host_port(None) == sp.DEFAULT_HOST_PORT
    monkeypatch.setenv("HORDE_WORKER_HOST_PORT", "9999")
    assert web._resolve_host_port(None) == 9999
    assert web._resolve_host_port(1234) == 1234


def test_web_host_defaults_to_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    """The web server binds loopback by default and honours an explicit override."""
    monkeypatch.delenv("HORDE_WORKER_WEB_HOST", raising=False)
    assert web._resolve_host(None, {}) == "127.0.0.1"
    assert web._resolve_host("0.0.0.0", {}) == "0.0.0.0"


def test_bind_resolution_prefers_flag_then_env_then_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host and port each fall back flag, environment, bridge data, default, in that order."""
    monkeypatch.delenv("HORDE_WORKER_WEB_HOST", raising=False)
    monkeypatch.delenv("HORDE_WORKER_WEB_PORT", raising=False)
    config = {web.CONFIG_HOST_KEY: "10.0.0.5", web.CONFIG_PORT_KEY: 9001}

    assert web._resolve_host(None, config) == "10.0.0.5"
    assert web._resolve_port(None, config) == 9001

    monkeypatch.setenv("HORDE_WORKER_WEB_HOST", "192.168.1.2")
    monkeypatch.setenv("HORDE_WORKER_WEB_PORT", "9500")
    assert web._resolve_host(None, config) == "192.168.1.2"
    assert web._resolve_port(None, config) == 9500

    assert web._resolve_host("0.0.0.0", config) == "0.0.0.0"
    assert web._resolve_port(8123, config) == 8123


def test_unusable_configured_port_falls_back_to_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The launcher reads the YAML without a schema, so a nonsense port is reported and ignored."""
    monkeypatch.delenv("HORDE_WORKER_WEB_PORT", raising=False)
    assert web._resolve_port(None, {web.CONFIG_PORT_KEY: "not a port"}) == web.DEFAULT_PORT


def test_dashboard_config_is_empty_when_the_file_is_absent(tmp_path: Path) -> None:
    """A missing bridgeData.yaml leaves every dashboard setting at its default rather than failing."""
    assert web._load_dashboard_config(str(tmp_path / "absent.yaml")) == {}


def test_dashboard_config_reads_the_bind_keys(tmp_path: Path) -> None:
    """The bind keys are read straight from the YAML, without going through reGenBridgeData."""
    config_path = tmp_path / "bridgeData.yaml"
    config_path.write_text(f"{web.CONFIG_HOST_KEY}: 0.0.0.0\n{web.CONFIG_PORT_KEY}: 8080\n", encoding="utf-8")

    loaded = web._load_dashboard_config(str(config_path))

    assert web._resolve_host(None, loaded) == "0.0.0.0"
    assert web._resolve_port(None, loaded) == 8080


def test_mobile_fit_injects_viewport_and_font_sizing_into_the_served_page() -> None:
    """The served page gains phone sizing, scrolling, and opt-in keyboard handling."""
    template = Path(textual_serve.server.__file__).parent / "templates" / "app_index.html"
    rewritten = web._inject_mobile_fit(template.read_text(encoding="utf-8"))

    assert 'name="viewport"' in rewritten
    assert 'href="/native"' in rewritten
    assert rewritten.index('name="viewport"') < rewritten.index("</head>")
    # The script must land before the page's own window.onload handler builds the terminal from it.
    assert "dataset.fontSize" in rewritten
    assert rewritten.index("dataset.fontSize") < rewritten.index("</body>")
    assert "touchmove" in rewritten
    assert 'new WheelEvent("wheel"' in rewritten
    assert "touch-action: pinch-zoom" in rewritten
    assert "100dvh" in rewritten
    assert "window.visualViewport" in rewritten
    assert "height - keyboardRailHeight" in rewritten
    assert "mobileControlsEnabled = coarsePointer && window.innerWidth <= 700" in rewritten
    assert 'mobileDock.id = "mobile-controls-dock"' in rewritten
    assert 'paletteButton.id = "mobile-palette-button"' in rewritten
    assert 'paletteButton.textContent = "☰"' in rewritten
    assert 'dispatchTerminalKey("ArrowDown", "ArrowDown", 40' in rewritten
    assert 'tabsButton.id = "mobile-tabs-toggle"' in rewritten
    assert 'tabsButton.textContent = "▴"' in rewritten
    assert 'mainTabsVisible ? "▴" : "▾"' in rewritten
    assert 'tabsButton.classList.toggle("-enabled", mainTabsVisible)' in rewritten
    assert 'keyboardButton.id = "mobile-keyboard-toggle"' in rewritten
    assert "viewportTop + viewportHeight - keyboardRailHeight" in rewritten
    assert 'dispatchTerminalKey("ArrowUp", "ArrowUp", 38' in rewritten
    assert 'textarea.inputMode = keyboardEnabled ? "text" : "none"' in rewritten
    assert "textarea.readOnly = !keyboardEnabled" in rewritten
    assert 'touchAxis = totalX > totalY * 1.2 ? "horizontal" : "vertical"' in rewritten
    assert "touchWheelRemainder / 12" in rewritten
    assert 'horizontalSwipeSent = touchAxis === "horizontal"' in rewritten
    assert "deltaMode: WheelEvent.DOM_DELTA_LINE" in rewritten
    assert 'var key = direction > 0 ? "ArrowRight" : "ArrowLeft"' in rewritten
    assert "textarea.dispatchEvent(new KeyboardEvent(type" in rewritten
    assert "moveTouchedTab(wheelSteps)" in rewritten
    assert "var configStrip = terminalRow >= 6" in rewritten
    assert "shift: configStrip" in rewritten
    assert "ctrlKey: false" in rewritten
    assert 'shiftKey: touchAxis === "horizontal"' not in rewritten


@pytest.mark.parametrize(
    ("sequence", "key"),
    [
        ("\x1b[1;7D", "alt+ctrl+left"),
        ("\x1b[1;7C", "alt+ctrl+right"),
        ("\x1b[1;8D", "alt+ctrl+shift+left"),
        ("\x1b[1;8C", "alt+ctrl+shift+right"),
        ("\x1b[1;8A", "alt+ctrl+shift+up"),
        ("\x1b[1;8B", "alt+ctrl+shift+down"),
    ],
)
def test_swipe_modified_arrows_match_textual_binding_names(sequence: str, key: str) -> None:
    """The escape sequences emitted by bundled xterm parse to the app's hidden swipe bindings."""
    messages = list(XTermParser().feed(sequence))
    assert [(message.key, message.character) for message in messages if isinstance(message, events.Key)] == [
        (key, None)
    ]


def test_wildcard_bind_page_addresses_the_client_own_origin() -> None:
    """A page served from 0.0.0.0 must not tell the browser to open a websocket back to 0.0.0.0.

    That address is not routable from anywhere, so the session never opens and the browser sits on the
    splash screen. The rewrite points every URL at the address the request actually arrived on.
    """
    served = '<a href="http://0.0.0.0:8009/x">y</a> ws="ws://0.0.0.0:8009/ws"'
    rewritten = _rewrite_page_origin(
        served,
        served_origin="http://0.0.0.0:8009",
        client_origin="http://192.168.1.7:8009",
    )

    assert "0.0.0.0" not in rewritten
    assert 'ws="ws://192.168.1.7:8009/ws"' in rewritten
    assert 'href="http://192.168.1.7:8009/x"' in rewritten


def test_page_origin_is_left_alone_when_it_already_matches_the_client() -> None:
    """A loopback or explicitly-addressed bind is already routable, so nothing is rewritten."""
    served = 'ws="ws://127.0.0.1:8000/ws"'
    assert (
        _rewrite_page_origin(served, served_origin="http://127.0.0.1:8000", client_origin="http://127.0.0.1:8000")
        == served
    )


def test_mobile_fit_leaves_unrecognised_markup_alone() -> None:
    """A template without the insertion points is passed through, so upstream drift degrades quietly."""
    assert web._inject_mobile_fit("<p>not the page</p>") == "<p>not the page</p>"


async def test_server_registers_native_companion_routes() -> None:
    """The basic HTML client shares the launcher without replacing textual-serve's default route."""
    server = web._build_server(
        "ignored-test-command",
        host="127.0.0.1",
        port=8000,
        title="Test",
        host_address=("127.0.0.1", 7717),
        session_processes=web._DashboardSessionProcesses(),
    )
    app = await server._make_app()
    paths = {resource.canonical for resource in app.router.resources()}

    assert "/" in paths
    assert "/ws" in paths
    assert "/native" in paths
    assert "/native/api/state" in paths
    assert "/native/api/action" in paths


def test_app_window_is_the_default_browser_is_opt_in() -> None:
    """The borderless app window is the default; --browser opts back into a normal tab."""
    assert web._parse_args([]).browser is False
    assert web._parse_args(["--browser"]).browser is True


def test_session_reaper_targets_only_registered_session_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bounded fallback cannot rediscover and kill a browser merely because it is a launcher child."""
    assigned: list[int] = []
    killed: list[tuple[int, float]] = []

    class _FakeJob:
        def assign(self, pid: int | None) -> bool:
            if pid is not None:
                assigned.append(pid)
            return True

    class _FakeProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def create_time(self) -> float:
            return {101: 10.0, 202: 20.0}[self.pid]

    monkeypatch.setattr(web, "WorkerJobObject", _FakeJob)
    monkeypatch.setattr(web.psutil, "Process", _FakeProcess)
    monkeypatch.setattr(
        web,
        "kill_process_tree",
        lambda pid, *, grace_seconds: killed.append((pid, grace_seconds)),
    )

    sessions = web._DashboardSessionProcesses()
    sessions.register(101)
    # PID 202 represents the browser. It may be a real launcher descendant, but it was not created by
    # textual-serve and is therefore intentionally absent from the ownership registry.
    assert sessions.terminate_all() == [101]
    assert assigned == [101]
    assert killed == [(101, web._DASHBOARD_SESSION_KILL_GRACE_SECONDS)]


def test_session_reaper_rejects_a_reused_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """A session PID now owned by a different process is left untouched."""
    create_time = 10.0
    killed: list[int] = []

    class _FakeJob:
        def assign(self, pid: int | None) -> bool:
            return True

    class _FakeProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def create_time(self) -> float:
            return create_time

    monkeypatch.setattr(web, "WorkerJobObject", _FakeJob)
    monkeypatch.setattr(web.psutil, "Process", _FakeProcess)
    monkeypatch.setattr(web, "kill_process_tree", lambda pid, *, grace_seconds: killed.append(pid))
    sessions = web._DashboardSessionProcesses()
    sessions.register(101)
    create_time = 99.0

    assert sessions.terminate_all() == []
    assert killed == []


def test_launcher_wind_down_prefers_graceful_server_exit() -> None:
    """A responsive server closes its WebSockets and sessions without invoking the reap fallback."""
    calls: list[str] = []

    class _Server:
        def request_threadsafe_exit(self) -> None:
            calls.append("request")

        def wait_stopped(self, timeout: float) -> bool:
            calls.append(f"wait:{timeout}")
            return True

    class _Sessions:
        def terminate_all(self) -> list[int]:
            calls.append("terminate")
            return []

    web._wind_down_launcher(_Server(), _Sessions(), graceful_timeout=0.25)  # type: ignore[arg-type]

    assert calls == ["request", "wait:0.25"]


def test_launcher_wind_down_reaps_owned_sessions_after_timeout() -> None:
    """A wedged Textual session is precisely reaped and cannot remain orphaned indefinitely."""
    calls: list[str] = []
    stopped = iter((False, True))

    class _Server:
        def request_threadsafe_exit(self) -> None:
            calls.append("request")

        def wait_stopped(self, timeout: float) -> bool:
            calls.append(f"wait:{timeout}")
            return next(stopped)

    class _Sessions:
        def terminate_all(self) -> list[int]:
            calls.append("terminate")
            return [101]

    web._wind_down_launcher(_Server(), _Sessions(), graceful_timeout=0.25)  # type: ignore[arg-type]

    assert calls == [
        "request",
        "wait:0.25",
        "terminate",
        f"wait:{web._DASHBOARD_SESSION_KILL_GRACE_SECONDS}",
    ]


def test_launcher_wind_down_has_a_final_bound_after_session_reap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even a server that stays wedged after its sessions die cannot linger indefinitely."""
    exit_codes: list[int] = []

    class _Server:
        def request_threadsafe_exit(self) -> None:
            pass

        def wait_stopped(self, timeout: float) -> bool:
            return False

    class _Sessions:
        def terminate_all(self) -> list[int]:
            return [101]

    monkeypatch.setattr(web.os, "_exit", exit_codes.append)
    web._wind_down_launcher(_Server(), _Sessions(), graceful_timeout=0.0)  # type: ignore[arg-type]

    assert exit_codes == [0]


def test_chromium_app_command_none_when_no_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no Chromium browser anywhere, app-mode is unavailable (caller falls back to a tab)."""
    monkeypatch.setattr(web.shutil, "which", lambda name: None)
    monkeypatch.setattr(web.os.path, "isfile", lambda path: False)
    assert web._chromium_app_command("http://127.0.0.1:8000") is None


def test_chromium_app_command_builds_app_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """A discovered browser is launched with --app=URL for a borderless window."""
    sentinel = "/opt/chromium/chromium"
    monkeypatch.setattr(web.shutil, "which", lambda name: sentinel if name == "chromium" else None)
    monkeypatch.setattr(web.os.path, "isfile", lambda path: path == sentinel)
    command = web._chromium_app_command("http://127.0.0.1:8000")
    assert command == [sentinel, "--app=http://127.0.0.1:8000"]


def test_open_app_window_false_without_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """_open_app_window reports failure (no launch) when no browser command is found."""
    monkeypatch.setattr(web, "_chromium_app_command", lambda url: None)
    assert web._open_app_window("http://127.0.0.1:8000") is False


def test_open_app_window_launches_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """A found browser command is launched and reported as success."""
    launched: list[list[str]] = []
    monkeypatch.setattr(web, "_chromium_app_command", lambda url: ["browser", f"--app={url}"])
    monkeypatch.setattr(web.subprocess, "Popen", lambda command: launched.append(command))
    assert web._open_app_window("http://127.0.0.1:8000") is True
    assert launched == [["browser", "--app=http://127.0.0.1:8000"]]


def test_open_dashboard_prefers_app_window_then_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dashboard opens as an app window when possible, else in the default browser."""
    opened: list[str] = []
    monkeypatch.setattr(web.webbrowser, "open", lambda url: opened.append(url))

    monkeypatch.setattr(web, "_open_app_window", lambda url: True)
    web._open_dashboard("http://x", app_window=True)
    assert opened == []  # app window handled it; no browser tab

    monkeypatch.setattr(web, "_open_app_window", lambda url: False)
    web._open_dashboard("http://x", app_window=True)
    assert opened == ["http://x"]  # fell back to a tab

    web._open_dashboard("http://y", app_window=False)
    assert opened == ["http://x", "http://y"]  # --browser always uses a tab


def test_graphical_environment_true_on_windows_and_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows and macOS always have a window server, so a browser can be opened."""
    monkeypatch.setattr(web.sys, "platform", "win32")
    assert web._is_graphical_environment() is True
    monkeypatch.setattr(web.sys, "platform", "darwin")
    assert web._is_graphical_environment() is True


def test_graphical_environment_linux_needs_a_display(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Linux a browser needs an X11 or Wayland display; neither set is headless."""
    monkeypatch.setattr(web.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert web._is_graphical_environment() is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert web._is_graphical_environment() is True


def test_main_falls_back_to_terminal_when_headless_with_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """A no-display box with a real terminal runs the in-terminal TUI instead of serving a browser."""
    monkeypatch.setattr(web, "_is_graphical_environment", lambda: False)
    monkeypatch.setattr(web.sys.stdout, "isatty", lambda: True)
    captured: list[list[str]] = []
    monkeypatch.setattr(web, "_run_terminal_fallback", lambda args: captured.append([args.process_mode]))

    web.main(["--process-mode", "fake"])

    assert captured == [["fake"]]


def test_main_refuses_when_headless_with_no_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """No display and no terminal means the dashboard cannot be shown, so exit with guidance."""
    monkeypatch.setattr(web, "_is_graphical_environment", lambda: False)
    monkeypatch.setattr(web.sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(web, "_run_terminal_fallback", lambda args: pytest.fail("must not run the terminal TUI"))

    with pytest.raises(SystemExit) as exc_info:
        web.main([])

    assert exc_info.value.code == 1


def test_main_serves_anyway_when_lan_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Binding the LAN (--host) is explicit serve intent, so the headless fallback is skipped."""
    monkeypatch.setattr(web, "_is_graphical_environment", lambda: False)
    monkeypatch.setattr(web.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(web, "_run_terminal_fallback", lambda args: pytest.fail("must not fall back when LAN-bound"))
    monkeypatch.setattr(web, "_host_running", lambda address: True)
    monkeypatch.setattr(web, "_announce_dashboard_port", lambda address, port: None)
    monkeypatch.setattr(web, "_schedule_dashboard_open", lambda *a, **k: None)

    served: list[str] = []

    class _FakeServer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def serve(self, debug: bool = False) -> None:
            served.append("served")

    import textual_serve.server

    monkeypatch.setattr(textual_serve.server, "Server", _FakeServer)

    web.main(["--host", "0.0.0.0", "--no-browser"])

    assert served == ["served"]


def _host_watcher_alive() -> bool:
    """Whether a host-liveness watcher thread is currently running."""
    return any(thread.name == "host-liveness-watch" and thread.is_alive() for thread in threading.enumerate())


def test_main_stops_host_watcher_so_its_leash_cannot_kill_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ``serve()`` returns, ``main`` must stop the liveness watcher so its shutdown leash never fires late.

    Left running after the launcher unwinds (a non-blocking ``serve()``, as here and under any test exercising
    ``main``), the daemon watcher could later conclude the absent host is gone and act on an unrelated,
    still-running lifecycle. Binding it to the launcher's lifetime must both stop the thread and suppress the
    leash on a deliberate unwind.
    """
    monkeypatch.setattr(web, "_is_graphical_environment", lambda: True)
    # No host is spawned and nothing listens on the port, so without the lifetime binding the watcher would
    # exhaust its grace and fire the leash after main() has already returned.
    monkeypatch.setattr(web, "_host_running", lambda address: True)
    monkeypatch.setattr(web, "_announce_dashboard_port", lambda address, port: None)
    monkeypatch.setattr(web, "_schedule_dashboard_open", lambda *a, **k: None)

    wound_down = threading.Event()
    monkeypatch.setattr(web, "_wind_down_launcher", wound_down.set)

    class _FakeServer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def serve(self, debug: bool = False) -> None:
            pass

    import textual_serve.server

    monkeypatch.setattr(textual_serve.server, "Server", _FakeServer)

    web.main(["--no-browser"])

    # main() joins the watcher on unwind, so it should already be gone; allow a brief margin regardless.
    deadline = time.time() + 5.0
    while time.time() < deadline and _host_watcher_alive():
        time.sleep(0.05)

    assert not _host_watcher_alive(), (
        "the host-liveness watcher outlived the launcher; it could later kill the process"
    )
    assert not wound_down.is_set(), "the launcher's shutdown leash fired during a deliberate unwind"
