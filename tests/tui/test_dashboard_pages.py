"""The native dashboard's page table agrees with the code and templates that read it."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from horde_worker_regen.dashboard import live_state, operations, server
from horde_worker_regen.dashboard.pages import PAGES, TOOL_PAGES, NavSection, Page, navigation
from horde_worker_regen.dashboard.wording import humanize
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkLedgerStage
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode


def test_every_page_has_a_template_and_a_place() -> None:
    """A page added to the table without its template, or left out of the navigation, fails here."""
    assert set(PAGES) == set(Page)
    for spec in PAGES.values():
        assert (server.TEMPLATES / spec.template).is_file(), spec.page
        assert spec.title and spec.nav_label and spec.summary.endswith("."), spec.page
    listed = [spec.page for _section, _heading, specs in navigation() for spec in specs]
    unlisted = [spec.page for spec in PAGES.values() if spec.section is NavSection.UNLISTED]
    assert sorted(listed + unlisted) == sorted(Page)
    assert len(set(listed)) == len(listed)


def test_tool_pages_match_their_views_and_commands() -> None:
    """Each tool page has a view, and each command belongs to a page that accepts commands."""
    assert set(TOOL_PAGES) == set(operations._VIEWS)
    commanded = {page for page, _action in operations._COMMANDS} | {Page.BENCHMARK}
    assert commanded == {spec.page for spec in PAGES.values() if spec.has_commands}


def test_browser_tasks_have_terminal_destinations() -> None:
    """Require a terminal path for new browser pages and registered commands, alongside workflow tests."""
    from horde_worker_regen.tui.app import HordeWorkerTUI as Terminal

    guide = Path(__file__).resolve().parents[2] / "docs" / "reference" / "dashboard-parity.md"
    rows = re.findall(r"^\| `([a-z]+)` \| ([^|]+) \|", guide.read_text(encoding="utf-8"), re.MULTILINE)
    assert {page for page, destination in rows if destination.strip()} == set(Page)
    controls = {
        "start": Terminal.action_start_stop_worker,
        "stop": Terminal.action_start_stop_worker,
        "pause": Terminal.action_toggle_pause,
        "resume": Terminal.action_toggle_pause,
        "maintenance_on": Terminal.action_toggle_server_maintenance,
        "maintenance_off": Terminal.action_toggle_server_maintenance,
    }
    assert set(controls) == set(live_state.NativeDashboardAction)
    controls.update(
        {
            "auto_on": Terminal.action_toggle_autostart,
            "auto_off": Terminal.action_toggle_autostart,
            "restart": Terminal.action_restart_worker,
            "reload": Terminal.action_reload_config,
            "download_only": Terminal.on_downloads_view_downloads_only_hold_requested,
            "go_live": Terminal.on_downloads_view_go_live_requested,
        }
    )
    downloads = {
        "choices": Terminal.on_downloads_view_download_picker_requested,
        "fetch": Terminal.on_downloads_view_download_picker_requested,
        "pause": Terminal.action_toggle_download_pause,
        "resume": Terminal.action_toggle_download_pause,
        "rate": Terminal.on_downloads_view_rate_limit_requested,
        "policy": Terminal.on_downloads_view_priority_policy_toggle_requested,
    }
    mapped = {
        Page.CONTROL: controls,
        Page.DOWNLOADS: downloads,
        Page.STATS: dict.fromkeys(("export_on", "export_off"), Terminal.on_stats_view_export_toggled),
    }
    for page, action in operations._COMMANDS:
        assert page in mapped and callable(mapped[page].get(action)), (page, action)


def test_every_request_stage_has_plain_wording() -> None:
    """Home reads its stage wording from this table, so a stage added to the worker needs an entry."""
    assert set(live_state.STAGE_LABELS) == set(WorkLedgerStage)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("oldest_first", "Oldest first"),
        ("image_generation", "Image generation"),
        ("gpu_memory", "GPU memory"),
        ("post-process", "Post process"),
        (WorkLedgerStage.POST_PROCESSING, "Post processing"),
        (None, "—"),
        ("", "—"),
    ],
)
def test_humanize(value: object, expected: str) -> None:
    """Identifiers read as words, acronyms keep their capitals and a missing value is a dash."""
    assert humanize(value) == expected


@pytest.fixture
def dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[web.Application, Mock, Path]:
    """Mount the dashboard on a stopped, file-confirmed host double, in an empty working directory."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "bridgeData.yaml"
    path.write_text("api_key: secret-key-value\ndreamer_name: Example\n", encoding="utf-8")
    host = Mock(spec=AttachedWorkerSupervisor)
    host.connected = host.lifecycle_resolved = True
    host.status = SupervisorStatus.STOPPED
    host.mode = WorkerProcessMode.REAL
    host.latest_snapshot = host.last_fatal_error = host.availability = None
    host.is_alive.return_value = False
    host.can_edit_config.return_value = True
    monkeypatch.setattr(server, "AttachedWorkerSupervisor", lambda _: host)
    app = web.Application()
    server.DashboardServer(("127.0.0.1", 1), config_path=path).register(app)
    return app, host, path


async def test_help_opens_for_any_host_and_offers_the_bundle_only_with_files(
    dashboard: tuple[web.Application, Mock, Path],
) -> None:
    """Help opens in every host state, and its support bundle button is shown only when Logs can open."""
    app, host, _path = dashboard
    async with TestClient(TestServer(app)) as client:
        page = await client.get("/native/help")
        assert page.status == 200
        assert 'id="make-bundle"' in await page.text()
        host.can_edit_config.return_value = False
        html = await (await client.get("/native/help")).text()
        assert '<div data-page="logs" hidden' in html
        host.lifecycle_resolved = False
        assert (await client.get("/native/help")).status == 200


async def test_support_bundle_is_built_redacted_and_only_its_own_file_downloads(
    dashboard: tuple[web.Application, Mock, Path],
) -> None:
    """The bundle route writes a redacted zip beside the worker and serves only files that it created."""
    app, host, path = dashboard
    logs = path.parent / "logs"
    logs.mkdir()
    (logs / "bridge.log").write_text(
        "2026-01-01 00:00:00.000 | INFO     | worker:start:1 - using key secret-key-value\n", encoding="utf-8"
    )
    async with TestClient(TestServer(app)) as client:
        html = await (await client.get("/native/help")).text()
        token = html.split('name="csrf" content="')[1].split('"')[0]
        headers = {"Origin": str(client.make_url("/")).rstrip("/"), "X-Horde-CSRF": token}
        assert (await client.post("/native/api/support-bundle", json={})).status == 403
        created = await client.post("/native/api/support-bundle", headers=headers, json={})
        assert created.status == 200, await created.text()
        summary = await created.json()
        bundle = path.parent / summary["name"]
        assert bundle.is_file() and summary["folder"] == str(path.parent.resolve())
        with zipfile.ZipFile(bundle) as archive:
            text = b"".join(archive.read(name) for name in archive.namelist())
        assert b"secret-key-value" not in text

        download = await client.get("/native/api/support-bundle/" + summary["name"])
        assert download.status == 200
        assert "attachment" in download.headers["Content-Disposition"]
        (path.parent / "horde_support_20200101_000000.zip").write_bytes(b"not ours")
        assert (await client.get("/native/api/support-bundle/horde_support_20200101_000000.zip")).status == 404
        assert (await client.get("/native/api/support-bundle/bridgeData.yaml")).status == 404

        host.can_edit_config.return_value = False
        assert (await client.post("/native/api/support-bundle", headers=headers, json={})).status == 403
        assert (await client.get("/native/api/support-bundle/" + summary["name"])).status == 403
