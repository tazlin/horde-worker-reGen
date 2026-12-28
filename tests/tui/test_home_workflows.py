"""Follow the same synthetic worker through browser Home and terminal Simple."""

import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from horde_worker_regen.app_state import ExperienceLevel
from horde_worker_regen.dashboard import server
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    DownloadPhase,
    DownloadStatusSnapshot,
    ProcessSnapshot,
    WorkerConfigSummary,
    WorkerStateSnapshot,
)
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode
from tests.tui.test_experience_levels import _make_app, _screen_text

_BREAK = "Break ends Thu 14:00 EDT. Quiet hours end at 17:00 on the worker."
_PAUSED = {"maintenance_mode": True, "supervisor_paused": True}


@pytest.mark.slow
async def test_home_guidance_in_both_interfaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the visible advice and suggested actions as work, schedules and failures change."""
    playwright = pytest.importorskip("playwright.async_api")
    monkeypatch.chdir(tmp_path)
    fake, terminal = _make_app(tmp_path, level=ExperienceLevel.SIMPLE)
    fake.start()
    host = Mock(spec=AttachedWorkerSupervisor)
    host.connected = host.lifecycle_resolved = True
    host.status = SupervisorStatus.RUNNING
    host.mode = WorkerProcessMode.REAL
    host.last_fatal_error = host.availability = host.latest_snapshot = None
    host.is_alive.return_value = host.can_edit_config.return_value = True
    monkeypatch.setattr(server, "AttachedWorkerSupervisor", lambda _: host)
    monkeypatch.setattr(terminal, "_schedule_status", lambda: host.availability)
    app = web.Application()
    server.DashboardServer(("127.0.0.1", 1), config_path=tmp_path / "bridgeData.yaml").register(app)
    base = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="TestWorker", worker_version="0.0", dreamer=True),
        processes=[
            ProcessSnapshot(
                process_id=0,
                process_type="INFERENCE",
                last_process_state="WAITING_FOR_JOB",
                is_alive=True,
                is_busy=False,
            )
        ],
        seconds_since_last_pop=1,
    )
    quiet = {"last_pop_no_jobs_available": True}
    cases = [
        ({}, "", "Waiting for requests", "No action needed", None),
        (quiet, "", "Waiting for requests", "no matching image requests", None),
        (dict(quiet, pop_gate="ram_pressure"), "", "Waiting for memory", "Closing unused apps", None),
        (
            {"downloads": DownloadStatusSnapshot(phase=DownloadPhase.DOWNLOADING)},
            "",
            "Downloading models",
            "background",
            None,
        ),
        (
            {"downloads": DownloadStatusSnapshot(phase=DownloadPhase.ERROR)},
            "",
            "Download interrupted",
            "couldn't download",
            "downloads",
        ),
        ({"seconds_since_last_pop": 700}, "", "No recent check for work", "Check Insights", "insights"),
        ({"pop_gate": "no_eligible_models"}, "", "Waiting for an image model", "model selection", "insights"),
        ({"pop_gate": "large_model_limits"}, "", "Limiting image requests", "large model", None),
        (
            {
                "pop_gate": "intake_paused",
                "processes": [],
                "downloads": DownloadStatusSnapshot(phase=DownloadPhase.DOWNLOADING),
            },
            "",
            "New requests on hold",
            "download only",
            "control",
        ),
        ({"pop_gate": "no_safety_process"}, "", "Waiting for image processing", "automatically", None),
        (
            {"downloads": DownloadStatusSnapshot(phase=DownloadPhase.SCANNING)},
            "",
            "Checking model files",
            "No action needed",
            None,
        ),
        (
            {"downloads": DownloadStatusSnapshot(phase=DownloadPhase.PAUSED)},
            "",
            "Downloads paused",
            "Resume paused transfers",
            "downloads",
        ),
        (_PAUSED, "", "Contributions paused", "Choose Resume", None),
        (_PAUSED, _BREAK, "Paused by your rules", _BREAK, None),
        (
            dict(_PAUSED, self_throttle_paused=True),
            _BREAK,
            "Paused after repeated failures",
            "both the automatic cooldown and the local pause",
            "diagnostics",
        ),
        ({"in_error_backoff": True}, "", "Trying to reconnect to AI Horde", "retry automatically", "diagnostics"),
        ({"jobs_in_hand": 1, "jobs_pending_submit": 1}, "", "Working on community requests", "Sending results", None),
    ]
    async with TestServer(app) as site, playwright.async_playwright() as driver:
        try:
            browser = await driver.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Install Chromium with playwright install chromium --only-shell")
            raise
        page = await browser.new_page()
        async with terminal.run_test(size=(140, 50)) as pilot:
            for updates, reason, headline, guidance, destination in cases:
                host.availability = {"active": bool(reason), "owned": bool(reason), "reason": reason}
                host.latest_snapshot = fake.latest_snapshot = base.model_copy(
                    update={**updates, "timestamp": time.time()}
                )
                terminal._tick()
                await pilot.pause()
                await page.goto(str(site.make_url("/native")))
                await playwright.expect(page.locator("#headline")).to_have_text(headline)
                detail = await page.locator("#detail").inner_text()
                assert guidance in detail
                if reason:
                    assert reason in detail
                area = terminal.query_one("#simple-status").content_region
                rows = _screen_text(terminal).splitlines()[area.y : area.bottom]
                screen = " ".join(row[area.x : area.right].strip() for row in rows)
                assert headline in screen and detail in screen, screen
                link = page.locator("#next-step")
                if destination:
                    assert await link.is_visible()
                    assert await link.get_attribute("href") == f"/native/{destination}"
                else:
                    assert await link.is_hidden()
        await browser.close()
