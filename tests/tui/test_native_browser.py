"""Exercise the volunteer workflow through aiohttp and a real browser with a synthetic host."""

from __future__ import annotations

import asyncio
import time
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from horde_worker_regen.dashboard import configuration, server
from horde_worker_regen.dashboard.pages import PAGES, TOOL_PAGES, Page
from horde_worker_regen.process_management.ipc.supervisor_channel import WorkerConfigSummary, WorkerStateSnapshot
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.config_form import load_config
from horde_worker_regen.tui.horde_validation import AdvisoryResult, AdvisoryStatus
from horde_worker_regen.tui.model_catalog import TextModelInfo
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode
from worker_bootstrap.config_seed import seed_config


@pytest.fixture
def local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[web.Application, Mock, Path]:
    """Mount the local dashboard with an authoritative, stopped test host."""
    path = tmp_path / "bridgeData.yaml"
    template = Path(__file__).resolve().parents[2] / "bridgeData_template.yaml"
    assert seed_config(template=template, target=path)
    monkeypatch.chdir(tmp_path)
    host = Mock(spec=AttachedWorkerSupervisor)
    host.connected = host.lifecycle_resolved = True
    host.status = SupervisorStatus.STOPPED
    host.latest_snapshot = host.last_fatal_error = host.availability = None
    host.is_alive.return_value = False
    host.can_edit_config.return_value = True
    monkeypatch.setattr(server, "AttachedWorkerSupervisor", lambda _: host)
    monkeypatch.setattr(configuration.presets, "_detect_installed_torch_build", lambda: "cu130")
    monkeypatch.setattr(configuration, "_models", lambda _: [TextModelInfo("small-test", True, context=4096)])
    for method in ("verify_api_key", "check_worker_name_available"):
        monkeypatch.setattr(server, method, lambda _: AdvisoryResult(AdvisoryStatus.OK))
    app = web.Application()
    network_host = getattr(request, "param", None)
    server.DashboardServer(("127.0.0.1", 1), config_path=path, network_host=network_host).register(app)
    return app, host, path


async def test_access(local: tuple[web.Application, Mock, Path]) -> None:
    """Reject cross-origin edits, foreign hosts and a host that no longer owns this file."""
    app, host, path = local
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/native/api/config", headers={"Host": "other.example"})).status == 403
        assert (await client.post("/native/api/setup", json={})).status == 403
        html = await (await client.get("/native")).text()
        token = html.split('name="csrf" content="')[1].split('"')[0]
        headers = {"Origin": "https://example.org", "X-Horde-CSRF": token}
        assert (await client.post("/native/api/action", headers=headers, json={"action": "start"})).status == 403
        host.start.assert_not_called()
        path.write_text(
            "api_key: hidden123\ncivitai_api_token: hidden123\ntext_backend_password: hidden123\n", encoding="utf-8"
        )
        assert (await (await client.get("/native/api/config")).json())["text_models"] == []
        assert await (await client.get("/native/api/text-models")).json() == ["small-test"]
        for name in ("setup", "config", "config?live=1", "presets", "state"):
            result = await client.get("/native/api/" + name)
            assert result.status == 200
            assert "hidden123" not in await result.text()
        host.can_edit_config.return_value = False
        assert (await client.get("/native/api/config")).status == 403
        assert (await client.get("/native/api/config?live=1")).status == 403
        for page, spec in PAGES.items():
            if page in (Page.HOME, Page.ACTIVITY):
                continue
            response = await client.get(spec.path)
            assert response.status == (403 if spec.needs_files else 200), page
            assert ('id="unavailable"' in await response.text()) == spec.needs_files, page
        host.lifecycle_resolved = False
        for refused in ("/native/settings", "/native/control", "/native/api/config"):
            assert (await client.get(refused)).status == 503


@pytest.mark.parametrize("local", ["192.0.2.1", "0.0.0.0", "worker.example"], indirect=True)
async def test_network_dashboard(local: tuple[web.Application, Mock, Path], request: pytest.FixtureRequest) -> None:
    """Explicit network binds expose the native editor with origin, host and token checks intact."""
    app, supervisor, path = local
    supervisor.public_worker_names = ("Garden", "Orchard")
    supervisor.confirmed_local = True
    async with TestClient(TestServer(app)) as client:
        host = request.node.callspec.params["local"]
        address = "127.0.0.1" if host == "0.0.0.0" else host
        authority = f"{address}:{client.port}"
        headers = {"Host": authority}
        html = await (await client.get("/native", headers=headers)).text()
        assert "This dashboard is open to your network" in html
        assert 'id="worker-identity"' in html
        state = await (await client.get("/native/api/state", headers=headers)).json()
        assert state["access"] == "Network access"
        assert state["last_worker_name"] == "Garden · Orchard"
        assert {"host_pid", "host_started", "editable_config_path", "worker_computer"}.isdisjoint(state)
        token = html.split('name="csrf" content="')[1].split('"')[0]
        assert (await client.get("/native/settings", headers=headers)).status == 200
        assert (await client.get("/native/setup", headers={"Host": "other.example"})).status == 403
        data = await (await client.get("/native/api/config", headers=headers)).json()
        payload = {"revision": data["revision"], "changes": {"dreamer_name": "Network test", "nsfw": False}}
        headers.update({"Origin": "http://other.example", "X-Horde-CSRF": token})
        assert (await client.post("/native/api/config", headers=headers, json=payload)).status == 403
        headers["Origin"] = f"http://{authority}"
        assert (await client.post("/native/api/config", headers=headers, json=payload)).status == 200
        assert load_config(path)["dreamer_name"] == "Network test"


async def test_fake_editor_is_disposable(local: tuple[web.Application, Mock, Path]) -> None:
    """A simulated worker gets isolated settings even when the launch directory has a real file."""
    app, host, path = local
    host.mode = WorkerProcessMode.FAKE
    host.can_edit_config.return_value = False
    original = path.read_bytes()
    async with TestClient(TestServer(app)) as client:
        html = await (await client.get("/native")).text()
        token = html.split('name="csrf" content="')[1].split('"')[0]
        headers = {"Origin": str(client.make_url("/")).rstrip("/"), "X-Horde-CSRF": token}
        assert "Simulation mode" in html
        assert "Guided setup" in html
        welcome = await (await client.get("/native/setup")).text()
        assert "Set up a simulated worker" in welcome
        assert "Save and start simulation" in welcome
        assert "Share the worker computer" not in welcome
        setup = await (await client.get("/native/api/setup")).json()
        assert setup["demo"] and setup["text_models"]
        for view in (page for page in TOOL_PAGES if PAGES[page].supports_simulation):
            assert (await client.get(f"/native/{view}")).status == 200
        for name in ("benchmark", "logs", "diagnostics", "history"):
            assert (await client.get(f"/native/{name}")).status == 403
        for name in ("control", "dashboard", "check", "benchmark", "downloads"):
            payload = {"action": "auto_on", "dashboard": "native", "key": "api_key", "value": "example"}
            assert (await client.post(f"/native/api/{name}", headers=headers, json=payload)).status == 403
        draft = {"revision": setup["revision"], "changes": {"api_key": "do-not-keep"}}
        assert (await client.post("/native/api/config", headers=headers, json=draft)).status == 400
        draft.update(
            changes={"dreamer_name": "Example volunteer", "scribe": True, "text_model": "Demo Writer"},
            preset="recommended",
        )
        result = await client.post("/native/api/setup", headers=headers, json=draft)
        assert result.status == 200, await result.text()
        assert not any("Civitai" in warning for warning in (await result.json())["warnings"])
        editor = await (await client.get("/native/api/config")).json()
        assert any(f["key"] == "dreamer_name" and f["value"] == "Example volunteer" for f in editor["fields"])
        assert path.read_bytes() == original
        host.mode = WorkerProcessMode.REAL
        assert (await client.get("/native/api/config")).status == 403


def _walk(url: str, cpu: bool) -> None:
    sync_playwright = import_module("playwright.sync_api").sync_playwright

    with sync_playwright() as driver:
        chromium = driver.chromium.launch()
        try:
            page = chromium.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.set_default_timeout(7000)
            page.goto(url)
            page.locator("#begin").click()
            if cpu:
                assert page.locator("#dreamer").is_disabled()
                assert page.locator("#alchemist").is_checked()
                page.locator("#next").click()
                page.locator("#next").click()
                page.locator("#field-api_key").fill("example123")
                page.locator("#field-alchemist_name").fill("Volunteer-tools")
                page.locator("#next").click()
                page.locator("#later").click()
                page.locator("#start").wait_for()
                assert not errors
                return
            page.locator("#alchemist").check()
            page.locator("#scribe").check()
            assert page.locator("#sharing").is_visible()
            page.locator("#next").click()
            page.locator("#field-text_model").select_option("small-test")
            page.locator("#next").click()
            page.locator("#field-api_key").fill("example123")
            page.locator("#field-dreamer_name").fill("Volunteer")
            page.locator("#field-alchemist_name").fill("Volunteer-tools")
            page.locator("#field-scribe_name").fill("Volunteer-text")
            page.locator("#next").click()
            page.locator("#save").click()
            page.locator("#start").wait_for()
            page.get_by_role("link", name="Settings", exact=True).click()
            page.locator("#field-api_key").wait_for()
            assert page.locator("#category-title").inner_text() == "Essentials"
            assert not page.locator("#field-nsfw").is_visible()
            page.locator("#field-dreamer_name").fill("Temporary name")
            defaults = page.get_by_role("checkbox", name="Show defaults")
            use_default = page.get_by_role("button", name="Use default for Dreamer name")
            assert not use_default.is_visible()
            defaults.check()
            use_default.click()
            assert page.locator("#field-dreamer_name").input_value() != "Temporary name"
            assert not use_default.is_visible()
            defaults.uncheck()
            page.locator("#field-dreamer_name").fill("Temporary name")
            keys = page.get_by_role("checkbox", name="Show configuration keys")
            raw_name = page.get_by_text("dreamer_name", exact=True)
            assert not raw_name.is_visible()
            keys.check()
            assert raw_name.is_visible()
            assert page.locator("#field-dreamer_name").input_value() == "Temporary name"
            page.get_by_role("button", name="Content", exact=True).click()
            page.locator("#field-nsfw").check()
            page.locator("#changed").click()
            assert page.locator("#fields .field:visible").count() == 2
            page.get_by_text("Saved on disk: Volunteer", exact=True).wait_for()
            page.get_by_role("button", name="Undo Dreamer name").click()
            assert page.locator("#change-count").inner_text().startswith("1 unsaved")
            page.locator("#changed").click()
            page.get_by_role("button", name="Models", exact=True).click()
            assert page.locator("#models").is_visible()
            page.locator("#search").fill("gpu_overrides")
            assert "hidden" in page.locator("#matches").inner_text()
            page.locator("#search").fill("nsfw")
            page.locator("#field-nsfw").check()
            page.locator("#depth").select_option(label="Advanced")
            page.locator("#search").fill("model_pool.seats")
            assert page.locator("#field-model_pool_seats").is_visible()
            assert page.get_by_text("model_pool.seats", exact=True).is_visible()
            page.locator("#search").fill("gpu_overrides")
            page.get_by_role("button", name="Edit per-card settings").click()
            page.get_by_text("gpu_overrides.0.max_threads", exact=True).wait_for()
            page.locator("#override-max_threads").fill("2")
            page.get_by_role("button", name="Set override").click()
            page.get_by_text("Overrides on this card", exact=False).filter(has_text="max_threads").wait_for()
            page.get_by_role("button", name="Done").click()
            page.locator("#next").click()
            page.locator("#save").click()
            page.locator("#feedback").wait_for()
            assert "saved" in page.locator("#feedback").inner_text().lower()
            assert page.locator("#change-count").inner_text() == "No unsaved changes"
            page.reload()
            page.locator("#field-api_key").wait_for(state="attached")
            assert page.locator("#depth").input_value() == "Advanced"
            assert page.locator("#category-title").inner_text() == "Models"
            page.get_by_role("button", name="Essentials", exact=True).click()
            raw_name.wait_for()
            assert keys.is_checked()
            keys.uncheck()
            assert not raw_name.is_visible()
            assert not page.locator("#next").is_enabled()
            page.get_by_role("button", name="Favorite Dreamer name", exact=True).click()
            page.locator("#filter").select_option("favorites")
            assert page.locator("#fields .field:visible").count() == 1
            page.locator("#filter").select_option("all")
            page.locator("#field-api_key").fill("must-never-be-stored")
            page.locator("#field-dreamer_name").fill("Recovered name")
            assert "must-never-be-stored" not in page.evaluate("JSON.stringify(sessionStorage)")
            page.once("dialog", lambda dialog: dialog.accept())
            page.reload()
            page.get_by_role("button", name="Keep selected edits").click()
            assert page.locator("#field-dreamer_name").input_value() == "Recovered name"
            assert page.locator("#field-api_key").input_value() == ""
            page.get_by_role("button", name="Undo Dreamer name").click()
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator("#category").select_option(label="Essentials")
            assert page.locator("#field-dreamer_name").input_value() == "Volunteer"
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.keyboard.press("Control+k")
            page.locator("#lookup").fill("Settings history")
            page.locator("#results a").first.click()
            page.wait_for_url("**/native/history")
            page.goto(url + "/")
            page.locator("#start").wait_for()
            nav = page.get_by_role("navigation", name="Dashboard")
            nav.get_by_role("link", name="Activity").click()
            page.locator("#view-toggle").wait_for()
            assert not page.locator(".process-panel").is_visible()
            page.locator("#detail-toggle").click()
            assert page.locator(".process-panel").is_visible()
            page.reload()
            page.locator(".process-panel").wait_for()
            page.locator("#detail-toggle").click()
            assert nav.locator('[aria-current="page"]').inner_text() == "Activity"
            page.evaluate("window.scrollTo(0,document.body.scrollHeight)")
            assert nav.bounding_box()["y"] >= 0
            page.locator("#view-toggle").click()
            assert page.url.endswith("?view=glance")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert nav.get_by_role("link", name="Home", exact=True).is_visible()
            page.locator("#view-toggle").click()
            assert page.url.endswith("?view=overview")
            nav.get_by_role("link", name="Home", exact=True).click()
            page.locator("#start").wait_for()
            assert not page.locator("#pace").is_visible()
            page.locator("#performance").check()
            page.reload()
            page.locator("#pace").wait_for()
            page.locator("#preference summary").click()
            page.locator("#start-activity").check()
            page.goto(url)
            page.wait_for_url("**/native?view=overview")
            nav.get_by_role("link", name="Home", exact=True).click()
            page.locator("#start").wait_for()
            for view in TOOL_PAGES:
                response = page.goto(url + "/" + view)
                assert response and response.ok, view
                page.locator("#operator").wait_for()
            page.route(
                "**/api/state",
                lambda route: route.fulfill(
                    json={
                        "lifecycle": "running",
                        "worker_running": True,
                        "connected": True,
                        "lifecycle_resolved": True,
                        "headline": "Waiting for requests",
                        "availability": {
                            "independent": True,
                            "start": "22:00",
                            "end": "07:00",
                            "clock": "12:15 UTC",
                            "device": {
                                "supports_idle": True,
                                "idle_minutes": 10,
                                "on_battery": False,
                                "applications": ["game.exe"],
                                "reasons": [],
                            },
                        },
                    }
                ),
            )
            page.route("**/api/availability", lambda route: route.fulfill(json={"message": "Sent"}))
            page.goto(url + "?view=home")
            page.locator("#break").click()
            page.keyboard.press("Escape")
            page.locator("#break").click()
            with page.expect_request("**/api/availability") as sent:
                page.get_by_role("button", name="1 hour", exact=True).click()
            assert sent.value.post_data_json == {"action": "pause_for", "minutes": 60}
            assert page.locator("#pause").is_disabled()
            page.goto(url + "/availability")
            page.keyboard.press("Control+k")
            page.locator("#lookup").fill("set quiet hours")
            page.locator("#lookup").press("Enter")
            page.wait_for_url("**/availability#quiet")
            assert not page.locator("#palette").is_visible()
            page.locator("#device-options summary").click()
            assert page.locator("#device input[name=idle]").input_value() == "10"
            page.locator("#device input[name=applications]").fill("editor.exe, Editor.exe")
            with page.expect_request("**/api/availability") as saved:
                page.locator("#device button").click()
            assert saved.value.post_data_json == {
                "action": "device",
                "idle_minutes": 10,
                "on_battery": False,
                "applications": ["editor.exe"],
            }
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors
        finally:
            chromium.close()


@pytest.mark.slow
@pytest.mark.parametrize("cpu", [False, True], ids=["combined", "cpu"])
async def test_volunteer_workflow(
    local: tuple[web.Application, Mock, Path], monkeypatch: pytest.MonkeyPatch, cpu: bool
) -> None:
    """Exercise onboarding, save-and-start, returning to settings and a narrow viewport."""
    playwright = pytest.importorskip("playwright.sync_api")

    app, host, path = local
    if cpu:
        monkeypatch.setattr(configuration.presets, "_detect_installed_torch_build", lambda: "cpu")
    async with TestClient(TestServer(app)) as client:
        try:
            await asyncio.to_thread(_walk, str(client.make_url("/native")), cpu)
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Install Chromium with playwright install chromium --only-shell")
            raise
    data = load_config(path)
    if cpu:
        host.start.assert_not_called()
        assert data["alchemist"] and not data["dreamer"] and not data["scribe"]
        assert data["alchemist_name"] == "Volunteer-tools"
        return
    host.start.assert_called_once()
    assert data["nsfw"] is True
    assert data["dreamer_name"] == "Volunteer"
    assert not data.get("allow_lora", False)
    assert data["gpu_overrides"] == {0: {"max_threads": 2}}
    assert data["text_model"] == "small-test" and data["max_context_length"] == 4096
    assert data["alchemist_name"] == "Volunteer-tools"


@pytest.mark.slow
async def test_confirmation_recovery_and_live_edits(local: tuple[web.Application, Mock, Path]) -> None:
    """A late pause must never replay a command or leave controls locked. Updated readings preserve drafts."""
    playwright = pytest.importorskip("playwright.async_api")
    app, host, path = local
    path.write_text("dreamer_name: Willow\nmax_threads: 3\n", encoding="utf-8")
    host.mode = WorkerProcessMode.REAL
    host.status = SupervisorStatus.RUNNING
    host.is_alive.return_value = True
    host.request_pause.return_value = True
    config = WorkerConfigSummary(
        worker_version="test",
        dreamer_name="Willow",
        dreamer=True,
        configured_max_threads=3,
        max_threads=2,
        max_threads_ceiling=3,
    )
    host.latest_snapshot = snap = WorkerStateSnapshot(config=config, session_start_time=time.time())
    async with TestServer(app) as site, playwright.async_playwright() as driver:
        try:
            browser = await driver.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Install Chromium with playwright install chromium --only-shell")
            raise
        page = await browser.new_page(viewport={"width": 390, "height": 844})
        host.confirmed_local = True
        page.set_default_timeout(7000)
        url = str(site.make_url("/native"))
        for view, button, message in (("home", "#pause", "#waiting"), ("overview", "#pause-button", "#action-notice")):
            snap.supervisor_paused = False
            snap.timestamp = time.time()
            host.request_pause.reset_mock()
            await page.goto(url + "?view=" + view)
            await playwright.expect(page.locator("#worker-identity")).to_contain_text("Willow")
            await playwright.expect(page.locator("#worker-access")).to_have_text("Local address")
            await playwright.expect(page.locator("#worker-computer")).to_be_visible()
            await playwright.expect(page.locator("#worker-identity")).to_be_in_viewport()
            await page.locator(button).click()
            await playwright.expect(page.locator(button)).to_be_disabled()
            await playwright.expect(page.locator("#operation")).to_be_hidden()
            await page.evaluate("() => { const now = Date.now; Date.now = () => now() + 21000; }")
            await playwright.expect(page.locator(message)).to_contain_text("Pause unconfirmed")
            await playwright.expect(page.locator(button)).to_be_enabled()
            snap.supervisor_paused = True
            await playwright.expect(page.locator(button)).to_have_text("Resume")
            assert "unconfirmed" not in await page.locator(message).text_content()
            host.request_pause.assert_called_once()
        snap.timestamp = time.time()
        await page.goto(url + "?view=home")
        await page.route("**/api/action", lambda route: route.abort())
        await page.locator("#stop").click()
        await playwright.expect(page.locator("#stop")).to_be_disabled()
        await page.evaluate("() => { const now = Date.now; Date.now = () => now() + 21000; }")
        await playwright.expect(page.locator("#waiting")).to_contain_text("Stop unconfirmed. Worker status: running")
        await playwright.expect(page.locator("#operation")).to_be_hidden()
        await playwright.expect(page.locator("#stop")).to_be_enabled()
        await page.goto(url + "/settings?key=max_threads")
        await playwright.expect(page.locator("#worker-identity")).to_contain_text("Willow")
        limit = page.locator("#field-max_threads")
        await limit.wait_for()
        await playwright.expect(page.locator(".field:has(#field-max_threads) .setting-state")).to_have_text(
            "Temporary limit"
        )
        await limit.fill("4")
        await playwright.expect(page.locator("#worker-identity")).to_be_in_viewport()
        config.max_threads = 1
        await page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        await playwright.expect(page.locator(".field:has(#field-max_threads) .facts")).to_contain_text(
            "Worker is using: 1"
        )
        assert await limit.input_value() == "4"
        await playwright.expect(limit).to_be_focused()
        assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        await page.reload()
        await page.locator("#picker").wait_for()
        await page.keyboard.press("Escape")
        await page.locator("#review-draft").click()
        await page.get_by_role("button", name="Keep selected edits").click()
        assert await limit.input_value() == "4"
        await browser.close()


@pytest.mark.slow
async def test_break_in_one_dashboard_can_end_in_the_other(local: tuple[web.Application, Mock, Path]) -> None:
    """Both clients can start and end a break without removing the daily schedule or changing server maintenance."""
    from textual.widgets import TabbedContent

    from horde_worker_regen.tui.availability import AvailabilityRequest
    from tests.tui.test_experience_levels import _make_app, _screen_text

    playwright = pytest.importorskip("playwright.async_api")
    app, host, path = local
    fake, terminal = _make_app(path.parent)
    fake.start()
    host.mode = WorkerProcessMode.REAL
    host.status = SupervisorStatus.RUNNING
    host.is_alive.return_value = True
    host.latest_snapshot = fake.latest_snapshot = snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(worker_version="test", dreamer_name="TestWorker"),
        session_start_time=time.time(),
        worker_details_maintenance=True,
    )
    timer = terminal._availability
    assert timer is not None
    # Use a future window on the host clock so this test works at any time of day.
    start = (time.localtime().tm_hour + 3) % 24
    timer.start, timer.end = f"{start:02}:00", f"{(start + 1) % 24:02}:00"
    host.availability = timer.status(time.time())

    def submit(payload: dict[str, object]) -> bool:
        assert timer is not None
        timer.configure(AvailabilityRequest.model_validate(payload), time.time(), fake)
        timer.tick(fake, time.time())
        host.availability = timer.status(time.time())
        return True

    host.request_availability.side_effect = submit
    async with TestServer(app) as site, playwright.async_playwright() as driver:
        try:
            browser = await driver.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Install Chromium with playwright install chromium --only-shell")
            raise
        page = await browser.new_page()
        page.set_default_timeout(6000)
        async with terminal.run_test(size=(110, 52)) as pilot:
            terminal.query_one("#main-tabs", TabbedContent).active = "tab-control"
            await pilot.pause()
            await page.goto(str(site.make_url("/native/availability")))
            await page.locator("#timer button").click()
            await playwright.expect(page.locator("#window")).to_contain_text("Break ends")
            snapshot.supervisor_paused = True
            terminal._tick()
            await pilot.pause()
            assert "Break ends" in _screen_text(terminal)
            await pilot.click("#break-clear")
            assert timer.until == 0
            snapshot.supervisor_paused = False
            terminal._tick()
            await pilot.pause()
            await pilot.click("#break-set")
            assert timer.until > time.time()
            snapshot.supervisor_paused = True
            host.availability = timer.status(time.time())
            await page.reload()
            await page.locator("#clear-break").click()
            await playwright.expect(page.locator("#clear-break")).to_be_hidden()
            assert timer.until == 0 and timer.start == f"{start:02}:00"
            assert snapshot.worker_details_maintenance
            assert fake.pause_calls == fake.resume_calls == 2
        await browser.close()
