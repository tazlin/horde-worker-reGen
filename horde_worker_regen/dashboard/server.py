"""The native dashboard's HTTP routes, with the request guard and the worker-host attachment they share.

The dashboard does not connect to the worker. It attaches to the worker host as an additional observer,
reads the snapshots relayed by the host, and forwards commands. Pages are plain Jinja templates with
packaged CSS and JavaScript. The assets are not built, and a page does not load anything from another origin.
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import re
import secrets
import socket
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.typedefs import Handler
from jinja2 import Environment, FileSystemLoader, select_autoescape
from loguru import logger
from pydantic import ValidationError

from horde_worker_regen.app_state import AppStateStore
from horde_worker_regen.dashboard import configuration, history, operations
from horde_worker_regen.dashboard.live_state import (
    NativeDashboardAction,
    NativeDashboardBridge,
    contribution_summary,
)
from horde_worker_regen.dashboard.pages import PAGES, TOOL_PAGES, Page, PageSpec, navigation
from horde_worker_regen.dashboard.wording import humanize
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.tui import config_form, health
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.availability import AvailabilityRequest
from horde_worker_regen.tui.formatters import human_bytes, human_duration, human_mb, label_state
from horde_worker_regen.tui.horde_validation import AdvisoryResult, check_worker_name_available, verify_api_key
from horde_worker_regen.tui.log_tailer import default_log_dir
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode

NATIVE_DASHBOARD_PATH = "/native"
NATIVE_STATE_PATH = "/native/api/state"
NATIVE_ACTION_PATH = "/native/api/action"

_PACKAGE = Path(__file__).parent
TEMPLATES = _PACKAGE / "templates"
STATIC = _PACKAGE / "static"
ASSETS = frozenset(path.name for path in STATIC.iterdir() if path.suffix in (".css", ".js"))
"""The packaged browser files. A request for any other name is refused."""

HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    ),
}

_SIMULATION_CONTROL_ACTIONS = frozenset({"pause", "resume", "restart"})
_CHECKED_KEYS = frozenset({"api_key", "alchemist_name", "dreamer_name", "scribe_name"})
_BUNDLE_NAME = re.compile(r"horde_support_\d{8}_\d{6}\.zip")
_FORM_APIS: dict[str, Page] = {"setup": Page.SETUP, "config": Page.SETTINGS}
_PAGE_INDEX = [
    {
        "page": spec.page.value,
        "label": spec.nav_label,
        "href": spec.path,
        "summary": spec.summary,
        "keywords": spec.keywords,
    }
    for spec in PAGES.values()
]
"""The quick search's entry for each page. The live state lists the pages that the attached host may open."""


class Access(enum.Enum):
    """Why a page can or cannot be opened for the attached worker host."""

    OPEN = enum.auto()
    CONNECTING = enum.auto()
    """The host has not reported its state yet, so its mode and files are unknown."""
    NEEDS_FILES = enum.auto()
    """The page works on files beside the worker and the host has not confirmed them."""
    NEEDS_REAL_WORKER = enum.auto()
    """The page does not have anything to show for the simulated worker."""


_ACCESS_MESSAGES: dict[Access, tuple[int, str]] = {
    Access.CONNECTING: (503, "Connecting to the worker. Try again in a moment."),
    Access.NEEDS_FILES: (
        403,
        "This page works on the worker's files. Open the dashboard on the computer that runs the "
        "worker, from the worker's folder.",
    ),
    Access.NEEDS_REAL_WORKER: (
        403,
        "This page requires a real worker.",
    ),
}


class DashboardServer:
    """Serve the native dashboard for one worker host.

    Thread Safety:
        Handlers run on the aiohttp event loop. Anything that reads a file, the model catalogue or the
        network runs on a worker thread through ``asyncio.to_thread``.
    """

    def __init__(
        self,
        host_address: tuple[str, int],
        *,
        config_path: Path | None = None,
        trusted_origin: str | None = None,
        network_host: str | None = None,
    ) -> None:
        """Store where the worker host listens and how this listener may be addressed.

        Args:
            host_address: Loopback address of the worker host. Attachment begins with aiohttp startup.
            config_path: The configuration file this dashboard edits, or None for a worker that reads its
                settings from the environment or a synthetic worker.
            trusted_origin: The only origin accepted for requests, set for the authenticated HTTPS listener.
            network_host: The configured bind host of a listener that other machines can reach.
        """
        self._host_address = host_address
        self.config_path = config_path
        self.origin = trusted_origin
        self.network_host = network_host
        self.instance = secrets.token_hex(8)
        # One CSRF token per server process, unrelated to any stored credential.
        self.token = secrets.token_urlsafe()
        self.supervisor: AttachedWorkerSupervisor | None = None
        self._controls: NativeDashboardBridge | None = None
        self._restart_session: float | None = None
        self._restart_keys: set[str] = set()
        self._simulation_dir: tempfile.TemporaryDirectory[str] | None = None
        self._setup_stamp: tuple[int, int] | None = None
        self._needs_setup = False
        self._bundles: set[str] = set()
        self.templates = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(("html",)))
        self.templates.filters.update(
            humanize=humanize,
            label_state=label_state,
            megabytes=human_mb,
            bytes=human_bytes,
            duration=human_duration,
        )

    # region registration and lifetime

    def register(self, app: web.Application) -> None:
        """Mount the dashboard's routes, its request guard and its worker-host attachment."""
        app.middlewares.append(self.guard)
        router = app.router
        router.add_get(NATIVE_DASHBOARD_PATH, self.handle_index)
        router.add_get(NATIVE_DASHBOARD_PATH + "/", self.handle_index)
        router.add_get("/native/assets/{asset}", self.handle_asset)
        router.add_get(NATIVE_STATE_PATH, self.handle_state)
        router.add_post(NATIVE_ACTION_PATH, self.handle_action)
        router.add_get("/native/api/palette", self.handle_palette)
        router.add_get("/native/api/{form:setup|config}", self.handle_form)
        router.add_post("/native/api/{form:setup|config}", self.handle_form_save)
        router.add_get("/native/api/presets", self.handle_presets)
        router.add_get("/native/api/models", self.handle_models)
        router.add_get("/native/api/text-models", self.handle_text_models)
        router.add_post("/native/api/check", self.handle_check)
        router.add_post("/native/api/history", self.handle_history)
        router.add_post("/native/api/availability", self.handle_availability)
        router.add_post("/native/api/dashboard", self.handle_preference)
        router.add_post("/native/api/support-bundle", self.handle_bundle_create)
        router.add_get("/native/api/support-bundle/{name}", self.handle_bundle_download)
        commands = "|".join(spec.page.value for spec in PAGES.values() if spec.has_commands)
        router.add_post(f"/native/api/{{page:{commands}}}", self.handle_command)
        router.add_get("/native/{page}", self.handle_page)
        app.cleanup_ctx.append(self._attachment)

    async def _attachment(self, _app: web.Application) -> AsyncIterator[None]:
        """Own exactly one attach client for the aiohttp application's lifetime."""
        supervisor = AttachedWorkerSupervisor(self._host_address)
        self.supervisor = supervisor
        self._controls = NativeDashboardBridge(supervisor)
        try:
            yield
        finally:
            self.supervisor = None
            self._controls = None
            if self._simulation_dir is not None:
                self._simulation_dir.cleanup()
            # A benchmark started from this dashboard would otherwise outlive the server that owns it.
            await asyncio.to_thread(operations.close)
            supervisor.close()

    # endregion

    # region request policy

    @web.middleware
    async def guard(self, request: web.Request, handler: Handler) -> web.StreamResponse:
        """Refuse a request that does not address this listener, and a write that did not come from its pages.

        A browser sends the host name of the requested URL as the Host header. A page on another site whose
        name resolves to this machine therefore reaches the listener under that other name, and requiring the
        listener's address stops such a page from reading or changing the worker. A write also needs this
        server's CSRF token, which is only in pages served by this server.
        """
        if request.path != NATIVE_DASHBOARD_PATH and not request.path.startswith(NATIVE_DASHBOARD_PATH + "/"):
            return await handler(request)
        address = request.transport.get_extra_info("sockname") if request.transport else None
        if not address:
            raise web.HTTPForbidden()
        ip, port = address[:2]
        origin = f"{request.scheme}://{request.host}"
        if self.origin and (not request.secure or origin != self.origin):
            raise web.HTTPForbidden()
        if not self.origin:
            # A wildcard listener accepts the destination IP of this connection and refuses any other Host.
            hosts = {"localhost", "127.0.0.1", "::1"}
            if self.network_host:
                hosts = {ip, self.network_host.lower()}
            authorities = {f"[{host}]" if ":" in host else host for host in hosts}
            if port != 80:
                authorities = {f"{host}:{port}" for host in authorities}
            if request.host.lower() not in authorities:
                raise web.HTTPForbidden(text="Use the configured dashboard address.")
        if request.method not in {"GET", "HEAD"}:
            if request.headers.get("Origin") != origin or request.headers.get("X-Horde-CSRF") != self.token:
                raise web.HTTPForbidden(text="Reopen the dashboard to continue.")
            if request.content_type != "application/json":
                raise web.HTTPUnsupportedMediaType(text="Requests must be JSON.")
        response = await handler(request)
        response.headers["X-Worker-Instance"] = self.instance
        return response

    @property
    def demo(self) -> bool:
        """Whether the attached host runs the simulated worker.

        The mode comes from the host's status, because a launcher may attach to a host that another launch
        started in a different mode.
        """
        sup = self.supervisor
        return bool(sup and sup.connected and sup.lifecycle_resolved and sup.mode is WorkerProcessMode.FAKE)

    def editable(self) -> bool:
        """Whether file-backed pages may open, which needs simulation mode or a host that confirmed this file."""
        if self.demo:
            return True
        return bool(self.config_path and self.supervisor and self.supervisor.can_edit_config(self.config_path))

    def _real_files(self) -> bool:
        """Whether a tool page may use the real worker's files. Simulations have no real worker files."""
        return self.editable() and not self.demo

    def access(self, page: Page) -> Access:
        """Return whether this page can open for the attached host, with the reason when it cannot."""
        spec = PAGES[page]
        if page in (Page.HOME, Page.ACTIVITY, Page.HELP):
            return Access.OPEN
        if self.supervisor is None or not self.supervisor.lifecycle_resolved:
            return Access.CONNECTING
        if self.demo:
            return Access.OPEN if spec.supports_simulation else Access.NEEDS_REAL_WORKER
        if spec.needs_files and not self.editable():
            return Access.NEEDS_FILES
        return Access.OPEN

    def can_open(self, page: Page) -> bool:
        """Whether the page can open for the attached host."""
        return self.access(page) is Access.OPEN

    def _require(self, page: Page) -> AttachedWorkerSupervisor:
        """Return the attached supervisor for an API call on behalf of a page, or refuse the call."""
        access = self.access(page)
        if access is not Access.OPEN or self.supervisor is None:
            status, text = _ACCESS_MESSAGES.get(access, _ACCESS_MESSAGES[Access.CONNECTING])
            raise _http_error(status, text)
        return self.supervisor

    def _files(self) -> Path:
        """Return the configuration file that file-backed pages work on.

        The simulation uses a temporary file shared by all tabs until the server shuts down.
        """
        if self.demo:
            if self._simulation_dir is None:
                self._simulation_dir = tempfile.TemporaryDirectory(prefix="horde-demo-")
                (Path(self._simulation_dir.name) / "bridgeData.yaml").write_text(
                    configuration.SIMULATION_CONFIG, encoding="utf-8"
                )
            return Path(self._simulation_dir.name) / "bridgeData.yaml"
        if self.config_path is None:
            raise web.HTTPForbidden(text=_ACCESS_MESSAGES[Access.NEEDS_FILES][1])
        return self.config_path

    # endregion

    # region rendering

    def _render(
        self, spec: PageSpec, *, status: int = 200, template: str | None = None, **context: object
    ) -> web.Response:
        """Render a page inside the shared layout, with the navigation allowed for the attached host."""
        text = self.templates.get_template(template or spec.template).render(
            instance=self.instance,
            token=self.token,
            remote=bool(self.origin),
            network=bool(self.network_host),
            demo=self.demo,
            editable=self.editable(),
            page=spec,
            name=spec.page.value,
            navigation=navigation(),
            page_index=_PAGE_INDEX,
            pages=PAGES,
            can_open=self.can_open,
            **context,
        )
        return web.Response(text=text, status=status, content_type="text/html", headers=HEADERS)

    def _unavailable(self, spec: PageSpec, access: Access) -> web.Response:
        """Render the reason a page cannot open inside the normal layout, which keeps the navigation available."""
        status, text = _ACCESS_MESSAGES[access]
        return self._render(
            spec, status=status, template="unavailable.html", reason=text, connecting=access is Access.CONNECTING
        )

    # endregion

    # region pages

    async def handle_index(self, request: web.Request) -> web.Response:
        """Serve Home, or Activity for the ``overview`` and ``glance`` views used by bookmarks and shortcuts."""
        if request.query.get("view") in ("overview", "glance"):
            return self._render(PAGES[Page.ACTIVITY])
        return self._render(PAGES[Page.HOME])

    async def handle_asset(self, request: web.Request) -> web.StreamResponse:
        """Serve only packaged browser assets."""
        asset = request.match_info["asset"]
        if asset not in ASSETS:
            raise web.HTTPNotFound()
        return web.FileResponse(STATIC / asset, headers=HEADERS)

    async def handle_page(self, request: web.Request) -> web.Response:
        """Render one page by its URL segment."""
        try:
            page = Page(request.match_info["page"])
        except ValueError:
            raise web.HTTPNotFound() from None
        if page in (Page.HOME, Page.ACTIVITY):
            raise web.HTTPFound(location=PAGES[page].path)
        spec = PAGES[page]
        access = self.access(page)
        if access is not Access.OPEN or self.supervisor is None:
            return self._unavailable(spec, access if access is not Access.OPEN else Access.CONNECTING)
        if page is Page.HISTORY:
            return self._render(spec, data=await asyncio.to_thread(history.view, self._files()))
        if page in TOOL_PAGES:
            try:
                data = await asyncio.to_thread(
                    operations.view, page, self.supervisor, dict(request.query), files=self._real_files()
                )
            except ValueError as error:
                raise web.HTTPBadRequest(text=str(error)) from None
            return self._render(spec, data=data)
        return self._render(spec)

    # endregion

    # region live state and worker controls

    def effective(self, supervisor: AttachedWorkerSupervisor) -> dict[str, object]:
        """Return the editable, non-secret settings reported by the running worker, to compare with the file."""
        snap = supervisor.latest_snapshot
        if not snap or self.demo or supervisor.status is not SupervisorStatus.RUNNING:
            return {}
        return configuration.reported_settings(snap.config)

    def _note_save(self, supervisor: AttachedWorkerSupervisor, result: dict[str, Any]) -> None:
        """Record the saved keys that take effect in the running worker only after a restart."""
        snap = supervisor.latest_snapshot
        if not snap or not supervisor.is_alive() or self.demo:
            return
        if self._restart_session != snap.session_start_time:
            self._restart_keys.clear()
            self._restart_session = snap.session_start_time
        self._restart_keys.update(result.get("restart", []))

    def status(self, supervisor: AttachedWorkerSupervisor) -> dict[str, object]:
        """Report session-scoped restart reminders, the age of the readings and the host-owned schedule."""
        snap = supervisor.latest_snapshot if supervisor.is_alive() else None
        age = max(0, time.time() - snap.timestamp) if snap else None
        return {
            "availability": supervisor.availability,
            "pending_restart": sorted(self._restart_keys)
            if snap and snap.session_start_time == self._restart_session
            else [],
            "config_revision": snap.config_revision if snap else None,
            "reading_age": int(age) if age is not None else None,
            "stale": bool(snap and age and health.snapshot_is_stale(snap, age)),
            "threads": snap.config.max_threads if snap and snap.config.dreamer else None,
            "configured_threads": snap.config.configured_max_threads if snap and snap.config.dreamer else None,
            "temporary_image_limit": bool(snap and snap.config.temporary_image_limit),
            "ceiling": snap.config.max_threads_ceiling if snap and snap.config.dreamer else None,
        }

    async def _setup_needed(self, supervisor: AttachedWorkerSupervisor) -> bool | None:
        """Whether a stopped, file-backed worker still needs guided setup.

        None for a running worker, for simulation mode and for a host without a confirmed file. The file is
        re-read only when its size or modification time changes, because every open page polls the state
        that includes this value.
        """
        if self.demo or not self.editable() or self.config_path is None or supervisor.is_alive():
            return None
        try:
            stat = self.config_path.stat()
        except FileNotFoundError:
            self._setup_stamp = None
            self._needs_setup = True
            return True
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp != self._setup_stamp:
            self._needs_setup = await asyncio.to_thread(configuration.is_setup_incomplete, self.config_path)
            self._setup_stamp = stamp
        return self._needs_setup

    async def handle_state(self, _request: web.Request) -> web.Response:
        """Return the live facts polled by every page. The full snapshot and the config are not included."""
        if self._controls is None or self.supervisor is None:
            raise web.HTTPServiceUnavailable(text="The dashboard is still connecting to the worker.")
        sup = self.supervisor
        snap = sup.latest_snapshot
        state = self._controls.state().model_dump(mode="json")
        state["editable"] = self.editable()
        state["demo"] = self.demo
        names = getattr(sup, "public_worker_names", ())
        state["last_worker_name"] = " · ".join(names) if isinstance(names, tuple) and not snap else None
        # A browser can reach loopback over a tunnel. Describe the listener, never the viewer's computer.
        if self.origin:
            state["access"] = "Remote admin"
        elif self.network_host:
            state["access"] = "Network access"
        elif getattr(sup, "remote_peer", False) is True:
            state["access"] = "Remote worker"
        elif getattr(sup, "confirmed_local", False) is True:
            state["access"] = "Local address"
            state["worker_computer"] = socket.gethostname()
        else:
            state["access"] = "Host unverified"
        state["openable"] = [page.value for page in PAGES if self.can_open(page)]
        state.update(self.status(sup))
        needs_setup = await self._setup_needed(sup)
        if needs_setup is not None:
            state["needs_setup"] = needs_setup
        report = health.derive(
            snap, sup.status, time.time() - snap.timestamp if snap else None, fatal_error=sup.last_fatal_error
        )
        availability = state["availability"] or {}
        pause_reason = str(availability.get("reason") or "") if availability.get("owned") else ""
        state.update(contribution_summary(snap, report, self.can_open, pause_reason=pause_reason))
        if report.phase is health.WorkerPhase.CRASHED and sup.last_fatal_error and self.can_open(Page.SETTINGS):
            state["next_step"] = ("Check your worker names and API key", PAGES[Page.SETTINGS].path + "?key=api_key")
        return web.json_response(state, headers={"Cache-Control": "no-store"})

    async def handle_action(self, request: web.Request) -> web.Response:
        """Validate and dispatch one of the worker controls shared by every page."""
        if self._controls is None or self.supervisor is None:
            raise web.HTTPServiceUnavailable(text="The dashboard is still connecting to the worker.")
        payload = await _json_object(request)
        try:
            action = NativeDashboardAction(payload.get("action"))
            raw_workload = payload.get("workload")
            workload = None if raw_workload is None else WorkloadKind(raw_workload)
        except (ValueError, TypeError):
            raise web.HTTPBadRequest(text="Unknown worker control.") from None
        sup = self.supervisor
        if not sup.connected or not sup.lifecycle_resolved:
            raise web.HTTPServiceUnavailable(text="Waiting for the worker. Try again in a moment.")
        if action is NativeDashboardAction.START:
            if await asyncio.to_thread(operations.benchmark_active):
                raise web.HTTPConflict(text="A benchmark is running. Stop it before starting the worker.")
            if await self._setup_needed(sup):
                raise web.HTTPConflict(text="Finish setting up your worker first.")
        result = self._controls.perform(action, workload)
        return web.json_response(result.model_dump(mode="json"), status=202 if result.accepted else 503)

    # endregion

    # region settings and setup

    async def handle_palette(self, _request: web.Request) -> web.Response:
        """Return the quick search's index of setting names. The index does not include saved values."""
        self._require(Page.SETTINGS)
        return web.json_response(
            [
                {
                    "label": field.label,
                    "key": field.key,
                    "path": ".".join(config_form.field_yaml_path(field)),
                    "section": field.section,
                }
                for field in configuration.editable_fields().values()
            ],
            headers=HEADERS,
        )

    async def _describe(self, call: Callable[[], Any]) -> web.Response:
        """Run a read of the form model off the event loop and report a failure without its detail."""
        try:
            data = await asyncio.to_thread(call)
        except Exception as error:  # noqa: BLE001 - a broken config or catalogue must not expose its content
            logger.warning("Dashboard form unavailable ({})", type(error).__name__)
            raise web.HTTPUnprocessableEntity(
                text="Could not load settings. Check bridgeData.yaml and try again."
            ) from None
        return web.json_response(data, headers=HEADERS)

    async def handle_form(self, request: web.Request) -> web.Response:
        """Describe the setup or settings form. A saved credential is reported as present, without its value."""
        name = request.match_info["form"]
        supervisor = self._require(_FORM_APIS[name])
        path, demo = self._files(), self.demo
        if name == "config" and request.query.get("live") == "1":
            status = self.status(supervisor)
            return web.json_response(
                {
                    "effective": {} if status["stale"] else self.effective(supervisor),
                    "temporary_image_limit": status["temporary_image_limit"],
                    "pending_restart": status["pending_restart"],
                },
                headers=HEADERS,
            )

        def describe() -> dict[str, Any]:
            data = configuration.describe(path, setup=name == "setup", demo=demo)
            data["running"] = supervisor.is_alive()
            status = self.status(supervisor)
            data["effective"] = {} if status["stale"] else self.effective(supervisor)
            data["temporary_image_limit"] = status["temporary_image_limit"]
            data["pending_restart"] = status["pending_restart"]
            return data

        return await self._describe(describe)

    async def handle_presets(self, _request: web.Request) -> web.Response:
        """List the hardware presets as reviewable changes against the saved settings."""
        self._require(Page.SETTINGS)
        path = self._files()
        return await self._describe(lambda: configuration.hardware_presets(path))

    async def handle_models(self, _request: web.Request) -> web.Response:
        """List the image models available to offer."""
        self._require(Page.SETTINGS)
        demo = self.demo
        return await self._describe(lambda: configuration.image_models(demo=demo))

    async def handle_text_models(self, _request: web.Request) -> web.Response:
        """List the downloadable text models, fetched when an operator opens the model field."""
        self._require(Page.SETTINGS)
        path, demo = self._files(), self.demo
        return await self._describe(lambda: configuration.text_choices(path, demo=demo))

    async def handle_form_save(self, request: web.Request) -> web.Response:
        """Preview or commit a partial edit of the setup or settings form against a file revision."""
        name = request.match_info["form"]
        setup = name == "setup"
        supervisor = self._require(_FORM_APIS[name])
        payload = await _json_object(request)
        preview = payload.pop("preview", False)
        if not isinstance(preview, bool):
            raise web.HTTPBadRequest(text="Check the supplied values and try again.")
        if setup and not self.demo and supervisor.is_alive():
            raise web.HTTPConflict(text="Stop the worker before running guided setup.")
        path, demo = self._files(), self.demo
        with _request_errors():
            result = await asyncio.to_thread(
                configuration.apply, path, payload, setup=setup, preview=preview, demo=demo
            )
            result["running"] = supervisor.is_alive()
            if not preview:
                self._note_save(supervisor, result)
            if demo:
                result["simulating"] = supervisor.is_alive()
            if setup and not preview and not demo:
                await asyncio.to_thread(AppStateStore().set_setup_complete, True)
        return web.json_response(result, headers=HEADERS)

    async def handle_check(self, request: web.Request) -> web.Response:
        """Check an API key or a worker name against the horde. The result is advice and does not block a save."""
        if self.demo:
            raise web.HTTPForbidden(text="Account checks are unavailable during simulation.")
        self._require(Page.SETUP)
        payload = await _json_object(request)
        key, value = payload.get("key"), payload.get("value")
        if key not in _CHECKED_KEYS or not isinstance(value, str) or not 0 < len(value) <= 256:
            raise web.HTTPBadRequest(text="Check the supplied values and try again.")
        check: Callable[[str], AdvisoryResult] = verify_api_key if key == "api_key" else check_worker_name_available
        advisory = await asyncio.to_thread(check, value)
        return web.json_response({"status": advisory.status.value}, headers=HEADERS)

    async def handle_history(self, request: web.Request) -> web.Response:
        """Compare, restore, export or import settings through the editor's checks."""
        supervisor = self._require(Page.HISTORY)
        payload = await _json_object(request)
        path = self._files()
        with _request_errors():
            result = await asyncio.to_thread(history.perform, path, payload)
            if payload.get("action") == "restore":
                self._note_save(supervisor, result)
        return web.json_response(result, headers=HEADERS)

    async def handle_preference(self, request: web.Request) -> web.Response:
        """Save which dashboard to open on the next local launch."""
        if self.origin or self.demo:
            raise web.HTTPForbidden(text="This preference belongs to the computer that runs the worker.")
        value = (await _json_object(request)).get("dashboard")
        if value not in ("native", "textual"):
            raise web.HTTPBadRequest(text="Choose one of the two dashboards.")
        await asyncio.to_thread(AppStateStore().set_browser_dashboard, value)
        return web.json_response({"dashboard": value}, headers=HEADERS)

    # endregion

    # region schedule, tools and support

    def _availability(self, supervisor: AttachedWorkerSupervisor, payload: dict[str, Any]) -> dict[str, str]:
        """Forward a timed pause, quiet hours or a live image-job limit to the worker host."""
        if payload.get("action") == "concurrency":
            snap = supervisor.latest_snapshot
            target = payload.get("threads")
            ceiling = snap.config.max_threads_ceiling if snap and snap.config.dreamer else None
            if not ceiling or type(target) is not int or not 1 <= target <= ceiling:
                raise ValueError("Choose a limit within this worker's image capacity.")
            if supervisor.status is not SupervisorStatus.RUNNING:
                raise ValueError("Start the worker before changing how many jobs run together.")
            accepted = supervisor.request_set_concurrency(target_threads=target)
        else:
            try:
                request = AvailabilityRequest.model_validate(payload)
            except ValidationError:
                if payload.get("action") == "device":
                    raise ValueError(
                        "Use up to 12 executable names without paths, and 0 to 1440 idle minutes."
                    ) from None
                raise ValueError("Choose 1 to 1440 minutes or two different times.") from None
            if request.action == "pause_for" and supervisor.status is not SupervisorStatus.RUNNING:
                raise ValueError("Start the worker before asking for a timed break.")
            schedule = supervisor.availability or {}
            if not schedule.get("independent") and request.action != "clear":
                raise ValueError("Restart the worker host to use independent breaks and quiet hours.")
            if request.action == "device" and "device" not in schedule:
                raise ValueError("This host does not support automatic pauses.")
            if (
                request.action == "pause_for"
                and supervisor.latest_snapshot
                and supervisor.latest_snapshot.supervisor_paused
                and not schedule.get("owned")
            ):
                raise ValueError("Resume the manual pause before taking a timed break.")
            accepted = supervisor.request_availability(request.model_dump(exclude_defaults=True))
        if not accepted:
            raise web.HTTPServiceUnavailable(
                text="The worker did not receive that. Reopen the dashboard and try again."
            )
        return {"message": "Sent. The status above updates when the worker confirms."}

    async def handle_availability(self, request: web.Request) -> web.Response:
        """Change the host-owned pause schedule or the live image-job limit."""
        supervisor = self._require(Page.AVAILABILITY)
        payload = await _json_object(request)
        with _request_errors():
            result = self._availability(supervisor, payload)
        return web.json_response(result, headers=HEADERS)

    async def handle_command(self, request: web.Request) -> web.Response:
        """Run one operator command from a tool page."""
        page = Page(request.match_info["page"])
        supervisor = self._require(page)
        payload = await _json_object(request)
        if self.demo and (page is not Page.CONTROL or payload.get("action") not in _SIMULATION_CONTROL_ACTIONS):
            raise web.HTTPForbidden(text="This action requires a real worker.")
        with _request_errors():
            result = await asyncio.to_thread(operations.perform, page, supervisor, payload, files=self._real_files())
        return web.json_response(result, headers=HEADERS)

    async def handle_bundle_create(self, _request: web.Request) -> web.Response:
        """Write a redacted support bundle beside the worker and return its file name for download."""
        self._require(Page.LOGS)
        config_path = self._files()
        out = Path(f"horde_support_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip")

        def build() -> dict[str, object]:
            from horde_worker_regen.analysis.support_bundle import build_support_bundle

            result = build_support_bundle(default_log_dir(), out, config_path=config_path)
            return {
                "name": result.out_path.name,
                "folder": str(result.out_path.resolve().parent),
                "size_bytes": result.size_bytes,
                "redactions": result.redaction_count,
            }

        try:
            summary = await asyncio.to_thread(build)
        except Exception as error:  # noqa: BLE001 - a failure is reported to the operator and not raised
            logger.warning("Support bundle failed ({})", type(error).__name__)
            raise web.HTTPServiceUnavailable(
                text="Could not create the support bundle. Check that the worker has written logs."
            ) from None
        self._bundles.add(str(summary["name"]))
        return web.json_response(summary, headers=HEADERS)

    async def handle_bundle_download(self, request: web.Request) -> web.StreamResponse:
        """Send a bundle created by this server. A request for any other file gets a 404."""
        self._require(Page.LOGS)
        name = request.match_info["name"]
        if name not in self._bundles or not _BUNDLE_NAME.fullmatch(name) or not Path(name).is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(
            Path(name), headers={**HEADERS, "Content-Disposition": f'attachment; filename="{name}"'}
        )

    # endregion


def _http_error(status: int, text: str) -> web.HTTPException:
    """Build the aiohttp error for an access refusal."""
    if status == 503:
        return web.HTTPServiceUnavailable(text=text)
    return web.HTTPForbidden(text=text)


async def _json_object(request: web.Request) -> dict[str, Any]:
    """Read a request body that must be a JSON object."""
    try:
        payload = await request.json()
    except ValueError:
        raise web.HTTPBadRequest(text="Expected a JSON object.") from None
    if not isinstance(payload, dict):
        raise web.HTTPBadRequest(text="Expected a JSON object.")
    return payload


@contextlib.contextmanager
def _request_errors() -> Iterator[None]:
    """Turn the errors raised by settings and tool code into responses that a page can show.

    A revision mismatch is a conflict, which the page offers to resolve. A ``ValueError`` has a message
    written for the operator. Any other error about the shape of the request gets one generic sentence, so
    internal detail does not reach the browser.
    """
    try:
        yield
    except FileExistsError:
        raise web.HTTPConflict(text="Settings changed since this page opened. Reload before editing.") from None
    except ValueError as error:
        raise web.HTTPBadRequest(text=str(error)) from None
    except (TypeError, KeyError, AttributeError):
        raise web.HTTPBadRequest(text="Check the supplied values and try again.") from None
    except OSError:
        raise web.HTTPServiceUnavailable(
            text="Could not read or write the worker's files. Check permissions."
        ) from None
