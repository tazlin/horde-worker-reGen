"""Explicit HTTPS-only, authenticated native dashboard listener."""

from __future__ import annotations

import asyncio
import base64
import re
import secrets
import ssl
import threading
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web
from aiohttp.typedefs import Handler

ADMIN_TOKEN_ENV = "HORDE_WORKER_ADMIN_TOKEN"  # noqa: S105 - environment key


class AdminServer:
    """Serve the native application on a single authenticated origin without a terminal endpoint."""

    def __init__(self, origin: str, cert: Path, key: Path, token: str) -> None:
        """Validate all inputs before creating a host or binding a listener."""
        url = urlsplit(origin)
        self.host = url.hostname or ""
        self.port = url.port if url.port is not None else 443
        authority = f"[{self.host}]" if ":" in self.host else self.host
        if self.port != 443:
            authority += f":{self.port}"
        if (
            not self.host
            or self.host in {"0.0.0.0", "::"}  # noqa: S104 - reject wildcard binds
            or not re.fullmatch(r"[a-z0-9.:-]+", self.host)
            or not self.port
            or origin != f"https://{authority}"
        ):
            raise ValueError("Use one HTTPS origin with a specific host, optional non-default port and no path.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token) or len(set(token)) < 12:
            raise ValueError(
                f"Set {ADMIN_TOKEN_ENV} to a fresh random token generated with secrets.token_urlsafe(32)."
            )
        self.origin = origin
        self._authorization = b"Basic " + base64.b64encode(f"worker:{token}".encode())
        self._tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._tls.minimum_version = ssl.TLSVersion.TLSv1_2
        self._tls.load_cert_chain(cert, key, password=lambda: b"")
        self._exit = threading.Event()
        self._stopped = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = asyncio.Event()
        self._app = web.Application(middlewares=[self._authenticate])

    @web.middleware
    async def _authenticate(self, request: web.Request, handler: Handler) -> web.StreamResponse:
        """Check the listener and credentials before routing, including unknown paths and static assets."""
        if not request.secure or f"https://{request.host.lower()}" != self.origin:
            raise web.HTTPForbidden()
        supplied = request.headers.get("Authorization", "").encode("utf-8", errors="replace")
        if not secrets.compare_digest(supplied, self._authorization):
            raise web.HTTPUnauthorized(
                headers={"WWW-Authenticate": 'Basic realm="Horde worker"', "Cache-Control": "no-store"},
            )
        return await handler(request)

    async def _index(self, _request: web.Request) -> web.Response:
        raise web.HTTPFound(location="/native", headers={"Cache-Control": "no-store"})

    def register(self, host_address: tuple[str, int], config_path: Path | None) -> None:
        """Mount only native handlers, retaining the host file check and the browser CSRF check."""
        from horde_worker_regen.dashboard.server import DashboardServer

        self._app.router.add_get("/", self._index)
        DashboardServer(host_address, config_path=config_path, trusted_origin=self.origin).register(self._app)

    async def _make_app(self) -> web.Application:
        return self._app

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._exit.is_set():
            return
        runner = web.AppRunner(self._app, access_log=None, shutdown_timeout=5.0)
        await runner.setup()
        try:
            await web.TCPSite(runner, self.host, self.port, ssl_context=self._tls).start()
            print(f"Authenticated worker administration at {self.origin}/native")
            await self._stop.wait()
        finally:
            await runner.cleanup()

    def serve(self, debug: bool = False) -> None:  # noqa: FBT001, FBT002, ARG002
        """Run the TLS listener on this thread until interrupted or the host exits."""
        try:
            asyncio.run(self._run())
        except KeyboardInterrupt:
            self._exit.set()
        finally:
            self._stopped.set()

    def request_threadsafe_exit(self) -> None:
        """Wake the serving loop even if shutdown races with startup."""
        self._exit.set()
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)

    def wait_stopped(self, timeout: float) -> bool:
        """Wait for aiohttp cleanup to complete."""
        return self._stopped.wait(timeout)
