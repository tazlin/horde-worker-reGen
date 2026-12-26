"""Check the native-only HTTPS server, including its fail-closed startup path."""

from __future__ import annotations

import os
import secrets
import shutil
import ssl
import subprocess
from pathlib import Path

import pytest
from aiohttp import encode_basic_auth, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from horde_worker_regen.dashboard.admin import ADMIN_TOKEN_ENV, AdminServer
from horde_worker_regen.tui import web as launcher


def test_admin_startup_refuses_partial_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leaving out a certificate, token or origin must never fall through to plain HTTP."""
    monkeypatch.delenv(ADMIN_TOKEN_ENV, raising=False)
    with pytest.raises(SystemExit):
        launcher._admin_server(launcher._parse_args(["--native-admin-origin", "https://worker.example"]))
    monkeypatch.setenv(ADMIN_TOKEN_ENV, secrets.token_urlsafe(32))
    with pytest.raises(SystemExit):
        launcher._admin_server(launcher._parse_args([]))
    assert ADMIN_TOKEN_ENV not in os.environ


@pytest.mark.parametrize(
    "origin",
    ["http://worker.example", "https://worker.example/path", "https://0.0.0.0:8000", "https://name@host", "https://"],
)
def test_admin_requires_a_specific_https_origin(origin: str) -> None:
    """Reject an origin without HTTPS or a specific host, and one with a path or credentials."""
    with pytest.raises(ValueError):
        AdminServer(origin, Path("cert"), Path("key"), secrets.token_urlsafe(32))


def test_admin_refuses_short_token() -> None:
    """Reject a human-entered password before opening the certificate files."""
    with pytest.raises(ValueError, match=ADMIN_TOKEN_ENV):
        AdminServer("https://worker.example", Path("cert"), Path("key"), "short")


async def test_admin_checks_every_resource_before_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The terminal route is not mounted, and a request without credentials or TLS is refused."""
    monkeypatch.setattr(ssl.SSLContext, "load_cert_chain", lambda *a, **kw: None)
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv(ADMIN_TOKEN_ENV, token)
    server = launcher._admin_server(
        launcher._parse_args(
            ["--native-admin-origin", "https://worker.example", "--tls-cert", "cert", "--tls-key", "key"]
        )
    )
    assert server is not None and ADMIN_TOKEN_ENV not in os.environ
    server.register(("127.0.0.1", 0), Path("bridgeData.yaml"))
    app = await server._make_app()
    assert "/ws" not in {resource.canonical for resource in app.router.resources()}

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(text="allowed")

    headers = {"Host": "worker.example"}
    for path in ("/", "/ws", "/native", "/native/assets/dashboard.js", "/native/api/config", "/native/api/state"):
        request = make_mocked_request("GET", path, headers, sslcontext=server._tls)
        with pytest.raises(web.HTTPUnauthorized):
            await server._authenticate(request, handler)
    headers["Authorization"] = encode_basic_auth("worker", token)
    with pytest.raises(web.HTTPForbidden):
        await server._authenticate(make_mocked_request("GET", "/native", headers), handler)
    request = make_mocked_request("GET", "/native", headers, sslcontext=server._tls)
    assert (await server._authenticate(request, handler)).status == 200


@pytest.mark.slow
async def test_real_tls_native_routes(tmp_path: Path) -> None:
    """A trusted TLS client can read state but cannot bypass the origin and CSRF guard."""
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("OpenSSL CLI unavailable")
    cert, key, config = (tmp_path / name for name in ("certificate.pem", "key.pem", "openssl.cnf"))
    config.write_text(
        "[req]\nprompt=no\ndistinguished_name=dn\nx509_extensions=ext\n"
        "[dn]\nCN=127.0.0.1\n[ext]\nsubjectAltName=IP:127.0.0.1\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            openssl,
            "req",
            "-config",
            str(config),
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        timeout=15,
        capture_output=True,
    )
    token = secrets.token_urlsafe(32)
    server = AdminServer("https://127.0.0.1", cert, key, token)
    server.register(("127.0.0.1", 0), None)
    listener = TestServer(await server._make_app())
    context = ssl.create_default_context(cafile=str(cert))
    await listener.start_server(ssl=server._tls)
    async with TestClient(listener) as client:
        headers = {"Host": "127.0.0.1"}
        response = await client.get("/native/api/state", ssl=context, headers=headers)
        assert response.status == 401
        headers["Authorization"] = encode_basic_auth("worker", token)
        response = await client.get("/native/api/state", ssl=context, headers=headers)
        assert response.status == 200
        response = await client.post("/native/api/action", ssl=context, headers=headers, json={"action": "start"})
        assert response.status == 403
        response = await client.get("/ws", ssl=context, headers=headers)
        assert response.status == 404
