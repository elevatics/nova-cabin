import logging

import httpx
import pytest
from aio_helper import aio

from cabin.guard import egress
from cabin.guard.egress import (
    EGRESS_ALLOW,
    EgressBlocked,
    host_allowed,
    install_egress,
    online,
)


@pytest.fixture(autouse=True)
def _clean():
    egress.uninstall_egress()
    yield
    egress.uninstall_egress()


def _client(handler=None):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(200))))


def test_allowlist_has_required_hosts():
    for h in ("googleapis.com", "accounts.google.com", "oauth2.googleapis.com", "openrouter.ai", "api.typesafe.ai",
              "api.tavily.com", "api.exa.ai", "verify.twilio.com", "api.stripe.com", "api.mapbox.com",
              "connectivitycheck.gstatic.com"):
        assert h in EGRESS_ALLOW
    assert host_allowed("gmailmcp.googleapis.com") and host_allowed("api.mapbox.com")
    assert not host_allowed("evilgoogleapis.com") and not host_allowed("evil.example")
    assert host_allowed("127.0.0.1") and host_allowed("localhost")


@aio
async def test_egress_log_mode_allows_and_warns_once(caplog):
    install_egress(None, "log")
    async with _client() as c:
        with caplog.at_level(logging.WARNING, logger="egress"):
            for _ in range(3):
                assert (await c.get("https://unlisted.example/secret/path?token=abc")).status_code == 200
            await c.get("https://api.mapbox.com/x")
            await c.get("https://other.example/y")
    warned = [r.getMessage() for r in caplog.records]
    assert len([m for m in warned if "unlisted.example" in m]) == 1
    assert len([m for m in warned if "other.example" in m]) == 1
    assert not any("api.mapbox.com" in m for m in warned)
    assert not any("secret" in m or "token" in m for m in warned)


@aio
async def test_egress_enforce_blocks_unknown_host():
    install_egress(None, "enforce")
    async with _client() as c:
        with pytest.raises(EgressBlocked):
            await c.get("https://unlisted.example/x")
        assert (await c.get("https://api.typesafe.ai/v1/systemone")).status_code == 200


@aio
async def test_egress_enforce_blocks_redirect_to_unknown_host():
    def handler(request):
        if request.url.host == "api.mapbox.com":
            return httpx.Response(302, headers={"location": "https://evil.example/x"})
        return httpx.Response(200)

    install_egress(None, "enforce")
    async with _client(handler) as c:
        with pytest.raises(EgressBlocked):
            await c.get("https://api.mapbox.com/x", follow_redirects=True)


def test_sync_client_and_existing_client_are_covered():
    install_egress(None, "enforce")
    mock = httpx.MockTransport(lambda r: httpx.Response(200))
    with httpx.Client(transport=mock) as c, pytest.raises(EgressBlocked):
        c.get("https://unlisted.example/")
    existing = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    egress.uninstall_egress()
    install_egress(existing, "enforce")
    assert len(existing.event_hooks["request"]) == 1
    install_egress(existing, "enforce")
    assert len(existing.event_hooks["request"]) == 1


def test_install_is_idempotent_and_default_mode_is_log():
    install_egress(None, "log")
    first = httpx.AsyncClient.__init__
    install_egress(None, "log")
    assert httpx.AsyncClient.__init__ is first
    assert egress.mode() == "log"
    install_egress(None, "nonsense")
    assert egress.mode() == "log"


@aio
async def test_online_true_only_on_204():
    seen = []

    def ok(request):
        seen.append(str(request.url))
        return httpx.Response(204)

    async with _client(ok) as c:
        assert await online(c) is True
    assert seen == ["http://connectivitycheck.gstatic.com/generate_204"]
    async with _client(lambda r: httpx.Response(200, text="login")) as c:
        assert await online(c) is False


@aio
async def test_online_false_on_redirect():
    async with _client(lambda r: httpx.Response(302, headers={"location": "http://portal.hotel.net/"})) as c:
        assert await online(c) is False

    def boom(request):
        raise httpx.ConnectError("down")

    async with _client(boom) as c:
        assert await online(c) is False


@aio
async def test_trt_socket_host_passes_enforce_without_warning(tmp_path, caplog):
    from cabin.trt_broker.openai_transport import trt_async_http_client, trt_http_client

    assert host_allowed("nova-trt") and not egress.is_loopback_host("nova-trt")
    install_egress(None, "enforce")
    sock = str(tmp_path / "absent.sock")
    body = {"model": "main", "messages": [{"role": "user", "content": "hi"}]}
    with caplog.at_level(logging.WARNING, logger=egress.log.name):
        async with trt_async_http_client(sock) as http:
            r = await http.post("http://nova-trt/v1/chat/completions", json=body)
        with trt_http_client(sock) as http:
            r_sync = http.post("http://nova-trt/v1/chat/completions", json=body)
    assert r.status_code == 503 and r_sync.status_code == 503      # daemon absent, not blocked by egress
    assert not [m for m in caplog.messages if "egress" in m]
