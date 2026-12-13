"""F455 preview frames reach the checkout tile when Face ID runs on a remote peripheral daemon."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from cabin.peripherals.client import PeripheralClient
from cabin.peripherals.daemon import LocalPeripheralProvider
from cabin.peripherals.daemon import create_app as create_peripheral_app
from cabin.server import auth

SECRET = "a_very_secret_test_token_key_with_32_plus_chars"


class FakeHub:
    """Stands in for the DriveOS preview hub inside the daemon process."""

    def __init__(self, *, live: bool, frame: bytes | None) -> None:
        self.live = live
        self.last_frame = frame

    def snapshot(self) -> dict:
        return {"preview": self.live, "face_state": "scanning" if self.live else "none"}


def _eventually(cond: Callable[[], bool], timeout_s: float = 2.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_daemon_serves_preview_only_while_a_scan_streams() -> None:
    hub = FakeHub(live=True, frame=b"DVPV-frame")
    prov = LocalPeripheralProvider(start_gpsd=False, camera_glob_fn=lambda _p: [], preview_hub=hub)
    hdr = {"Authorization": f"Bearer {auth.mint_token(SECRET, subject='preview-test')}"}
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            assert tc.get("/api/faceid/preview").status_code == 401

            r = tc.get("/api/faceid/preview", headers=hdr)
            assert r.status_code == 200
            assert r.content == b"DVPV-frame"
            assert r.headers["cache-control"] == "no-store"

            hub.live = False  # scan over: the last frame stays in the hub's RAM but is not served
            assert tc.get("/api/faceid/preview", headers=hdr).status_code == 204

            hub.live, hub.last_frame = True, None  # streaming, first frame not in yet
            assert tc.get("/api/faceid/preview", headers=hdr).status_code == 204
    finally:
        prov._stop.set()


def test_client_returns_the_frame_or_none_between_scans() -> None:
    replies = [httpx.Response(200, content=b"F"), httpx.Response(204)]
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return replies.pop(0)

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = PeripheralClient("https://pi.test:8770", SECRET, http_client=http)
            assert await client.get_faceid_preview() == b"F"
            assert await client.get_faceid_preview() is None

    asyncio.run(run())
    assert paths == ["/api/faceid/preview", "/api/faceid/preview"]


def test_remote_preview_polls_only_while_the_tile_asks_and_forgets_the_frame() -> None:
    from cabin.services.face_preview import RemoteFacePreview

    state: dict = {"frame": b"frame", "calls": 0}

    def fetch() -> bytes | None:
        state["calls"] += 1
        return state["frame"]

    feed = RemoteFacePreview(fetch, interval_s=0.01, idle_s=0.15)
    try:
        assert state["calls"] == 0  # nothing touches the network until the tile asks
        assert _eventually(lambda: feed.latest() == b"frame")

        state["frame"] = None  # scan over: the daemon answers 204
        assert _eventually(lambda: feed.latest() is None)

        time.sleep(0.3)  # tile hidden: no more asks, so polling winds down
        settled = state["calls"]
        time.sleep(0.3)
        assert state["calls"] == settled
        assert not feed.running
    finally:
        feed.close()


def test_fetch_errors_blank_the_tile_without_stopping_the_poller() -> None:
    from cabin.services.face_preview import RemoteFacePreview

    state: dict = {"fail": True}

    def fetch() -> bytes | None:
        if state["fail"]:
            raise httpx.ConnectError("pi unreachable")
        return b"back"

    feed = RemoteFacePreview(fetch, interval_s=0.01, idle_s=1.0)
    try:
        assert _eventually(lambda: feed.latest() is None and feed.running)
        time.sleep(0.05)  # several failed fetches
        assert feed.latest() is None and feed.running
        state["fail"] = False
        assert _eventually(lambda: feed.latest() == b"back")
    finally:
        feed.close()


def test_provider_draws_the_remote_frame() -> None:
    pytest.importorskip("PySide6.QtQuick")
    from driveos.biometrics.preview import pack_frame
    from PySide6.QtCore import QSize

    from cabin.services.face_preview import FacePreviewProvider

    frame = pack_frame(1, 8, 8, b"\x00\xf8" * 64)

    class Remote:
        def latest(self) -> bytes | None:
            return frame

    img = FacePreviewProvider(Remote()).requestImage("frame", QSize(), QSize())
    assert (img.width(), img.height()) == (8, 8)


def test_remote_feed_is_built_only_for_a_remote_face_id_over_tls() -> None:
    from cabin.config import Settings
    from cabin.services.face_preview import remote_preview_fetcher

    remote = {"PERIPHERAL_MODE": "remote", "SESSION_TOKEN_SECRET": SECRET}
    assert remote_preview_fetcher(Settings({"PERIPHERAL_MODE": "local"})) is None
    assert remote_preview_fetcher(Settings(remote)) is None  # remote without a URL
    assert remote_preview_fetcher(Settings(remote | {"PERIPHERAL_URL": "http://192.0.2.10:8770"})) is None
    assert callable(remote_preview_fetcher(Settings(remote | {"PERIPHERAL_URL": "https://192.0.2.10:8770"})))


def test_remote_feed_fetches_over_http_across_poller_restarts() -> None:
    import socket
    import threading

    import uvicorn

    from cabin.config import Settings
    from cabin.services.face_preview import RemoteFacePreview, remote_preview_fetcher

    hub = FakeHub(live=True, frame=b"DVPV-over-http")
    prov = LocalPeripheralProvider(start_gpsd=False, camera_glob_fn=lambda _p: [], preview_hub=hub)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_peripheral_app(prov, SECRET), host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    feed = None
    try:
        assert _eventually(lambda: server.started, 5.0)
        fetch = remote_preview_fetcher(Settings({"PERIPHERAL_MODE": "remote", "SESSION_TOKEN_SECRET": SECRET,
                                                 "PERIPHERAL_URL": f"http://127.0.0.1:{port}"}))
        assert fetch is not None
        feed = RemoteFacePreview(fetch, interval_s=0.02, idle_s=0.1)
        assert _eventually(lambda: feed.latest() == b"DVPV-over-http")
        assert _eventually(lambda: not feed.running)  # tile hidden: the poller thread exits
        assert _eventually(lambda: feed.latest() == b"DVPV-over-http")  # shown again: a new thread, same loop
        hub.live = False
        assert _eventually(lambda: feed.latest() is None)
    finally:
        if feed is not None:
            feed.close()
        server.should_exit = True
        thread.join(5.0)
        prov._stop.set()
