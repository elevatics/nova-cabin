"""RemoteFaceClient drives the Pi's F455 for the Face tab, phone change, checkout and presence."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cabin.config import Settings
from cabin.driver.consent import ConsentStore
from cabin.driver.face_enroll import FaceEnroll
from cabin.peripherals.client import PeripheralClient
from cabin.presence.identity import F455Identity
from cabin.services.driveauth_bridge import RemoteFaceClient, RemoteFaceVerifier

SECRET = "a_very_secret_test_token_key_with_32_plus_chars"
URL = "https://192.0.2.10:8770"


class Daemon:
    """A canned peripheral daemon behind an httpx mock transport."""

    def __init__(self, **kw):
        self.users = kw.get("users", ["u1"])
        self.available = kw.get("available", True)     # /users: false while an operation holds the device
        self.present = kw.get("present", True)         # /status: the camera is plugged in and its SDK loads
        self.enroll_reply = kw.get("enroll", {"matched": True, "user_id": "u-new", "spoof_detected": False,
                                              "status": "Success", "available": True, "latency_ms": 12.0})
        self.auth_reply = kw.get("auth", {"authenticated": True, "driver_id": "u1", "confidence": 0.9,
                                          "spoof_detected": False, "available": True, "status": "Success",
                                          "reason": "matched"})
        self.calls: list[tuple[str, str, dict | None, float | None]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, body, request.extensions.get("timeout", {}).get("read")))
        assert request.headers["authorization"].startswith("Bearer ")
        path = request.url.path
        if path == "/api/faceid/users":
            return httpx.Response(200, json={"users": self.users, "available": self.available})
        if path == "/api/faceid/status":
            return httpx.Response(200, json={"available": self.present, "backend": "f455"})
        if path == "/api/faceid/enroll":
            return httpx.Response(200, json=self.enroll_reply)
        if path == "/api/faceid/remove":
            return httpx.Response(200, json={"removed": body["user_id"] in self.users})
        if path == "/api/faceid/cancel":
            return httpx.Response(200, json={"ok": True})
        if path == "/api/faceid/authenticate":
            return httpx.Response(200, json=self.auth_reply)
        return httpx.Response(404)


def make_client(daemon: Daemon | None = None, *, down: bool = False):
    daemon = daemon or Daemon()

    def handler(request):
        if down:
            raise httpx.ConnectError("down")
        return daemon.handler(request)

    sync = httpx.Client(transport=httpx.MockTransport(handler))
    asynchronous = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    peripheral = PeripheralClient(URL, SECRET, http_client=asynchronous)
    return RemoteFaceClient(peripheral, sync_client=sync), daemon


def test_client_covers_the_enroll_service_interface():
    client, daemon = make_client()
    assert client.hub is None
    assert client.device_present() is True
    assert client.list_users() == ["u1"]
    assert client.remove_user("u1") is True and client.remove_user("nobody") is False
    client.cancel()
    res = client.enroll("u-new", 30.0)
    assert res.matched and res.user_id == "u-new" and res.status == "Success" and res.latency_ms == 12.0
    enroll_call = next(c for c in daemon.calls if c[1] == "/api/faceid/enroll")
    assert enroll_call[2] == {"user_id": "u-new", "timeout_s": 30.0}
    assert enroll_call[3] > 30.0                       # the HTTP wait outlasts the camera's own timeout


def test_busy_enroll_is_a_failed_result_not_an_error():
    busy = {"matched": False, "user_id": None, "spoof_detected": False, "status": "Busy", "available": False,
            "latency_ms": 0.0}
    client, _ = make_client(Daemon(enroll=busy))
    res = client.enroll("u-new")
    assert not res.matched and res.status == "Busy" and res.available is False


def test_camera_presence_ignores_a_busy_device():
    client, daemon = make_client(Daemon(available=False))        # an enroll or scan holds the device
    assert client.device_present() is True
    assert all(c[1] != "/api/faceid/users" for c in daemon.calls)


def test_unplugged_camera_probe():
    client, _ = make_client(Daemon(present=False))
    assert client.device_present() is False


def test_network_failure_degrades_without_raising():
    client, _ = make_client(down=True)
    assert client.device_present() is False
    assert client.list_users() == []
    assert client.remove_user("u1") is False
    client.cancel()
    res = client.enroll("u-new")
    assert not res.matched and res.available is False and res.status == "Unavailable"
    assert client.authenticate(1.0).available is False


def remote_engine(tmp_path: Path):
    cfg = Settings({"PERIPHERAL_MODE": "remote", "PERIPHERAL_URL": URL, "SESSION_TOKEN_SECRET": SECRET})
    events: list = []
    return SimpleNamespace(cfg=cfg, payment=None, emit=lambda k, v: events.append((k, v)))


def test_face_enroll_picks_the_remote_client_in_remote_mode(tmp_path):
    face = FaceEnroll(remote_engine(tmp_path), home=tmp_path)
    assert isinstance(face._svc().client, RemoteFaceClient)


def test_injected_client_wins_over_remote(tmp_path):
    sentinel = object()
    face = FaceEnroll(remote_engine(tmp_path), home=tmp_path, client=sentinel)
    assert face._svc().client is sentinel


def test_local_mode_keeps_the_usb_client(tmp_path, monkeypatch):
    from driveos.biometrics import f455

    made = []
    monkeypatch.setattr(f455, "F455Client", lambda lib: made.append(lib) or SimpleNamespace(hub=None))
    engine = SimpleNamespace(cfg=Settings({"PERIPHERAL_MODE": "local"}), payment=None, emit=lambda *a: None)
    FaceEnroll(engine, home=tmp_path)._svc()
    assert len(made) == 1


async def settle(face):
    for _ in range(100):
        await asyncio.sleep(0.01)
        if face.state()["stage"] not in ("capturing", "deleting"):
            return


def test_link_writes_the_map_presence_reads(tmp_path):
    from driveos.biometrics.f455 import FaceUserMap

    dup = {"matched": False, "user_id": None, "spoof_detected": False, "status": "DuplicateFaceprints",
           "available": True, "latency_ms": 5.0}
    client, _daemon = make_client(Daemon(enroll=dup, auth={"authenticated": True, "driver_id": "chip-user",
                                                         "confidence": 0.9, "spoof_detected": False,
                                                         "available": True, "status": "Success",
                                                         "reason": "matched"}))
    store = ConsentStore(tmp_path)
    store.set("face", True)
    face = FaceEnroll(remote_engine(tmp_path), home=tmp_path, consent=store, client=client)

    async def go():
        await face.refresh()
        assert face.state()["degraded"] is False
        await face.start("Alex", "new")
        await settle(face)
        assert face.state()["stage"] == "link_confirm"
        await face.link()
        await settle(face)
        await face.refresh()

    asyncio.run(go())
    st = face.state()
    assert st["stage"] == "done" and st["profiles"][0]["linked"] is True
    pid = st["profiles"][0]["id"]
    users = FaceUserMap(tmp_path)
    assert users.get(pid) == "chip-user" and users.profile_for_user("chip-user") == pid

    # presence then names the profile from the same map instead of reporting an unlinked face
    engine = SimpleNamespace(payment=SimpleNamespace(bridge=SimpleNamespace(face_client=lambda: client)),
                             driver_sheet=None)
    seen = asyncio.run(F455Identity(engine).check(2.0))
    assert seen.matched and users.profile_for_user(seen.user_id) == pid


def test_checkout_face_approval_passes_with_a_remote_scan():
    client, _ = make_client()
    res = asyncio.run(RemoteFaceVerifier(client).verify(2.0))
    assert res.success and res.outcome == "accept" and res.driver_id == "u1"


def test_checkout_face_approval_refuses_when_the_pi_is_down():
    client, _ = make_client(down=True)
    res = asyncio.run(RemoteFaceVerifier(client).verify(2.0))
    assert not res.success and res.outcome == "unavailable"


def test_phone_change_face_stage_with_a_remote_verifier(tmp_path):
    from cabin.driver.phone_change import PhoneChange

    auth = {"authenticated": True, "driver_id": "face_dad", "confidence": 0.9, "spoof_detected": False,
            "available": True, "status": "Success", "reason": "matched"}
    client, _ = make_client(Daemon(auth=auth))
    verifier = RemoteFaceVerifier(client)
    bridge = SimpleNamespace(verifier_for=lambda m, h: verifier, simulated=False)

    gate = _gate(PhoneChange, bridge, want="face_dad")
    asyncio.run(gate._face_gate())

    other = _gate(PhoneChange, bridge, want="face_kid")
    with pytest.raises(Exception, match="belong"):
        asyncio.run(other._face_gate())


def _gate(PhoneChange, bridge, want):
    gate = PhoneChange.__new__(PhoneChange)
    gate.engine = SimpleNamespace(payment=SimpleNamespace(bridge=bridge), explicit_sim=False)
    gate._bridge = lambda: bridge
    gate._expected_user = lambda: want
    gate._identifiable = dict
    gate.timeout_s = 2.0
    gate.caption = ""
    gate.on_change = lambda: None
    gate._autolink = ""
    gate.op = "phone"
    return gate
