"""The peripheral daemon lists, enrolls, removes and cancels F455 faces, one device operation at a time."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from cabin.peripherals.client import PeripheralClient
from cabin.peripherals.daemon import LocalPeripheralProvider
from cabin.peripherals.daemon import create_app as create_peripheral_app
from cabin.server import auth

SECRET = "a_very_secret_test_token_key_with_32_plus_chars"
F455 = "/dev/v4l/by-id/usb-Intel_Intel_F450_0-video-index0"


@dataclass
class FakeResult:
    matched: bool = False
    user_id: str | None = None
    spoof_detected: bool = False
    status: str = "Unavailable"
    available: bool = True
    latency_ms: float = 0.0
    template: bytes = b"secret"

    def public(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "user_id": self.user_id,
            "spoof_detected": self.spoof_detected,
            "status": self.status,
            "available": self.available,
            "latency_ms": self.latency_ms,
            "template": self.template,
        }


@dataclass
class FakeF455:
    users: list[str] = field(default_factory=lambda: ["alice", "bob"])
    gate: threading.Event | None = None
    entered: threading.Event = field(default_factory=threading.Event)
    auth_gate: threading.Event | None = None
    auth_entered: threading.Event = field(default_factory=threading.Event)
    cancelled: int = 0
    enroll_error: Exception | None = None
    enrolled: list[tuple[str, float]] = field(default_factory=list)

    def list_users(self) -> list[str]:
        return list(self.users)

    def remove_user(self, user_id: str) -> bool:
        if user_id in self.users:
            self.users.remove(user_id)
            return True
        return False

    def enroll(self, user_id: str, timeout_s: float = 30.0) -> FakeResult:
        self.enrolled.append((user_id, timeout_s))
        if self.enroll_error is not None:
            raise self.enroll_error
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5.0)
        self.users.append(user_id)
        return FakeResult(matched=True, user_id=user_id, status="Success", latency_ms=12.0)

    def authenticate(self, timeout_s: float) -> FakeResult:
        self.auth_entered.set()
        if self.auth_gate is not None and not self.auth_gate.is_set():
            self.auth_gate.wait(5.0)
        return FakeResult(matched=True, user_id="alice", status="Success")

    def cancel(self) -> None:
        self.cancelled += 1
        if self.gate is not None:
            self.gate.set()
        if self.auth_gate is not None:
            self.auth_gate.set()


def _provider(fake: FakeF455, *, present: bool = True, problem: str = "") -> LocalPeripheralProvider:
    return LocalPeripheralProvider(
        start_gpsd=False,
        f455_glob_fn=lambda pat: [F455] if present and "F45" in pat else [],
        camera_glob_fn=lambda _p: [],
        f455_sdk_probe=lambda: problem,
        f455_client_factory=lambda: fake,
    )


def _hdr() -> dict[str, str]:
    return {"Authorization": f"Bearer {auth.mint_token(SECRET, subject='manage-test')}"}


def test_list_users_and_remove() -> None:
    fake = FakeF455()
    prov = _provider(fake)
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            assert tc.get("/api/faceid/users").status_code == 401
            assert tc.get("/api/faceid/users", headers=_hdr()).json() == {"users": ["alice", "bob"], "available": True}
            r = tc.post("/api/faceid/remove", headers=_hdr(), json={"user_id": "bob"})
            assert r.json() == {"removed": True}
            r = tc.post("/api/faceid/remove", headers=_hdr(), json={"user_id": "bob"})
            assert r.json() == {"removed": False}
            assert tc.get("/api/faceid/users", headers=_hdr()).json()["users"] == ["alice"]
    finally:
        prov._stop.set()


def test_users_unavailable_without_device() -> None:
    prov = _provider(FakeF455(), present=False)
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            assert tc.get("/api/faceid/users", headers=_hdr()).json() == {"users": [], "available": False}
            assert tc.post("/api/faceid/remove", headers=_hdr(), json={"user_id": "x"}).json() == {"removed": False}
    finally:
        prov._stop.set()


def test_enroll_returns_sanitized_public_result() -> None:
    fake = FakeF455()
    prov = _provider(fake)
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            assert tc.post("/api/faceid/enroll", json={"user_id": "carol"}).status_code == 401
            r = tc.post("/api/faceid/enroll", headers=_hdr(), json={"user_id": "carol", "timeout_s": 12})
            assert r.status_code == 200
            body = r.json()
            assert body == {
                "matched": True,
                "user_id": "carol",
                "spoof_detected": False,
                "status": "Success",
                "available": True,
                "latency_ms": 12.0,
            }
            assert fake.enrolled == [("carol", 12.0)]
    finally:
        prov._stop.set()


@pytest.mark.parametrize("bad", ["", "a b", "x" * 65, "bad/../id", "é", None, 7])
def test_user_id_is_validated(bad: Any) -> None:
    fake = FakeF455()
    prov = _provider(fake)
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            for path in ("/api/faceid/enroll", "/api/faceid/remove"):
                assert tc.post(path, headers=_hdr(), json={"user_id": bad}).status_code == 400
            assert fake.enrolled == []
    finally:
        prov._stop.set()


def test_user_id_accepts_the_full_alphabet_and_length() -> None:
    fake = FakeF455()
    prov = _provider(fake)
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            uid = "A-z_9." + "x" * 58
            assert len(uid) == 64
            assert tc.post("/api/faceid/enroll", headers=_hdr(), json={"user_id": uid}).status_code == 200
    finally:
        prov._stop.set()


def test_enroll_without_device_is_unavailable() -> None:
    prov = _provider(FakeF455(), problem="rsid_py mismatch")
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            body = tc.post("/api/faceid/enroll", headers=_hdr(), json={"user_id": "carol"}).json()
            assert body["available"] is False and body["matched"] is False
            assert body["status"] == "Unavailable"
    finally:
        prov._stop.set()


def test_authenticate_is_busy_during_enroll_and_cancel_ends_it() -> None:
    fake = FakeF455(gate=threading.Event())
    prov = _provider(fake)
    out: dict[str, Any] = {}
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            t = threading.Thread(
                target=lambda: out.update(tc.post("/api/faceid/enroll", headers=_hdr(), json={"user_id": "carol"}).json())
            )
            t.start()
            assert fake.entered.wait(2.0)
            busy = tc.post("/api/faceid/authenticate", headers=_hdr(), json={"timeout_s": 1}).json()
            assert busy["available"] is False
            assert busy["status"] == "Busy"
            assert busy["reason"] == "busy"
            assert busy["authenticated"] is False
            assert tc.post("/api/faceid/cancel", headers=_hdr()).json() == {"ok": True}
            t.join(3.0)
            assert not t.is_alive()
            assert fake.cancelled == 1
            assert out["matched"] is True
            ok = tc.post("/api/faceid/authenticate", headers=_hdr(), json={"timeout_s": 1}).json()
            assert ok["authenticated"] is True and ok["driver_id"] == "alice"
    finally:
        fake.gate and fake.gate.set()
        prov._stop.set()


def test_list_during_enroll_times_out_unavailable() -> None:
    fake = FakeF455(gate=threading.Event())
    prov = _provider(fake)
    prov._f455_wait_s = 0.05
    t = threading.Thread(target=lambda: prov.faceid_enroll("carol", 5.0))
    try:
        t.start()
        assert fake.entered.wait(2.0)
        assert prov.faceid_users() == {"users": [], "available": False}
        assert prov.faceid_remove("alice") == {"removed": False}
    finally:
        fake.gate.set()  # type: ignore[union-attr]
        t.join(3.0)
        prov._stop.set()


def test_cancel_with_no_client_is_ok() -> None:
    prov = _provider(FakeF455())
    try:
        assert prov.faceid_cancel() == {"ok": True}
    finally:
        prov._stop.set()


def test_default_client_uses_the_driveos_preview_hub() -> None:
    from driveos.biometrics.f455 import F455Client
    from driveos.biometrics.preview import HUB

    assert F455Client(sdk=object()).hub is HUB


def test_client_methods_hit_the_endpoints() -> None:
    seen: list[tuple[str, str, bytes]] = []
    replies = {
        "/api/faceid/users": {"users": ["a"], "available": True},
        "/api/faceid/enroll": {"matched": True, "user_id": "a", "status": "Success", "available": True},
        "/api/faceid/remove": {"removed": True},
        "/api/faceid/cancel": {"ok": True},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        return httpx.Response(200, json=replies[request.url.path])

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            c = PeripheralClient("https://pi.test:8770", SECRET, http_client=http)
            assert (await c.faceid_users())["users"] == ["a"]
            assert (await c.faceid_enroll("a", 20.0))["matched"] is True
            assert (await c.faceid_remove("a"))["removed"] is True
            assert (await c.faceid_cancel())["ok"] is True

    asyncio.run(run())
    assert [(m, p) for m, p, _ in seen] == [
        ("GET", "/api/faceid/users"),
        ("POST", "/api/faceid/enroll"),
        ("POST", "/api/faceid/remove"),
        ("POST", "/api/faceid/cancel"),
    ]
    assert b'"user_id":"a"' in seen[1][2].replace(b" ", b"") and b"20.0" in seen[1][2]
    assert b'"user_id":"a"' in seen[2][2].replace(b" ", b"")


def test_authenticate_waits_for_another_authenticate() -> None:
    fake = FakeF455(auth_gate=threading.Event())
    prov = _provider(fake)
    first: dict[str, Any] = {}
    second: dict[str, Any] = {}
    t1 = threading.Thread(target=lambda: first.update(prov.faceid_authenticate(5.0)))
    t2 = threading.Thread(target=lambda: second.update(prov.faceid_authenticate(5.0)))
    try:
        t1.start()
        assert fake.auth_entered.wait(2.0)
        t2.start()
        t2.join(0.3)
        assert t2.is_alive()  # waiting for the lock, not refused
        fake.auth_gate.set()  # type: ignore[union-attr]
        t1.join(3.0)
        t2.join(3.0)
        assert first["authenticated"] is True
        assert second["authenticated"] is True and second["status"] == "Success"
    finally:
        fake.auth_gate.set()  # type: ignore[union-attr]
        prov._stop.set()


def test_authenticate_gives_up_with_unavailable_when_the_wait_runs_out() -> None:
    fake = FakeF455(auth_gate=threading.Event())
    prov = _provider(fake)
    prov._f455_wait_s = 0.05
    t1 = threading.Thread(target=lambda: prov.faceid_authenticate(0.5))
    try:
        t1.start()
        assert fake.auth_entered.wait(2.0)
        res = prov.faceid_authenticate(0.0)
        assert res["authenticated"] is False and res["available"] is False
        assert res["reason"] == "f455_unavailable"
    finally:
        fake.auth_gate.set()  # type: ignore[union-attr]
        t1.join(3.0)
        prov._stop.set()


def test_enroll_cancels_a_running_authenticate_and_proceeds() -> None:
    fake = FakeF455(auth_gate=threading.Event())
    prov = _provider(fake)
    scan: dict[str, Any] = {}
    t = threading.Thread(target=lambda: scan.update(prov.faceid_authenticate(30.0)))
    try:
        t.start()
        assert fake.auth_entered.wait(2.0)
        res = prov.faceid_enroll("carol", 5.0)
        assert res["matched"] is True and res["status"] == "Success"
        assert fake.cancelled == 1
        t.join(3.0)
        assert not t.is_alive()
    finally:
        fake.auth_gate.set()  # type: ignore[union-attr]
        prov._stop.set()


def test_enroll_returns_busy_when_the_scan_does_not_end() -> None:
    fake = FakeF455(auth_gate=threading.Event())
    fake.cancel = lambda: None  # type: ignore[method-assign]
    prov = _provider(fake)
    prov._f455_enroll_wait_s = 0.1
    t = threading.Thread(target=lambda: prov.faceid_authenticate(30.0))
    try:
        t.start()
        assert fake.auth_entered.wait(2.0)
        res = prov.faceid_enroll("carol", 5.0)
        assert res["status"] == "Busy" and res["available"] is False and res["matched"] is False
        assert prov._f455_enrolling is False
        assert fake.enrolled == []
    finally:
        fake.auth_gate.set()  # type: ignore[union-attr]
        t.join(3.0)
        prov._stop.set()


def test_enroll_failure_releases_the_lock_and_flag() -> None:
    fake = FakeF455(enroll_error=RuntimeError("sdk exploded"))
    prov = _provider(fake)
    try:
        res = prov.faceid_enroll("carol", 5.0)
        assert res["status"] == "Unavailable" and res["available"] is False
        assert prov._f455_enrolling is False
        assert prov._f455_lock.acquire(blocking=False)
        prov._f455_lock.release()
        assert prov.faceid_authenticate(1.0)["authenticated"] is True
    finally:
        prov._stop.set()


def test_enroll_timeout_is_clamped_to_one_to_120_seconds() -> None:
    fake = FakeF455()
    prov = _provider(fake)
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            for sent in (0, 999, 45):
                assert tc.post("/api/faceid/enroll", headers=_hdr(), json={"user_id": "c", "timeout_s": sent}).status_code == 200
            assert tc.post("/api/faceid/enroll", headers=_hdr(), json={"user_id": "c", "timeout_s": "soon"}).status_code == 200
        assert [t for _, t in fake.enrolled] == [1.0, 120.0, 45.0, 30.0]
    finally:
        prov._stop.set()


def test_remove_and_cancel_require_auth() -> None:
    prov = _provider(FakeF455())
    try:
        with TestClient(create_peripheral_app(prov, SECRET)) as tc:
            assert tc.post("/api/faceid/remove", json={"user_id": "bob"}).status_code == 401
            assert tc.post("/api/faceid/cancel").status_code == 401
    finally:
        prov._stop.set()


def test_enroll_clears_the_flag_when_cancel_raises() -> None:
    fake = FakeF455()
    prov = _provider(fake)

    def boom() -> dict[str, Any]:
        raise RuntimeError("cancel exploded")

    prov.faceid_cancel = boom  # type: ignore[method-assign]
    try:
        res = prov.faceid_enroll("carol", 5.0)
        assert res["status"] == "Unavailable" and res["available"] is False
        assert prov._f455_enrolling is False
        assert prov._f455_lock.acquire(blocking=False)
        prov._f455_lock.release()
        res = prov.faceid_authenticate(1.0)
        assert res["authenticated"] is True and res["status"] == "Success"
    finally:
        prov._stop.set()
