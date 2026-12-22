"""Remote-mode Camera start/stop drive the peripheral daemon's camera power."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

from cabin.vision.camera import Camera


def _cam(calls: list[str]) -> Camera:
    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=calls.append)
    return cam


def test_remote_stop_powers_daemon_camera_off() -> None:
    calls: list[str] = []
    cam = _cam(calls)
    cam.start()
    cam.flush_remote_power()
    cam.stop()
    cam.flush_remote_power()
    assert calls == ["start", "stop"]


def test_start_after_stop_rearms_daemon() -> None:
    calls: list[str] = []
    cam = _cam(calls)
    cam.start()
    cam.flush_remote_power()
    cam.stop()
    cam.flush_remote_power()
    cam.start()
    cam.flush_remote_power()
    assert calls == ["start", "stop", "start"]


def test_muted_camera_never_powers_on() -> None:
    calls: list[str] = []
    cam = _cam(calls)
    cam.muted = True
    cam.start()
    cam.flush_remote_power()
    assert calls == []


def test_stop_without_remote_session_does_not_call_daemon() -> None:
    calls: list[str] = []
    cam = _cam(calls)
    cam.stop()
    cam.flush_remote_power()
    assert calls == []


def test_power_failure_is_swallowed() -> None:
    def boom(_action: str) -> None:
        raise RuntimeError("unreachable")

    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=boom)
    cam.start()
    cam.stop()
    cam.flush_remote_power()
    assert cam.ok is False


def test_stop_does_not_block_the_event_loop() -> None:
    gate = threading.Event()
    calls: list[str] = []

    def slow(action: str) -> None:
        gate.wait(5)
        calls.append(action)

    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=slow)

    async def run() -> None:
        cam.start()
        cam.stop()                 # returns while the power call is still pending
        assert calls == []
        gate.set()

    asyncio.run(run())
    cam.flush_remote_power()
    assert calls[-1] == "stop"



def test_failed_stop_is_retried_within_bound(monkeypatch) -> None:
    import cabin.vision.camera as mod

    monkeypatch.setattr(mod, "POWER_RETRY_DELAY_S", 0.01)
    attempts: list[str] = []

    def flaky(action: str) -> None:
        attempts.append(action)
        if action == "stop" and attempts.count("stop") < 3:
            raise RuntimeError("lost")

    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=flaky)
    cam.start()
    cam.flush_remote_power()
    cam.stop()
    cam.flush_remote_power()
    assert attempts.count("stop") == 3


def test_stop_retries_are_bounded(monkeypatch) -> None:
    import cabin.vision.camera as mod

    monkeypatch.setattr(mod, "POWER_RETRY_DELAY_S", 0.01)
    attempts: list[str] = []

    def dead(action: str) -> None:
        attempts.append(action)
        raise RuntimeError("down")

    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=dead)
    cam.start()
    cam.flush_remote_power()
    cam.stop()
    cam.flush_remote_power()
    assert attempts.count("stop") == mod.POWER_ATTEMPTS


def test_stop_drops_a_queued_start() -> None:
    gate = threading.Event()
    calls: list[str] = []

    def fn(action: str) -> None:
        calls.append(action)
        if len(calls) == 1:
            gate.wait(5)

    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=fn)
    cam.start()                        # first call occupies the worker
    cam.stop()
    cam.start()                        # queued behind it
    cam.stop()                         # drops the queued start
    gate.set()
    cam.flush_remote_power()
    assert calls == ["start", "stop", "stop"] or calls == ["start", "stop"]
    assert calls.count("start") == 1


def test_no_frame_fetch_after_stop_is_submitted() -> None:
    events: list[str] = []
    in_fetch = threading.Event()
    release = threading.Event()

    def fetch():
        events.append("get")
        in_fetch.set()
        release.wait(5)
        return None

    cam = Camera(fetch_jpeg_fn=fetch, remote_power_fn=lambda a: events.append(a))
    cam.start()
    cam.flush_remote_power()
    events.clear()
    t = threading.Thread(target=lambda: cam.latest(max_age_s=0))
    t.start()
    assert in_fetch.wait(5)
    cam.stop()
    cam.latest(max_age_s=0)            # must not fetch: camera is stopped
    release.set()
    t.join(5)
    cam.flush_remote_power()
    assert events == ["get", "stop"]


def test_plugin_close_flushes_the_queued_stop(monkeypatch) -> None:
    from types import SimpleNamespace

    from cabin.config import Settings
    from cabin.vision import plugin as vision_plugin

    calls: list[str] = []
    gate = threading.Event()

    def slow(action: str) -> None:
        gate.wait(0.3)
        calls.append(action)

    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=slow)

    class _Vlm:
        async def close(self) -> None:
            pass

    monkeypatch.setattr(vision_plugin, "Camera", lambda cfg=None: cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", lambda *a: SimpleNamespace(stop=lambda: asyncio.sleep(0)))
    monkeypatch.setattr(vision_plugin, "make_vlm", lambda *a, **kw: _Vlm())
    eng = SimpleNamespace(cfg=Settings({"VISION": "on"}), messages=[], system_extra=[], intercepts=[],
                          closers=[], llm=None, emit=lambda k, v: None)
    vision_plugin.install(eng)
    cam.start()

    async def run() -> None:
        for closer in eng.closers:
            await closer()

    asyncio.run(run())
    assert calls[-1] == "stop"
    cam.start()
    cam.flush_remote_power()
    assert not cam.ok and calls[-1] == "stop"


def test_preview_shutdown_joins_an_in_flight_fetch() -> None:
    from cabin.services.cabin_cam import CabinCamBridge, CabinCamFeed

    in_fetch = threading.Event()
    release = threading.Event()

    def fetch():
        in_fetch.set()
        release.wait(5)
        return None

    cam = SimpleNamespace(muted=False, ok=True, remote=True)
    feed = CabinCamFeed(lambda: cam, lambda: (fetch, lambda: None), interval_s=0.01)
    bridge = CabinCamBridge(feed, spawn=None, vlm_fn=lambda: None, frame_fn=lambda: None, speed_kmh_fn=lambda: 0.0)
    bridge.setOpen(True)
    assert in_fetch.wait(5)
    done = threading.Event()

    def shut() -> None:
        bridge.shutdown()
        done.set()

    threading.Thread(target=shut).start()
    assert not done.wait(0.1)
    release.set()
    assert done.wait(5)
    assert not feed.running


def test_shutdown_requires_inactive_ack(monkeypatch):
    calls = []
    client = SimpleNamespace(base_url="", tls_ca=None, auth_headers=dict)

    def post(url, **kwargs):
        calls.append(url.split("/")[-1])
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"ok": True, "active": True})

    monkeypatch.setattr("cabin.vision.camera.httpx.post", post)
    monkeypatch.setattr("cabin.vision.camera.POWER_RETRY_DELAY_S", 0)
    cam = Camera(peripheral_client=client)
    cam.start()
    cam.flush_remote_power()
    cam.stop()
    assert cam.flush_remote_power() is False
    assert calls == ["start", "stop", "stop", "stop"]
