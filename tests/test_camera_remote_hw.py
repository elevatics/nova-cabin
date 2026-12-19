"""Remote-mode Camera start/stop drive the peripheral daemon's camera power."""
from __future__ import annotations

import asyncio
import threading

from cabin.vision.camera import Camera


def _cam(calls: list[str]) -> Camera:
    cam = Camera(fetch_jpeg_fn=lambda: None, remote_power_fn=calls.append)
    return cam


def test_remote_stop_powers_daemon_camera_off() -> None:
    calls: list[str] = []
    cam = _cam(calls)
    cam.start()
    cam.stop()
    cam.flush_remote_power()
    assert calls == ["start", "stop"]


def test_start_after_stop_rearms_daemon() -> None:
    calls: list[str] = []
    cam = _cam(calls)
    cam.start()
    cam.stop()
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
    assert calls == ["start", "stop"]
