"""The Camera tab: a preview feed that polls only while the panel is open, and one-at-a-time scene chips."""
from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from collections.abc import Callable

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest

from cabin.services import cabin_cam
from cabin.services.cabin_cam import CabinCamBridge, CabinCamFeed, CabinCamProvider


def _eventually(cond: Callable[[], bool], timeout_s: float = 2.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return False


def _jpeg(w: int = 64, h: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeCamera:
    def __init__(self, *, ok: bool = True, muted: bool = False, remote: bool = False) -> None:
        self.ok, self.muted, self.remote = ok, muted, remote
        self.starts = 0
        self.latest_calls = 0

    def start(self) -> None:
        self.starts += 1

    def latest(self, max_age_s: float | None = 2.0):
        self.latest_calls += 1
        return np.full((720, 1280, 3), 90, dtype=np.uint8)


def test_open_polls_remote_fetch_and_close_stops_it() -> None:
    cam = FakeCamera(remote=True)
    calls: list[int] = []

    def fetch() -> bytes | None:
        calls.append(1)
        return _jpeg()

    feed = CabinCamFeed(lambda: cam, lambda: (fetch, lambda: None), interval_s=0.01)
    assert feed.latest() is None and not feed.running
    feed.open()
    assert _eventually(lambda: feed.latest() is not None)
    assert feed.running
    feed.close()
    assert _eventually(lambda: not feed.running)
    assert feed.latest() is None
    seen = len(calls)
    time.sleep(0.08)
    assert len(calls) == seen
    assert cam.starts == 0


def test_local_camera_is_downscaled_to_the_preview_width() -> None:
    cam = FakeCamera(remote=False)
    feed = CabinCamFeed(lambda: cam, None, interval_s=0.01)
    feed.open()
    try:
        assert _eventually(lambda: feed.latest() is not None)
        with Image.open(io.BytesIO(feed.latest())) as im:
            assert im.width == cabin_cam.PREVIEW_MAX_W
            assert im.height == 360
    finally:
        feed.close()


def test_muted_camera_is_never_fetched_or_started() -> None:
    cam = FakeCamera(muted=True, remote=True)
    calls: list[int] = []
    feed = CabinCamFeed(lambda: cam, lambda: (lambda: calls.append(1) or _jpeg(), lambda: None), interval_s=0.01)
    feed.open()
    time.sleep(0.08)
    feed.close()
    assert calls == []
    assert cam.latest_calls == 0
    assert cam.starts == 0
    assert feed.latest() is None


def test_provider_returns_blank_without_a_frame_and_the_frame_when_present() -> None:
    QGuiApplication.instance() or QGuiApplication([])
    cam = FakeCamera(remote=True)
    feed = CabinCamFeed(lambda: cam, lambda: (lambda: _jpeg(64, 48), lambda: None), interval_s=0.01)
    prov = CabinCamProvider(feed)
    from PySide6.QtCore import QSize

    blank = prov.requestImage("1", QSize(), QSize())
    assert not blank.isNull() and blank.width() == 2
    feed.open()
    try:
        assert _eventually(lambda: feed.latest() is not None)
        img = prov.requestImage("2", QSize(), QSize())
        assert (img.width(), img.height()) == (64, 48)
    finally:
        feed.close()


class FakeVlm:
    def __init__(self, gate: threading.Event | None = None) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.gate = gate

    async def ask(self, frame, question_id: str, *, free_text: str | None = None) -> str:
        self.calls.append((question_id, free_text))
        if self.gate is not None:
            await asyncio.to_thread(self.gate.wait, 2.0)
        return f"answer:{question_id}"


class LoopThread:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.t = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.t.start()

    def spawn(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.t.join(2.0)
        self.loop.close()


_FRAME = object()


def _bridge(vlm, *, speed: float = 0.0, frame=_FRAME, loop: LoopThread | None = None, feed=None):
    QGuiApplication.instance() or QGuiApplication([])
    loop = loop or LoopThread()
    spawned: list[int] = []

    def spawn(coro):
        spawned.append(1)
        return loop.spawn(coro)

    async def frame_fn():
        return frame

    feed = feed or CabinCamFeed(lambda: None, None, interval_s=0.01)
    b = CabinCamBridge(feed, spawn=spawn, vlm_fn=lambda: vlm, frame_fn=lambda: frame_fn(),
                       speed_kmh_fn=lambda: speed)
    return b, spawned, loop


def test_open_close_slots_drive_the_feed() -> None:
    b, _, loop = _bridge(FakeVlm())
    try:
        assert b.open is False
        b.setOpen(True)
        assert b.open is True and b._feed.running
        b.toggle()
        assert b.open is False
        assert _eventually(lambda: not b._feed.running)
    finally:
        loop.stop()


def test_chip_runs_one_background_task_and_publishes_the_answer() -> None:
    vlm = FakeVlm()
    b, spawned, loop = _bridge(vlm)
    try:
        b.ask("rear_seat")
        assert b.busy is True
        assert _eventually(lambda: b.busy is False)
        assert spawned == [1]
        assert vlm.calls == [("rear_occupied", None)]
        assert b.answer["chip"] == "Rear Seat"
        assert b.answer["text"] == b.answer["summary"] == "answer:rear_occupied"
        assert b.answer["objects"] == [] and b.answer["latency_ms"] >= 1
    finally:
        loop.stop()


def test_second_tap_while_busy_is_ignored() -> None:
    gate = threading.Event()
    vlm = FakeVlm(gate)
    b, spawned, loop = _bridge(vlm)
    try:
        b.ask("seat_items")
        b.ask("driver_holding")
        assert spawned == [1]
        gate.set()
        assert _eventually(lambda: b.busy is False)
        assert [c[0] for c in vlm.calls] == ["seat_items"]
        assert b.answer["chip"] == "Seat Items"
    finally:
        gate.set()
        loop.stop()


def test_scene_scan_is_refused_while_moving() -> None:
    vlm = FakeVlm()
    b, spawned, loop = _bridge(vlm, speed=30.0)
    try:
        b.ask("scene_scan")
        assert spawned == [] and vlm.calls == [] and b.busy is False
        assert b.answer["chip"] == "Scene Scan"
        assert "park" in b.answer["text"].lower()
    finally:
        loop.stop()


def test_scene_scan_runs_when_parked_with_its_fixed_question() -> None:
    vlm = FakeVlm()
    b, _, loop = _bridge(vlm, speed=0.0)
    try:
        b.ask("scene_scan")
        assert _eventually(lambda: b.busy is False)
        assert vlm.calls == [("free", cabin_cam.SCENE_SCAN_QUESTION)]
    finally:
        loop.stop()


def test_no_frame_gives_a_plain_camera_message_not_a_vlm_call() -> None:
    vlm = FakeVlm()
    b, _, loop = _bridge(vlm, frame=None)
    try:
        b.ask("rear_seat")
        assert _eventually(lambda: b.busy is False)
        assert vlm.calls == []
        assert b.answer["text"] == cabin_cam.CAMERA_OFF_TEXT
    finally:
        loop.stop()


def test_vlm_failure_is_a_generic_message() -> None:
    class Boom:
        async def ask(self, *a, **k):
            raise RuntimeError("hailo device error 0x1f")

    b, _, loop = _bridge(Boom())
    try:
        b.ask("rear_seat")
        assert _eventually(lambda: b.busy is False)
        assert "hailo" not in b.answer["text"].lower()
        assert b.answer["text"] == cabin_cam.ANSWER_FAILED_TEXT
    finally:
        loop.stop()


def test_unknown_chip_is_ignored() -> None:
    b, spawned, loop = _bridge(FakeVlm())
    try:
        b.ask("nope")
        assert spawned == [] and b.busy is False
    finally:
        loop.stop()
        QTest.qWait(1)


def _panel(presence: dict, driving: bool = False, *, vlm=None, feed=None):
    from pathlib import Path

    from PySide6.QtCore import Property, QObject, QUrl, Signal
    from PySide6.QtQml import QQmlComponent, QQmlEngine
    from PySide6.QtQuick import QQuickWindow

    from cabin.icons import IconProvider

    root = Path(__file__).resolve().parents[1]
    QGuiApplication.instance() or QGuiApplication([])

    class Assistant(QObject):
        presenceChanged = Signal()
        isDrivingChanged = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._p, self._d = presence, driving

        presence = Property("QVariantMap", lambda self: self._p, notify=presenceChanged)
        isDriving = Property(bool, lambda self: self._d, notify=isDrivingChanged)

    loop = LoopThread()
    vlm = vlm or FakeVlm()
    bridge, _spawned, _ = _bridge(vlm, loop=loop, feed=feed)
    engine = QQmlEngine()
    engine.addImportPath(str(root / "qml"))
    engine.addImageProvider("icons", IconProvider())
    engine.addImageProvider("cabincam", CabinCamProvider(bridge._feed))
    assistant = Assistant()
    engine.rootContext().setContextProperty("assistant", assistant)
    engine.rootContext().setContextProperty("cabinCam", bridge)
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(root / "qml" / "components" / "CameraPanel.qml")))
    assert comp.status() == QQmlComponent.Ready, comp.errorString()
    obj = comp.create()
    assert obj is not None, comp.errorString()
    window = QQuickWindow()
    obj.setProperty("width", 1600)
    obj.setProperty("height", 900)
    obj.setParentItem(window.contentItem())
    window.resize(1600, 900)
    window.show()
    QCoreApplication.processEvents()
    return obj, bridge, vlm, loop, (engine, assistant, window, comp)


def _release(obj, keep) -> None:
    """Destroy the panel before the QML engine and context it reads from go away."""
    from PySide6.QtCore import QEvent

    obj.setParentItem(None)
    obj.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    keep[0].collectGarbage()


def _find(item, name: str):
    from PySide6.QtQuick import QQuickItem

    if item.objectName() == name:
        return item
    if isinstance(item, QQuickItem):
        for child in item.childItems():
            hit = _find(child, name)
            if hit is not None:
                return hit
    return None


def test_panel_badge_names_the_driver_or_says_unlinked_or_none() -> None:
    for presence, expect in (
        ({"state": "driver", "name": "Asha", "f455": True, "camera": True}, "Driver: Asha"),
        ({"state": "unknown", "f455": False, "camera": True}, "Unverified"),
        ({"state": "empty", "camera": True}, "Unverified"),
    ):
        obj, bridge, _, loop, keep = _panel(presence)
        try:
            assert _find(obj, "driverBadgeText").property("text") == expect
        finally:
            bridge.setOpen(False)
            _release(obj, keep)
            loop.stop()


def test_panel_chip_taps_reach_the_bridge_and_scene_scan_waits_for_park() -> None:
    obj, bridge, vlm, loop, keep = _panel({"state": "empty", "camera": True}, driving=True)
    try:
        assert _find(obj, "chip_scene_scan").property("enabled") is False
        chip = _find(obj, "chip_rear_seat")
        assert chip.property("enabled") is True
        bridge.ask("rear_seat")
        assert _eventually(lambda: bridge.busy is False)
        assert vlm.calls == [("rear_occupied", None)]
    finally:
        _release(obj, keep)
        loop.stop()


def test_quick_close_open_gives_each_poller_its_own_fetcher_and_frames_keep_flowing() -> None:
    cam = FakeCamera(remote=True)
    opened: list[object] = []
    closed: list[object] = []
    overlaps: list[int] = []

    def remote_open():
        loop = asyncio.new_event_loop()
        opened.append(loop)
        busy = threading.Lock()  # one fetch at a time per loop; pollers run side by side on their own loops

        def fetch() -> bytes | None:
            if not busy.acquire(blocking=False):  # a shared loop would be "already running" here
                overlaps.append(1)
                raise RuntimeError("This event loop is already running")
            try:
                time.sleep(0.03)
                return _jpeg()
            finally:
                busy.release()

        def close() -> None:
            loop.close()
            closed.append(loop)

        return fetch, close

    feed = CabinCamFeed(lambda: cam, remote_open, interval_s=0.005)
    feed.open()
    assert _eventually(lambda: feed.latest() is not None)
    feed.close()
    feed.open()  # the first thread is still inside its slow fetch
    assert _eventually(lambda: feed.latest() is not None)
    assert len(opened) == 2
    assert opened[0] is not opened[1]
    feed.close()
    assert _eventually(lambda: len(closed) == 2)
    assert not feed.running
    assert overlaps == []


def test_remote_cam_fetcher_opens_a_loop_and_client_per_call_and_closes_them(monkeypatch) -> None:
    from cabin.peripherals import client as client_mod

    made: list[object] = []

    class FakeClient:
        def __init__(self) -> None:
            self.closed = False
            made.append(self)

        async def get_camera_frame(self, max_w=None, q=None) -> bytes:
            assert (max_w, q) == (640, 75)
            return b"jpg"

        async def aclose(self) -> None:
            self.closed = True

    monkeypatch.setattr(client_mod.PeripheralClient, "from_settings", classmethod(lambda cls, cfg: FakeClient()))
    factory = cabin_cam.remote_cam_fetcher(object())
    assert factory is not None
    fetch, close = factory()
    assert fetch() == b"jpg"
    close()
    assert made[-1].closed is True
    _fetch2, close2 = factory()
    assert len({id(c) for c in made}) == len(made) >= 3
    close2()


def test_shutdown_closes_the_feed() -> None:
    cam = FakeCamera(remote=True)
    feed = CabinCamFeed(lambda: cam, lambda: (lambda: _jpeg(), lambda: None), interval_s=0.01)
    QGuiApplication.instance() or QGuiApplication([])
    b = CabinCamBridge(feed, spawn=None, vlm_fn=lambda: None, frame_fn=lambda: None, speed_kmh_fn=lambda: 0.0)
    b.setOpen(True)
    assert _eventually(lambda: feed.latest() is not None)
    b.shutdown()
    assert b.open is False
    assert _eventually(lambda: not feed.running)
    assert feed.latest() is None
