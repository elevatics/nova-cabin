"""The Camera tab: a preview feed that runs only while the panel is open, and the scene-question chips.

Preview frames are small JPEGs kept in RAM. The VLM never sees them: chips ask for a full-resolution frame from the
engine's own camera path, as a background task, one at a time.
"""
from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

from PySide6.QtCore import Property, QObject, QSize, Signal, Slot
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider

from ..vision.vlm import PARKED_MAX_KMH

log = logging.getLogger("cabin_cam")

PREVIEW_MAX_W = 640
PREVIEW_QUALITY = 75
PREVIEW_INTERVAL_S = 0.1

CAMERA_OFF_TEXT = "Camera is off"
ANSWER_FAILED_TEXT = "Couldn't answer that"
PARK_FIRST_TEXT = "Park to run a scene scan"

SCENE_SCAN_QUESTION = "Describe what is in the cabin in one short sentence."

# chip key -> (label, scene question id, free text for the "free" id)
CHIPS: dict[str, tuple[str, str, str | None]] = {
    "rear_seat": ("Rear Seat", "rear_occupied", None),
    "seat_items": ("Seat Items", "seat_items", None),
    "driver_holding": ("Driver Holding", "driver_holding", None),
    "scene_scan": ("Scene Scan", "free", SCENE_SCAN_QUESTION),
}


def _encode_local(frame: Any) -> bytes | None:
    """An RGB array as a preview-width JPEG; never upscaled."""
    from PIL import Image

    with Image.fromarray(frame) as im:
        if im.width > PREVIEW_MAX_W:
            im = im.resize((PREVIEW_MAX_W, max(1, round(im.height * PREVIEW_MAX_W / im.width))))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=PREVIEW_QUALITY)
        return buf.getvalue()


class CabinCamFeed:
    """Newest preview JPEG, polled by a background thread that exists only between ``open()`` and ``close()``.

    A muted camera is never fetched from and never started. ``latest()`` is a cached read, safe on the GUI thread.
    """

    def __init__(self, camera_fn: Callable[[], Any], remote_fetch: Callable[[], bytes | None] | None = None,
                 *, interval_s: float = PREVIEW_INTERVAL_S) -> None:
        self._camera_fn = camera_fn
        self._remote_fetch = remote_fetch
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._frame: bytes | None = None
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def latest(self) -> bytes | None:
        with self._lock:
            return self._frame

    def open(self) -> None:
        with self._lock:
            if self._stop is not None and not self._stop.is_set():
                return
            stop = self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(stop,), name="cabin-cam-preview", daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._lock:
            if self._stop is not None:
                self._stop.set()
            self._stop = None
            self._frame = None

    def _grab(self) -> bytes | None:
        camera = self._camera_fn()
        if camera is None or getattr(camera, "muted", False) or not getattr(camera, "ok", False):
            return None
        if getattr(camera, "remote", False) and self._remote_fetch is not None:
            return self._remote_fetch() or None
        frame = camera.latest()
        return None if frame is None else _encode_local(frame)

    def _run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                jpg = self._grab()
            except Exception:  # a missed preview frame is a blank tile, never an error on screen
                log.debug("cabin camera preview fetch failed", exc_info=True)
                jpg = None
            with self._lock:
                if stop.is_set():
                    return
                self._frame = jpg
            stop.wait(max(0.0, self._interval_s - (time.monotonic() - t0)))


def remote_cam_fetcher(cfg: Any) -> Callable[[], bytes | None] | None:
    """A blocking preview fetch (640 px, JPEG 75) from the peripheral daemon, or None without a daemon URL."""
    from ..peripherals.client import PeripheralClient

    try:
        client = PeripheralClient.from_settings(cfg)
    except ValueError as exc:
        log.warning("remote camera preview off: %s", exc)
        return None
    if client is None:
        return None
    loop = asyncio.new_event_loop()  # one poller thread at a time drives it, so it is never run concurrently

    def fetch() -> bytes | None:
        return loop.run_until_complete(client.get_camera_frame(max_w=PREVIEW_MAX_W, q=PREVIEW_QUALITY)) or None

    return fetch


class CabinCamProvider(QQuickImageProvider):
    """`image://cabincam/<n>`. The newest preview frame, or a blank tile."""

    def __init__(self, feed: CabinCamFeed) -> None:
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._feed = feed
        self._blank = QImage(2, 2, QImage.Format.Format_RGB32)
        self._blank.fill(0xFF0B1020)

    def requestImage(self, _id: str, size: QSize, requested: QSize) -> QImage:
        jpg = self._feed.latest()
        img = QImage.fromData(jpg, "JPG") if jpg else QImage()
        if img.isNull():
            img = self._blank
        if size is not None:
            size.setWidth(img.width())
            size.setHeight(img.height())
        return img


class CabinCamBridge(QObject):
    """Panel state for QML: open, busy, latest answer. Chips run one background VLM task at a time."""

    openChanged = Signal()
    busyChanged = Signal()
    answerChanged = Signal()
    _resolved = Signal(str, str)

    def __init__(self, feed: CabinCamFeed, *, spawn: Callable[[Awaitable], Any] | None,
                 vlm_fn: Callable[[], Any], frame_fn: Callable[[], Awaitable[Any]],
                 speed_kmh_fn: Callable[[], float], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._feed = feed
        self._spawn = spawn
        self._vlm_fn = vlm_fn
        self._frame_fn = frame_fn
        self._speed_kmh_fn = speed_kmh_fn
        self._open = False
        self._busy = False
        self._answer: dict[str, str] = {}
        self._resolved.connect(self._on_resolved)

    def _g_open(self) -> bool:
        return self._open

    open = Property(bool, _g_open, notify=openChanged)

    def _g_busy(self) -> bool:
        return self._busy

    busy = Property(bool, _g_busy, notify=busyChanged)

    def _g_answer(self) -> dict:
        return self._answer

    answer = Property("QVariantMap", _g_answer, notify=answerChanged)

    @Slot(bool)
    def setOpen(self, on: bool) -> None:
        if bool(on) == self._open:
            return
        self._open = bool(on)
        if self._open:
            self._feed.open()
        else:
            self._feed.close()
        self.openChanged.emit()

    @Slot()
    def toggle(self) -> None:
        self.setOpen(not self._open)

    def _set_answer(self, chip: str, text: str) -> None:
        self._answer = {"chip": chip, "text": text}
        self.answerChanged.emit()

    def _set_busy(self, busy: bool) -> None:
        if self._busy != busy:
            self._busy = busy
            self.busyChanged.emit()

    @Slot(str)
    def ask(self, key: str) -> None:
        chip = CHIPS.get(key)
        if chip is None or self._busy or self._spawn is None:
            return
        label, qid, free_text = chip
        if qid == "free" and float(self._speed_kmh_fn() or 0.0) >= PARKED_MAX_KMH:
            self._set_answer(label, PARK_FIRST_TEXT)
            return
        self._set_busy(True)
        try:
            self._spawn(self._run(label, qid, free_text))
        except Exception:
            log.exception("could not start the scene question")
            self._set_busy(False)

    async def _run(self, label: str, qid: str, free_text: str | None) -> None:
        text = ANSWER_FAILED_TEXT
        try:
            vlm = self._vlm_fn()
            frame = await self._frame_fn() if vlm is not None else None
            if vlm is None:
                text = ANSWER_FAILED_TEXT
            elif frame is None:
                text = CAMERA_OFF_TEXT
            else:
                text = await vlm.ask(frame, qid, free_text=free_text) or ANSWER_FAILED_TEXT
        except Exception:
            log.exception("scene question failed")
            text = ANSWER_FAILED_TEXT
        self._resolved.emit(label, text)

    @Slot(str, str)
    def _on_resolved(self, label: str, text: str) -> None:
        self._set_answer(label, text)
        self._set_busy(False)
