"""The Camera tab: a preview feed that runs only while the panel is open, and the scene-question chips.

Preview frames are small JPEGs kept in RAM. The VLM never sees them: chips ask for a full-resolution frame from the
engine's own camera path, as a background task, one at a time.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
import time
from collections import deque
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
FPS_WINDOW_S = 2.0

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


_SCHEMA_REJECTED = (400, 404, 405, 415, 422, 501)
_structured_unsupported = False


def _noop() -> None:
    return None


RemoteOpen = Callable[[], tuple[Callable[[], bytes | None], Callable[[], None]]]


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

    Each poller thread opens its own remote fetcher (own event loop and client) and closes it on exit, so a thread
    that outlives a close/open never shares state with its successor. A muted camera is never fetched from and never started. ``latest()`` is a cached read, safe on the GUI thread.
    """

    def __init__(self, camera_fn: Callable[[], Any], remote_open: RemoteOpen | None = None,
                 *, interval_s: float = PREVIEW_INTERVAL_S) -> None:
        self._camera_fn = camera_fn
        self._remote_open = remote_open
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._frame: bytes | None = None
        self._stamps: deque[float] = deque(maxlen=64)
        self._seq = 0
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def latest(self) -> bytes | None:
        with self._lock:
            return self._frame

    def seq(self) -> int:
        """Counter that changes whenever the cached frame does; never reset, so a reopen gets fresh ids."""
        with self._lock:
            return self._seq

    def stats(self) -> tuple[float, int]:
        """``(frames per second over the last couple of seconds, age of the newest frame in ms or -1)``."""
        now = time.monotonic()
        with self._lock:
            if self._frame is None or not self._stamps:
                return 0.0, -1
            recent = [t for t in self._stamps if now - t <= FPS_WINDOW_S]
            age = int((now - self._stamps[-1]) * 1000)
        span = max(now - recent[0], self._interval_s) if recent else FPS_WINDOW_S
        return (len(recent) / span if recent else 0.0), age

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
            self._seq += 1
            self._stamps.clear()

    def _grab(self, remote: Callable[[], bytes | None] | None) -> bytes | None:
        camera = self._camera_fn()
        if camera is None or getattr(camera, "muted", False) or not getattr(camera, "ok", False):
            return None
        if getattr(camera, "remote", False) and remote is not None:
            return remote() or None
        frame = camera.latest()
        return None if frame is None else _encode_local(frame)

    def _run(self, stop: threading.Event) -> None:
        remote: Callable[[], bytes | None] | None = None
        release: Callable[[], None] = _noop
        if self._remote_open is not None:
            try:
                remote, release = self._remote_open()
            except Exception:
                log.debug("cabin camera preview fetcher unavailable", exc_info=True)
        try:
            while not stop.is_set():
                t0 = time.monotonic()
                try:
                    jpg = self._grab(remote)
                except Exception:  # a missed preview frame is a blank tile, never an error on screen
                    log.debug("cabin camera preview fetch failed", exc_info=True)
                    jpg = None
                with self._lock:
                    if stop.is_set():
                        return
                    self._frame = jpg
                    self._seq += 1
                    if jpg is not None:
                        self._stamps.append(time.monotonic())
                    else:
                        self._stamps.clear()
                stop.wait(max(0.0, self._interval_s - (time.monotonic() - t0)))
        finally:
            try:
                release()
            except Exception:
                log.debug("cabin camera preview fetcher close failed", exc_info=True)


def remote_cam_fetcher(cfg: Any) -> RemoteOpen | None:
    """A factory for blocking preview fetchers (640 px, JPEG 75) against the peripheral daemon.

    Each call builds a client and an event loop for one poller thread and returns ``(fetch, close)``; ``close``
    shuts the client and the loop. None without a daemon URL.
    """
    from ..peripherals.client import PeripheralClient

    try:
        if PeripheralClient.from_settings(cfg) is None:
            return None
    except ValueError as exc:
        log.warning("remote camera preview off: %s", exc)
        return None

    def open_fetcher() -> tuple[Callable[[], bytes | None], Callable[[], None]]:
        client = PeripheralClient.from_settings(cfg)
        loop = asyncio.new_event_loop()

        def fetch() -> bytes | None:
            return loop.run_until_complete(client.get_camera_frame(max_w=PREVIEW_MAX_W, q=PREVIEW_QUALITY)) or None

        def close() -> None:
            try:
                loop.run_until_complete(client.aclose())
            finally:
                loop.close()

        return fetch, close

    return open_fetcher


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
        self._active = ""
        self._answer: dict[str, Any] = {}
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

    def _g_active(self) -> str:
        return self._active

    activeChip = Property(str, _g_active, notify=busyChanged)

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

    def shutdown(self) -> None:
        """Stop the preview feed; called before the engine is torn down."""
        self._feed.close()
        if self._open:
            self._open = False
            self.openChanged.emit()

    @Slot()
    def toggle(self) -> None:
        self.setOpen(not self._open)

    @Slot(result=int)
    def frameId(self) -> int:
        return self._feed.seq()

    @Slot(result="QVariantMap")
    def previewStats(self) -> dict:
        fps, age_ms = self._feed.stats()
        return {"fps": round(fps, 1), "ageMs": age_ms}

    def _set_answer(self, chip: str, text: str, objects: list[dict] | None = None,
                    latency_ms: int = 0) -> None:
        self._answer = {"chip": chip, "text": text, "summary": text, "objects": objects or [],
                        "latency_ms": int(latency_ms), "ts": time.strftime("%H:%M:%S") if latency_ms else ""}
        self.answerChanged.emit()

    def _set_busy(self, busy: bool) -> None:
        if not busy:
            self._active = ""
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
        self._active = key
        self._set_busy(True)
        try:
            self._spawn(self._run(label, qid, free_text))
        except Exception:
            log.exception("could not start the scene question")
            self._set_busy(False)

    async def _run(self, label: str, qid: str, free_text: str | None) -> None:
        text, objects, latency_ms = ANSWER_FAILED_TEXT, [], 0
        try:
            vlm = self._vlm_fn()
            frame = await self._frame_fn() if vlm is not None else None
            if vlm is None:
                text = ANSWER_FAILED_TEXT
            elif frame is None:
                text = CAMERA_OFF_TEXT
            else:
                t0 = time.monotonic()
                text, objects = await self._ask_best(vlm, frame, qid, free_text)
                latency_ms = max(1, round((time.monotonic() - t0) * 1000))
        except Exception:
            log.exception("scene question failed")
            text, objects, latency_ms = ANSWER_FAILED_TEXT, [], 0
        self._resolved.emit(label, json.dumps({"text": text, "objects": objects, "latency_ms": latency_ms}))

    async def _ask_best(self, vlm: Any, frame: Any, qid: str, free_text: str | None) -> tuple[str, list[dict]]:
        """Structured answer when the backend supports it; otherwise (or when it fails) the plain text answer."""
        global _structured_unsupported
        structured = getattr(vlm, "ask_structured", None)
        if structured is not None and not _structured_unsupported:
            try:
                reply = await structured(frame, qid, free_text=free_text)
                summary = str(reply.get("summary") or "")
                if summary:
                    return summary, list(reply.get("objects") or [])
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in _SCHEMA_REJECTED:
                    _structured_unsupported = True
                log.info("structured scene answer unavailable, using plain text (%s)", type(exc).__name__)
        return (await vlm.ask(frame, qid, free_text=free_text)) or ANSWER_FAILED_TEXT, []

    @Slot(str, str)
    def _on_resolved(self, label: str, payload: str) -> None:
        data = json.loads(payload)
        self._set_answer(label, data["text"], data["objects"], data["latency_ms"])
        self._set_busy(False)
