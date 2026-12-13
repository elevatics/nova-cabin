"""The DriveOS Face ID preview, drawn into the checkout card.

Frames stay in the DriveOS preview hub (RAM only). This module copies one into a Qt image. When Face ID runs on
a remote peripheral daemon, the frames come from that daemon's hub instead, fetched only while the tile is shown.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QSize
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider


def face_caption() -> dict[str, str]:
    """The line under the camera: scanning, verified with the driver's name, or a miss."""
    state, name = "scanning", ""
    try:
        from driveos.biometrics.preview import HUB
        snap = HUB.snapshot()
        state = str(snap.get("face_state") or "scanning")
        name = str(snap.get("face_name") or "")
    except Exception:
        state = "scanning"
    if state == "verified":
        line = f"Face verified · {name}" if name else "Face verified"
    elif state == "failed":
        line = "Face didn’t match"
    else:
        line = "Look at the camera"
    return {"state": state, "line": line}


def _decode(frame: bytes) -> QImage | None:
    from driveos.biometrics.preview import HEADER_SIZE, parse_header
    header = parse_header(frame)
    if header is None or header.width <= 0 or header.height <= 0:
        return None
    need = header.width * header.height * 2
    payload = frame[HEADER_SIZE:HEADER_SIZE + need]
    if len(payload) < need:
        return None
    img = QImage(payload, header.width, header.height, header.width * 2, QImage.Format.Format_RGB16)
    return img.copy()


log = logging.getLogger("face_preview")


class RemoteFacePreview:
    """F455 preview frames from the peripheral daemon, polled only while the face tile keeps asking.

    ``latest()`` runs on the Qt GUI thread at every tile refresh, so it never touches the network: a background
    thread fetches and keeps the newest frame. Polling stops ``idle_s`` after the last ask, and the frame is
    dropped when the daemon has none (the scan ended), so no face image outlives the scan on this side.
    """

    def __init__(self, fetch: Callable[[], bytes | None], *, interval_s: float = 1 / 12,
                 idle_s: float = 1.0) -> None:
        self._fetch = fetch
        self._interval_s = interval_s
        self._idle_s = idle_s
        self._lock = threading.Lock()
        self._frame: bytes | None = None
        self._asked = 0.0
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def latest(self) -> bytes | None:
        with self._lock:
            self._asked = time.monotonic()
            if not self._closed and not self.running:
                self._thread = threading.Thread(target=self._run, name="face-preview-remote", daemon=True)
                self._thread.start()
            return self._frame

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._frame = None

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._closed or time.monotonic() - self._asked > self._idle_s:
                    self._frame = None
                    return
            t0 = time.monotonic()
            try:
                frame = self._fetch()
            except Exception:  # a missed preview frame is a blank tile, never a failed checkout
                log.debug("remote face preview fetch failed", exc_info=True)
                frame = None
            with self._lock:
                self._frame = frame or None
            time.sleep(max(0.0, self._interval_s - (time.monotonic() - t0)))


def remote_preview_fetcher(cfg: Any) -> Callable[[], bytes | None] | None:
    """A blocking preview fetch for ``RemoteFacePreview``, or None when Face ID runs on this machine."""
    from ..peripherals.client import PeripheralClient, PeripheralConfig

    if not PeripheralConfig.from_settings(cfg).use_remote_faceid():
        return None
    try:
        client = PeripheralClient.from_settings(cfg)
    except ValueError as exc:
        log.warning("remote face preview off: %s", exc)
        return None
    if client is None:
        return None
    loop = asyncio.new_event_loop()  # one poller thread at a time drives it, so it is never run concurrently

    def fetch() -> bytes | None:
        return loop.run_until_complete(client.get_faceid_preview())

    return fetch


def _local_frame() -> bytes | None:
    try:
        from driveos.biometrics.preview import HUB
        return HUB.last_frame
    except Exception:
        return None


class FacePreviewProvider(QQuickImageProvider):
    """`image://facepreview/frame`. The newest camera square, or a blank tile."""

    def __init__(self, remote: RemoteFacePreview | None = None) -> None:
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._blank = QImage(2, 2, QImage.Format.Format_RGB32)
        self._blank.fill(0xFF14182A)
        self._remote = remote

    def requestImage(self, _id: str, size: QSize, requested: QSize) -> QImage:  # noqa: N802
        frame = self._remote.latest() if self._remote is not None else _local_frame()
        img = _decode(frame) if frame else None
        if img is None:
            img = self._blank
        if size is not None:
            size.setWidth(img.width())
            size.setHeight(img.height())
        return img
