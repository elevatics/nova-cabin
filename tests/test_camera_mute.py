"""The camera's mute is authoritative: a muted camera never opens, never serves frames, never stays running."""
from __future__ import annotations

import asyncio
import threading

import numpy as np

from cabin.events import EventBus
import importlib

camera_mod = importlib.import_module("cabin.vision.camera")
from cabin.vision.camera import Camera
from cabin.vision.dms import DmsLoop


class _Cap:
    released = False

    def set(self, *_a):
        return True

    def isOpened(self):
        return True

    def grab(self):
        threading.Event().wait(0.01)
        return True

    def retrieve(self):
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.released = True


def _patch_cv2(monkeypatch, opening: threading.Event | None = None, proceed: threading.Event | None = None):
    import cv2

    caps: list[_Cap] = []

    def fake_capture(*_a, **_k):
        if opening is not None:
            opening.set()
            assert proceed is not None and proceed.wait(5)
        cap = _Cap()
        caps.append(cap)
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)
    monkeypatch.setattr(Camera, "_source", lambda self: "/dev/fake")
    return caps


def test_start_while_muted_opens_nothing(monkeypatch):
    caps = _patch_cv2(monkeypatch)
    cam = Camera()
    cam.muted = True
    cam.start()
    assert caps == [] and cam.ok is False and cam.latest() is None


def test_latest_is_none_while_muted_even_with_a_cached_frame():
    cam = Camera()
    cam.ok = True
    cam._frame, cam._stamp = np.zeros((4, 4, 3), np.uint8), 1e12
    cam.muted = True
    assert cam.latest(max_age_s=None) is None


def test_mute_during_start_leaves_the_camera_stopped_and_dms_gets_no_frame(monkeypatch):
    opening, proceed = threading.Event(), threading.Event()
    caps = _patch_cv2(monkeypatch, opening, proceed)
    cam = Camera()
    starter = threading.Thread(target=cam.start)
    starter.start()
    assert opening.wait(5)

    cam.muted = True                                   # what the toggle does ...
    stopper = threading.Thread(target=cam.stop)         # ... then stops the camera
    stopper.start()
    proceed.set()
    starter.join(5)
    stopper.join(5)

    assert cam.ok is False and cam._thread is None
    assert cam.latest(max_age_s=None) is None
    assert all(c.released for c in caps)

    loop = DmsLoop(cam, None, EventBus(), hz=1.0)
    assert asyncio.run(loop.step()) is None

    cam.muted = False
    cam.start()
    try:
        assert cam.ok is True
    finally:
        cam.stop()
