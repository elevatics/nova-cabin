"""Tests for DMS heuristics and the debounced DmsLoop."""
from __future__ import annotations

import asyncio

import numpy as np

from cabin.events import EventBus
from cabin.vision.dms import DmsLoop, assess
from cabin.vision.scrfd import Face


def _driver_face(*, yaw_shift: float = 0.0) -> Face:
    return Face(
        box=(200.0, 100.0, 360.0, 280.0),
        score=0.95,
        kps=[(245.0, 165.0), (315.0, 165.0), (280.0 + yaw_shift, 200.0), (255.0, 235.0), (305.0, 235.0)],
    )


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class _FakeCamera:
    def __init__(self, frame: np.ndarray | None = None, ok: bool = True) -> None:
        self.ok = ok
        self._frame = frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)

    def latest(self):
        return self._frame if self.ok else None


class _FakeTracker:
    def __init__(self, faces_fn) -> None:
        self.ok = True
        self._faces_fn = faces_fn

    async def faces(self, _frame):
        return self._faces_fn()


def test_dms_has_no_emotion_fields():
    out = assess([_driver_face()], [], [], 640, 480)
    assert set(out) == {"eyes_on_road", "phone_in_hand", "head_yaw_bucket"}
    assert out == {"eyes_on_road": True, "phone_in_hand": False, "head_yaw_bucket": "center"}


def test_dms_phone_in_hand_and_yaw_buckets():
    left = assess([_driver_face(yaw_shift=-45.0)], [], [], 640, 480)
    right = assess([_driver_face(yaw_shift=45.0)], [], [], 640, 480)
    assert left == {"eyes_on_road": False, "phone_in_hand": False, "head_yaw_bucket": "left"}
    assert right == {"eyes_on_road": False, "phone_in_hand": False, "head_yaw_bucket": "right"}

    objects = [{"class": "cell phone", "confidence": 0.9, "bbox": [310.0, 220.0, 340.0, 270.0]}]
    poses = [{"class": "person", "confidence": 0.9, "bbox": [180.0, 80.0, 400.0, 450.0],
              "keypoints": [[280, 200, 0.9], [245, 165, 0.9], [315, 165, 0.9]] + [[0, 0, 0.0]] * 6 + [[320, 240, 0.9], [0, 0, 0.0]]}]
    phone = assess([_driver_face()], objects, poses, 640, 480)
    assert phone == {"eyes_on_road": False, "phone_in_hand": True, "head_yaw_bucket": "center"}


def test_dms_debounce_3s():
    clock = _FakeClock(10.0)
    bus = EventBus()
    sub = bus.subscribe("dms.")
    current = [_driver_face()]
    loop = DmsLoop(_FakeCamera(), _FakeTracker(lambda: current), bus, hz=1.0, debounce_s=3.0, clock=clock)

    async def go():
        assert await loop.step() is None          # t=10.0: attentive candidate starts
        clock.t = 12.0
        assert await loop.step() is None          # t=12.0 (< 3 s): not yet
        clock.t = 13.0
        ev1 = await loop.step()                   # t=13.0 (>= 3 s): published
        assert ev1 == {"eyes_on_road": True, "phone_in_hand": False, "head_yaw_bucket": "center"}

        # Brief 2 s glance away resets before 3 s -> never published
        current[:] = [_driver_face(yaw_shift=45.0)]
        clock.t = 14.0
        assert await loop.step() is None
        clock.t = 15.5
        assert await loop.step() is None
        current[:] = [_driver_face()]
        clock.t = 16.0
        assert await loop.step() is None

        # Sustained >= 3 s look-away publishes once
        current[:] = [_driver_face(yaw_shift=45.0)]
        clock.t = 20.0
        assert await loop.step() is None
        clock.t = 23.1
        ev2 = await loop.step()
        assert ev2 == {"eyes_on_road": False, "phone_in_hand": False, "head_yaw_bucket": "right"}
        assert await loop.step() is None          # unchanged -> no duplicate emit
        assert sub.qsize() == 2

    asyncio.run(go())


def test_dms_loop_skips_when_camera_down_or_no_frame():
    bus = EventBus()
    clock = _FakeClock(0.0)
    cam = _FakeCamera(ok=False)
    loop = DmsLoop(cam, _FakeTracker(lambda: [_driver_face()]), bus, debounce_s=0.0, clock=clock)

    async def go():
        assert await loop.step() is None
        cam.ok = True
        cam._frame = None
        assert await loop.step() is None
        assert bus.last("dms.state") is None

    asyncio.run(go())


def test_dms_step_fetches_frame_off_the_event_loop():
    import time as _t

    class SlowCam(_FakeCamera):
        def latest(self):
            _t.sleep(0.4)
            return super().latest()

    async def run():
        loop = DmsLoop(SlowCam(), _FakeTracker(lambda: [_driver_face()]), EventBus(),
                       debounce_s=0.0)
        task = asyncio.ensure_future(loop.step())
        ticks = 0
        while not task.done():
            await asyncio.sleep(0.02)
            ticks += 1
        await task
        return ticks

    assert asyncio.run(run()) >= 10     # the loop kept running while the frame was fetched
