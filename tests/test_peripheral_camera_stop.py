"""An explicit camera stop must keep the device closed until the next start."""
from __future__ import annotations

from cabin.peripherals.daemon import LocalPeripheralProvider


class FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def set(self, *_a) -> bool:
        return True

    def get(self, *_a) -> float:
        return 0.0

    def read(self):
        return True, b"\xff\xd8fake"

    def release(self) -> None:
        self.released = True


def test_frame_after_stop_does_not_reopen_the_device() -> None:
    opens: list[object] = []

    def factory(_src):
        cap = FakeCapture()
        opens.append(cap)
        return cap

    prov = LocalPeripheralProvider(
        start_gpsd=False,
        camera_glob_fn=lambda _pattern: [],
        video_capture_factory=factory,
        v4l2_ctrl_fn=lambda *_a: True,
    )
    try:
        assert prov.camera_start()["active"] is True
        assert prov.camera_stop() == {"ok": True, "active": False}
        assert opens[0].released
        assert prov.camera_frame_jpeg() is None
        assert not prov.push_start(object(), 640, 480, 30, preview=True)
        assert len(opens) == 1
        assert prov.camera_start()["active"] is True
        assert prov.camera_frame_jpeg() == b"\xff\xd8fake"
        assert len(opens) == 2
    finally:
        prov.close()


def test_closed_provider_cannot_be_restarted_by_a_late_request() -> None:
    provider = LocalPeripheralProvider(
        start_gpsd=False,
        camera_glob_fn=lambda _pattern: [],
        video_capture_factory=lambda _: FakeCapture(),
        v4l2_ctrl_fn=lambda *_a: True,
    )
    provider.close()
    assert not provider.camera_start()["active"]
    assert provider.camera_frame_jpeg() is None


def test_native_push_stop_releases_and_rejects_late_reads():
    from cabin.peripherals.daemon import _FOURCC_MJPG
    import numpy as np

    class Raw(FakeCapture):
        def get(self, key):
            return _FOURCC_MJPG if key == 6 else 30

        def read(self):
            return True, np.frombuffer(b"\xff\xd8frame\xff\xd9padding", dtype=np.uint8)

    cap = Raw()
    provider = LocalPeripheralProvider(start_gpsd=False, camera_glob_fn=lambda _: [],
        video_capture_factory=lambda _: cap, v4l2_ctrl_fn=lambda *_: True)
    owner = object()
    try:
        assert provider.push_start(owner, 640, 480, 30)
        assert not provider.push_start(object(), 640, 480, 30)
        assert provider.push_frame(owner) == b"\xff\xd8frame\xff\xd9"
        provider.camera_stop()
        assert cap.released and provider.push_frame(owner) is None
        assert provider.camera_frame_jpeg() is None
    finally:
        provider.close()
