"""The daemon asks UVC cameras for MJPG at the configured size and reports what they accepted."""

from __future__ import annotations

from cabin.peripherals.daemon import (
    _CAP_PROP_FOURCC,
    _CAP_PROP_FPS,
    _CAP_PROP_FRAME_HEIGHT,
    _CAP_PROP_FRAME_WIDTH,
    _FOURCC_MJPG,
    _V4L2_CID_EXPOSURE_AUTO_PRIORITY,
    LocalPeripheralProvider,
)

_YUYV = ord("Y") | ord("U") << 8 | ord("Y") << 16 | ord("V") << 24


class FakeCapture:
    def __init__(self, *, accepts: bool = True) -> None:
        self.accepts = accepts
        self.calls: list[int] = []
        self.props = {_CAP_PROP_FOURCC: _YUYV, _CAP_PROP_FRAME_WIDTH: 640, _CAP_PROP_FRAME_HEIGHT: 480, _CAP_PROP_FPS: 30}

    def isOpened(self) -> bool:
        return True

    def set(self, prop: int, value: float) -> bool:
        self.calls.append(prop)
        if self.accepts:
            self.props[prop] = value
        return self.accepts

    def get(self, prop: int) -> float:
        return float(self.props[prop])

    def release(self) -> None:
        pass


class FakeControls:
    """Records V4L2 control writes instead of touching a real device node."""

    def __init__(self, *, accepts: bool = True) -> None:
        self.accepts = accepts
        self.writes: list[tuple[str, int, int]] = []

    def __call__(self, device: str, ctrl_id: int, value: int) -> bool:
        self.writes.append((device, ctrl_id, value))
        return self.accepts


def _provider(cap: FakeCapture, controls: FakeControls | None = None) -> LocalPeripheralProvider:
    return LocalPeripheralProvider(
        start_gpsd=False,
        camera_glob_fn=lambda _pattern: [],
        video_capture_factory=lambda _src: cap,
        v4l2_ctrl_fn=controls or FakeControls(),
    )


def test_device_camera_gets_mjpg_720p30_with_format_first() -> None:
    cap = FakeCapture()
    prov = _provider(cap)
    try:
        assert prov._open_capture_unlocked() is cap
        assert cap.calls[0] == _CAP_PROP_FOURCC
        assert cap.props[_CAP_PROP_FOURCC] == _FOURCC_MJPG
        assert prov._cap_format == {"fourcc": "MJPG", "width": 1280, "height": 720, "fps": 30.0, "constant_fps": True}
    finally:
        prov._stop.set()


def test_refusing_camera_reports_its_real_format() -> None:
    cap = FakeCapture(accepts=False)
    prov = _provider(cap)
    try:
        prov._open_capture_unlocked()
        assert prov._cap_format == {"fourcc": "YUYV", "width": 640, "height": 480, "fps": 30.0, "constant_fps": True}
    finally:
        prov._stop.set()


def test_camera_found_by_model_symlink_is_configured() -> None:
    cap = FakeCapture()
    prov = _provider(cap)
    try:
        fmt = prov._configure_capture(cap, "/dev/v4l/by-id/usb-046d_Logi_Webcam_C920e_0-video-index0")
        assert fmt == {"fourcc": "MJPG", "width": 1280, "height": 720, "fps": 30.0, "constant_fps": True}
    finally:
        prov._stop.set()


def test_low_light_frame_rate_drop_is_turned_off() -> None:
    cap = FakeCapture()
    controls = FakeControls()
    prov = _provider(cap, controls)
    try:
        prov._configure_capture(cap, 0)
        prov._configure_capture(cap, "/dev/v4l/by-id/usb-046d_Logi_Webcam_C920e_0-video-index0")
        assert controls.writes == [
            ("/dev/video0", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0),
            ("/dev/v4l/by-id/usb-046d_Logi_Webcam_C920e_0-video-index0", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0),
        ]
    finally:
        prov._stop.set()


def test_camera_without_the_control_reports_variable_fps() -> None:
    cap = FakeCapture()
    prov = _provider(cap, FakeControls(accepts=False))
    try:
        fmt = prov._configure_capture(cap, 0)
        assert fmt is not None
        assert fmt["constant_fps"] is False
    finally:
        prov._stop.set()


def test_file_source_is_left_alone() -> None:
    cap = FakeCapture()
    controls = FakeControls()
    prov = _provider(cap, controls)
    try:
        assert prov._configure_capture(cap, "replay/clip.mp4") is None
        assert cap.calls == []
        assert controls.writes == []
    finally:
        prov._stop.set()
