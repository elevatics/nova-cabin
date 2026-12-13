"""The daemon reports the F455 unavailable when its SDK can't load, instead of failing every scan quietly."""

from __future__ import annotations

from cabin.peripherals.daemon import LocalPeripheralProvider

F455 = "/dev/v4l/by-id/usb-Intel_Intel_F450_0-video-index0"
MISMATCH = "rsid_py in /home/pi/repos/RealSenseID/build-preview/lib does not match this Python"


def _provider(sdk_problem: str) -> LocalPeripheralProvider:
    return LocalPeripheralProvider(
        start_gpsd=False,
        f455_glob_fn=lambda pat: [F455] if "F45" in pat else [],
        camera_glob_fn=lambda _p: [],
        f455_sdk_probe=lambda: sdk_problem,
    )


def test_status_names_the_sdk_problem() -> None:
    prov = _provider(MISMATCH)
    try:
        st = prov.faceid_status()
        assert st["available"] is False
        assert st["sdk_ready"] is False
        assert MISMATCH in st["detail"]
    finally:
        prov._stop.set()


def test_status_is_ready_when_the_sdk_loads() -> None:
    prov = _provider("")
    try:
        st = prov.faceid_status()
        assert st["available"] is True and st["sdk_ready"] is True
        assert st["detail"].startswith("F455 connected")
    finally:
        prov._stop.set()


def test_scan_without_the_sdk_is_unavailable_not_a_miss() -> None:
    prov = _provider(MISMATCH)
    try:
        res = prov.faceid_authenticate(0.5)
        assert res["authenticated"] is False
        assert res["available"] is False
        assert res["reason"] == "f455_unavailable"
    finally:
        prov._stop.set()
