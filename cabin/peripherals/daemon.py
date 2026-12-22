"""Secured Peripheral Bridge Daemon (``nova peripheral-daemon``, default ``127.0.0.1:8770``).

Shares the exact security contract of ``cabin/server/app.py``:
- Loopback bind (``127.0.0.1`` / ``localhost`` / ``::1``) allowed without TLS (SSH tunnel dev rig).
- Non-loopback LAN bind refuses to start unless TLS cert + key AND ``SESSION_TOKEN_SECRET`` (>=32 chars) are set.
- Every endpoint except ``/healthz`` requires a valid HMAC bearer token from ``cabin/server/auth.py``.
- FaceID is strictly RPC (returns decision/driver_id/confidence only; biometric templates stay on F455).
"""
import asyncio
import base64
import glob
import importlib.util
import io
import json
import logging
import os
import re
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from ..config import Settings
from ..server import auth
from ..server.auth import is_loopback

log = logging.getLogger("peripherals.daemon")

# OpenCV property ids, kept numeric so fake captures in tests need no cv2 import.
_CAP_PROP_FRAME_WIDTH = 3
_CAP_PROP_FRAME_HEIGHT = 4
_CAP_PROP_FPS = 5
_CAP_PROP_FOURCC = 6
_FOURCC_MJPG = ord("M") | ord("J") << 8 | ord("P") << 16 | ord("G") << 24
# V4L2 "exposure_dynamic_framerate": when on, UVC cameras halve their frame rate in low light.
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
_VIDIOC_S_CTRL = 0xC008561C  # _IOWR('V', 28, struct v4l2_control)


def _v4l2_set_ctrl(device: str, ctrl_id: int, value: int) -> bool:
    """Set one V4L2 control on a device node; False when the node or control is missing."""
    try:
        import fcntl

        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    except (ImportError, OSError):
        return False
    try:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, struct.pack("<Ii", ctrl_id, value))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)

def _f455_sdk_problem() -> str:
    """Why the F455 SDK (rsid_py) can't load in this Python, or "" when it loads."""
    try:
        from driveos.biometrics.f455 import load_sdk

        load_sdk()
    except Exception as exc:  # noqa: BLE001 - any loader failure means no scans; report its text
        return (str(exc) or type(exc).__name__)[:240]
    return ""


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8770
_USER_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ENROLL_TIMEOUT_DEFAULT_S = 30.0


def _valid_user_id(value: Any) -> str | None:
    return value if isinstance(value, str) and _USER_ID_RE.fullmatch(value) else None


_FORBIDDEN_BIOMETRIC_KEYS = frozenset({"template", "templates", "descriptor", "embeddings", "faceprint", "raw_biometric"})


def config_problem(
    settings: Settings,
    *,
    host: str | None = None,
    cert: str | None = None,
    key: str | None = None,
) -> str:
    """Return why the peripheral daemon must refuse to start, or an empty string if valid."""
    problem = auth.secret_problem(settings.get("SESSION_TOKEN_SECRET"))
    if problem:
        return problem
    bind_host = (host if host is not None else settings.get("PERIPHERAL_HOST", DEFAULT_HOST)) or DEFAULT_HOST
    cert_path = cert if cert is not None else (settings.get("PERIPHERAL_TLS_CERT") or settings.get("SESSION_TLS_CERT"))
    key_path = key if key is not None else (settings.get("PERIPHERAL_TLS_KEY") or settings.get("SESSION_TLS_KEY"))
    if not is_loopback(bind_host) and not (cert_path and key_path):
        return f"PERIPHERAL_HOST={bind_host} is not loopback, so TLS cert and key are required"
    if bool(cert_path) != bool(key_path):
        return "PERIPHERAL_TLS_CERT and PERIPHERAL_TLS_KEY go together"
    for label, path in (("PERIPHERAL_TLS_CERT", cert_path), ("PERIPHERAL_TLS_KEY", key_path)):
        if path and not Path(path).is_file():
            return f"{label} does not point to a file"
    return ""


_GPSD_WATCH_CMD = b'?WATCH={"enable":true,"json":true}\n'
_GPS_STALE_S = 15.0


def _sanitize_faceid(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure biometric template payloads never leave the peripheral boundary."""
    return {k: v for k, v in (payload or {}).items() if str(k).lower() not in _FORBIDDEN_BIOMETRIC_KEYS}


def parse_gpsd_line(raw: str) -> dict[str, Any] | None:
    """Parse one JSON line from ``gpsd`` (``TPV`` fix or ``SKY`` satellite summary)."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    if not isinstance(doc, dict):
        return None
    cls = doc.get("class")
    if cls == "TPV":
        try:
            mode = int(doc.get("mode") or 0)
        except (TypeError, ValueError):
            mode = 0
        lat = doc.get("lat")
        lon = doc.get("lon")
        if mode >= 2 and lat is not None and lon is not None:
            speed = doc.get("speed")
            speed_kmh = round(float(speed) * 3.6, 2) if speed is not None else None
            track = doc.get("track")
            heading_deg = float(track) if track is not None else None
            eph = doc.get("eph")
            if eph is None:
                epx, epy = doc.get("epx"), doc.get("epy")
                if epx is not None or epy is not None:
                    eph = max(float(epx or 0.0), float(epy or 0.0))
            return {
                "class": "TPV",
                "fix_ok": True,
                "fix_mode": mode,
                "lat": float(lat),
                "lon": float(lon),
                "speed_kmh": speed_kmh,
                "heading_deg": heading_deg,
                "accuracy_m": float(eph) if eph is not None else None,
            }
        return {"class": "TPV", "fix_ok": False, "fix_mode": mode}
    if cls == "SKY":
        sats = doc.get("satellites")
        used = doc.get("uSat")
        if used is None and isinstance(sats, list):
            used = sum(1 for s in sats if isinstance(s, dict) and s.get("used"))
        total = doc.get("nSat")
        if total is None and isinstance(sats, list):
            total = len(sats)
        return {
            "class": "SKY",
            "satellites": int(used) if used is not None else None,
            "satellites_total": int(total) if total is not None else None,
        }
    return None


class LocalPeripheralProvider:
    """Default on-host hardware adapter reading live ``gpsd``, F455 USB, and warm UVC camera."""

    def __init__(
        self,
        *,
        gps_device: str = "",
        camera_index: int = 0,
        gpsd_host: str = "127.0.0.1",
        gpsd_port: int = 2947,
        start_gpsd: bool = True,
        camera_idle_s: float = 60.0,
        f455_glob_fn: Callable[[str], list[str]] | None = None,
        camera_glob_fn: Callable[[str], list[str]] | None = None,
        video_capture_factory: Callable[[Any], Any] | None = None,
        camera_width: int = 1280,
        camera_height: int = 720,
        camera_fps: int = 30,
        v4l2_ctrl_fn: Callable[[str, int, int], bool] | None = None,
        preview_hub: Any = None,
        f455_sdk_probe: Callable[[], str] | None = None,
        f455_client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.gps_device = gps_device
        self.camera_index = camera_index
        self.gpsd_host = gpsd_host
        self.gpsd_port = gpsd_port
        self._camera_idle_s = max(1.0, float(camera_idle_s))
        self._f455_glob = f455_glob_fn or glob.glob
        self._camera_glob = camera_glob_fn or glob.glob
        self._video_capture_factory = video_capture_factory
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.camera_fps = int(camera_fps)
        self._v4l2_ctrl = v4l2_ctrl_fn or _v4l2_set_ctrl
        self._preview_hub = preview_hub
        self._f455_sdk_probe = f455_sdk_probe or _f455_sdk_problem
        self._f455_client_factory = f455_client_factory
        self._f455_client: Any = None
        self._f455_lock = threading.Lock()
        self._f455_wait_s = 2.0
        self._f455_enrolling = False
        self._f455_enroll_wait_s = 5.0
        self._f455_flag_lock = threading.Lock()
        self._cap_format: dict[str, Any] | None = None

        self._stop = threading.Event()
        self._gps_lock = threading.Lock()
        self._gps_state: dict[str, Any] = {
            "lat": None,
            "lon": None,
            "speed_kmh": None,
            "heading_deg": None,
            "accuracy_m": None,
            "satellites": None,
            "satellites_total": None,
            "fix_mode": 0,
            "fix_ok": False,
            "gpsd_connected": False,
            "tpv_mono": 0.0,
            "ts": 0.0,
        }

        self._cam_lock = threading.Lock()
        self._push_owner = None
        self._push_latest = None
        self._cap: Any = None
        self._cap_source: str | int | None = None
        self._cap_last_used = 0.0
        self._cap_last_frame_mono = 0.0
        self._cap_frames_served = 0
        self._faceid_calls = 0
        self._faceid_last_ms: float | None = None
        self._cap_pinned = False
        self._cap_stopped = False
        self._faceid_last_probe_at: float | None = None

        self._gps_thread: threading.Thread | None = None
        self._reaper_thread: threading.Thread | None = None
        if start_gpsd:
            self._gps_thread = threading.Thread(target=self._gpsd_loop, name="periph-gpsd", daemon=True)
            self._gps_thread.start()

    def _apply_gpsd_event(self, ev: dict[str, Any]) -> None:
        now_wall = time.time()
        now_mono = time.monotonic()
        with self._gps_lock:
            self._gps_state["gpsd_connected"] = True
            self._gps_state["ts"] = now_wall
            cls = ev.get("class")
            if cls == "TPV":
                self._gps_state["fix_mode"] = ev.get("fix_mode", 0)
                if ev.get("fix_ok"):
                    self._gps_state["fix_ok"] = True
                    self._gps_state["tpv_mono"] = now_mono
                    self._gps_state["lat"] = ev.get("lat")
                    self._gps_state["lon"] = ev.get("lon")
                    self._gps_state["speed_kmh"] = ev.get("speed_kmh")
                    self._gps_state["heading_deg"] = ev.get("heading_deg")
                    self._gps_state["accuracy_m"] = ev.get("accuracy_m")
                else:
                    self._gps_state["fix_ok"] = False
            elif cls == "SKY":
                if ev.get("satellites") is not None:
                    self._gps_state["satellites"] = ev["satellites"]
                if ev.get("satellites_total") is not None:
                    self._gps_state["satellites_total"] = ev["satellites_total"]

    def _gpsd_loop(self) -> None:
        while not self._stop.is_set():
            sock: socket.socket | None = None
            try:
                sock = socket.create_connection((self.gpsd_host, self.gpsd_port), timeout=5.0)
                sock.settimeout(5.0)
                sock.sendall(_GPSD_WATCH_CMD)
                with self._gps_lock:
                    self._gps_state["gpsd_connected"] = True
                buf = ""
                while not self._stop.is_set():
                    try:
                        chunk = sock.recv(4096)
                    except TimeoutError:
                        continue
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        ev = parse_gpsd_line(line)
                        if ev is not None:
                            self._apply_gpsd_event(ev)
            except OSError:
                pass
            finally:
                with self._gps_lock:
                    self._gps_state["gpsd_connected"] = False
                if sock is not None:
                    with suppress(OSError):
                        sock.close()
            self._stop.wait(2.0)

    def _fresh_gps_snapshot(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        with self._gps_lock:
            snap = dict(self._gps_state)
        if snap["fix_ok"] and (now_mono - float(snap.get("tpv_mono") or 0.0)) > _GPS_STALE_S:
            snap["fix_ok"] = False
        return snap

    def _resolve_camera_source(self) -> str | int:
        for pat in (
            "/dev/v4l/by-id/*Logi*video-index0",
            "/dev/v4l/by-id/*Webcam*video-index0",
            "/dev/v4l/by-id/*C920*video-index0",
        ):
            hits = sorted(self._camera_glob(pat))
            if hits:
                return hits[0]
        return self.camera_index

    def _open_capture_unlocked(self) -> Any:
        if self._stop.is_set() or self._cap_stopped:
            return None
        if self._cap is not None and self._cap.isOpened():
            return self._cap
        if self._cap is not None:
            with suppress(Exception):
                self._cap.release()
            self._cap = None
        factory = self._video_capture_factory
        if factory is None:
            import cv2

            factory = cv2.VideoCapture
        src = self._resolve_camera_source()
        cap = factory(src)
        if cap is None or not cap.isOpened():
            if cap is not None:
                with suppress(Exception):
                    cap.release()
            return None
        self._cap = cap
        self._cap_source = src
        self._cap_format = self._configure_capture(cap, src)
        self._cap_last_used = time.monotonic()
        if self._reaper_thread is None or not self._reaper_thread.is_alive():
            self._reaper_thread = threading.Thread(target=self._camera_reaper_loop, name="periph-cam-idle", daemon=True)
            self._reaper_thread.start()
        return cap

    def _configure_capture(self, cap: Any, src: str | int) -> dict[str, Any] | None:
        """Ask a V4L2 camera for MJPG at the configured size; return what it accepted.

        UVC webcams offer 720p30 and 1080p30 only as MJPG; the YUYV default tops out at
        about 10 fps at 720p. The pixel format is set before the size because V4L2 lists
        frame sizes per format. A camera that refuses keeps its defaults. Low-light frame
        rate drop is turned off so frame timing stays steady; ``constant_fps`` says
        whether that took.
        """
        # Device nodes only: /dev/videoN and the /dev/v4l/by-id|by-path links that
        # find a camera by model. Files and stream URLs keep their encoded format.
        if not (isinstance(src, int) or str(src).startswith("/dev/")):
            return None
        setter = getattr(cap, "set", None)
        getter = getattr(cap, "get", None)
        if setter is None or getter is None:
            return None
        with suppress(Exception):
            setter(_CAP_PROP_FOURCC, _FOURCC_MJPG)
            setter(_CAP_PROP_FRAME_WIDTH, self.camera_width)
            setter(_CAP_PROP_FRAME_HEIGHT, self.camera_height)
            setter(_CAP_PROP_FPS, self.camera_fps)
        try:
            code = int(getter(_CAP_PROP_FOURCC))
            fmt = {
                "fourcc": "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or None,
                "width": int(getter(_CAP_PROP_FRAME_WIDTH)),
                "height": int(getter(_CAP_PROP_FRAME_HEIGHT)),
                "fps": round(float(getter(_CAP_PROP_FPS)), 1),
            }
        except Exception:  # noqa: BLE001 - cv2.error and odd backends must not block opening the camera
            return None
        device = f"/dev/video{src}" if isinstance(src, int) else str(src)
        fmt["constant_fps"] = bool(self._v4l2_ctrl(device, _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
        log.info("camera %s negotiated %s", src, fmt)
        return fmt

    def _camera_reaper_loop(self) -> None:
        while not self._stop.wait(5.0):
            with self._cam_lock:
                if self._cap is None or self._cap_pinned:
                    continue
                if (time.monotonic() - self._cap_last_used) >= self._camera_idle_s:
                    with suppress(Exception):
                        self._cap.release()
                    self._cap = None

    def close(self) -> None:
        self._stop.set()
        with self._cam_lock:
            self._push_owner = self._push_latest = None
            self._cap_pinned = False
            self._cap_stopped = True
            if self._cap is not None:
                with suppress(Exception):
                    self._cap.release()
                self._cap = None

    def status(self) -> dict[str, Any]:
        gps = self._fresh_gps_snapshot()
        fix_ok = bool(gps["fix_ok"])
        gpsd_up = bool(gps["gpsd_connected"] or fix_ok)
        sats = gps.get("satellites")
        sats_tot = gps.get("satellites_total")
        mode = int(gps.get("fix_mode") or 0)
        sat_str = f"{sats}/{sats_tot} sats" if (sats is not None and sats_tot is not None) else (
            f"{sats} sats" if sats is not None else ""
        )
        if fix_ok:
            prefix = "3D fix" if mode >= 3 else "2D fix"
            gps_detail = f"{prefix} ({sat_str})" if sat_str else prefix
        elif gpsd_up:
            gps_detail = f"gpsd connected ({sat_str})" if sat_str else "gpsd connected (waiting for fix)"
        else:
            gps_detail = "gpsd unavailable"

        cam_available = False
        if self._video_capture_factory is not None:
            cam_available = True
        else:
            try:
                import cv2  # noqa: F401

                cam_available = True
            except ImportError:
                cam_available = False
        with self._cam_lock:
            cam_active = self._cap is not None and bool(self._cap.isOpened())
            cam_src = self._cap_source if self._cap_source is not None else self._resolve_camera_source()
            frames_served = self._cap_frames_served
            cam_format = self._cap_format if cam_active else None
            frame_age_s = (
                round(max(0.0, time.monotonic() - self._cap_last_frame_mono), 2)
                if self._cap_last_frame_mono > 0
                else None
            )
        tpv_mono = float(gps.get("tpv_mono") or 0.0)
        fix_age_s = round(max(0.0, time.monotonic() - tpv_mono), 2) if tpv_mono > 0 else None
        f_status = self.faceid_status()
        if self._faceid_last_probe_at is not None and "last_probe_at" not in f_status:
            f_status = {**f_status, "last_probe_at": self._faceid_last_probe_at}
        return {
            "ok": True,
            "gps": {
                "available": gpsd_up,
                "fix_ok": fix_ok,
                "fix_age_s": fix_age_s,
                "satellites": sats,
                "satellites_total": sats_tot,
                "source": "gpsd",
                "detail": gps_detail,
            },
            "faceid": f_status,
            "camera": {
                "available": cam_available,
                "active": cam_active,
                "index": self.camera_index,
                "source": str(cam_src),
                "frames_served": frames_served,
                "frame_age_s": frame_age_s,
                "format": cam_format,
            },
            "audio": {"available": True, "sample_rate": 16000, "channels": 1},
        }

    def gps_fix(self) -> dict[str, Any]:
        snap = self._fresh_gps_snapshot()
        return {
            "lat": snap["lat"] if snap["fix_ok"] else None,
            "lon": snap["lon"] if snap["fix_ok"] else None,
            "speed_kmh": snap["speed_kmh"] if snap["fix_ok"] else None,
            "heading_deg": snap["heading_deg"] if snap["fix_ok"] else None,
            "accuracy_m": snap["accuracy_m"] if snap["fix_ok"] else None,
            "satellites": snap["satellites"],
            "satellites_total": snap["satellites_total"],
            "fix_ok": bool(snap["fix_ok"]),
            "source": "gpsd",
            "ts": snap["ts"] or time.time(),
        }

    def _f455_devices(self) -> list[str]:
        for pat in (
            "/dev/v4l/by-id/usb-Intel_Intel_F45*-video-index0",
            "/dev/serial/by-id/*Intel*F45*",
        ):
            hits = sorted(self._f455_glob(pat))
            if hits:
                return hits
        return []

    def faceid_status(self) -> dict[str, Any]:
        hits = self._f455_devices()
        sdk_ok = importlib.util.find_spec("rsid_py") is not None
        if hits:
            problem = self._f455_sdk_probe()
            return {
                "available": not problem,
                "backend": "f455",
                "device": hits[0],
                "sdk_ready": not problem,
                "detail": f"F455 connected but its SDK can't load: {problem}" if problem
                else "F455 connected (SDK ok; templates stay on device)",
            }
        return {
            "available": False,
            "backend": "f455",
            "device": "",
            "sdk_ready": sdk_ok,
            "detail": "F455 USB device not detected",
        }

    def faceid_preview_frame(self) -> bytes | None:
        """The newest F455 preview square, only while a scan is streaming it.

        DriveOS fills its preview hub during ``authenticate`` in this process. The last frame stays in that
        hub's RAM after the scan, so the live flag, not the frame, decides whether anything is returned.
        """
        hub = self._preview_hub
        if hub is None:
            try:
                from driveos.biometrics.preview import HUB as hub
            except Exception:  # noqa: BLE001 - no DriveOS means no preview, never an error
                return None
        try:
            if not hub.snapshot().get("preview"):
                return None
            frame = hub.last_frame
        except Exception:  # noqa: BLE001
            return None
        return bytes(frame) if frame else None

    def counters(self) -> dict[str, Any]:
        """Cheap in-memory counters for the hardware stream; touches no device."""
        now = time.monotonic()
        gps = self._fresh_gps_snapshot()
        tpv_mono = float(gps.get("tpv_mono") or 0.0)
        return {
            "camera_frames": self._cap_frames_served,
            "camera_frame_age_s": (
                round(max(0.0, now - self._cap_last_frame_mono), 2) if self._cap_last_frame_mono > 0 else None
            ),
            "gps_fix_ok": bool(gps["fix_ok"]),
            "gps_fix_age_s": round(max(0.0, now - tpv_mono), 2) if tpv_mono > 0 else None,
            "gps_sats": gps.get("satellites"),
            "faceid_calls": self._faceid_calls,
            "faceid_last_ms": self._faceid_last_ms,
        }

    def faceid_authenticate(self, timeout_s: float = 5.0) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            return self._faceid_authenticate(timeout_s)
        finally:
            self._faceid_last_ms = round((time.monotonic() - t0) * 1000.0, 1)
            self._faceid_calls += 1

    def _f455_ready(self) -> bool:
        """True when the F455 is plugged in and its SDK loads."""
        hits = self._f455_devices()
        problem = self._f455_sdk_probe() if hits else ""
        if problem:
            log.warning("F455 request refused, SDK can't load: %s", problem)
        return bool(hits) and not problem

    def _f455(self) -> Any:
        """The one F455 client of this process; it fills the DriveOS preview hub during scans."""
        if self._f455_client is None:
            factory = self._f455_client_factory
            if factory is None:
                from driveos.biometrics.f455 import F455Client

                factory = F455Client
            self._f455_client = factory()
        return self._f455_client

    def _faceid_authenticate(self, timeout_s: float) -> dict[str, Any]:
        if self._f455_ready():
            if self._f455_enrolling:
                return {
                    "authenticated": False,
                    "driver_id": None,
                    "confidence": 0.0,
                    "spoof_detected": False,
                    "available": False,
                    "status": "Busy",
                    "reason": "busy",
                }
            if not self._f455_lock.acquire(timeout=max(0.0, timeout_s) + self._f455_wait_s):
                return self._f455_unavailable_auth()
            try:
                res = self._f455().authenticate(timeout_s)
                matched = bool(getattr(res, "matched", False))
                spoof = bool(getattr(res, "spoof_detected", False))
                avail = bool(getattr(res, "available", True))
                status_word = str(getattr(res, "status", "") or "")
                return _sanitize_faceid(
                    {
                        "authenticated": matched and not spoof,
                        "driver_id": getattr(res, "user_id", None) if matched else None,
                        "confidence": 1.0 if matched else 0.0,
                        "spoof_detected": spoof,
                        "available": avail,
                        "status": status_word or ("Success" if matched else "Timeout"),
                        "reason": "matched" if (matched and not spoof) else (status_word.lower() or "not_matched"),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("F455 SDK authenticate failed: %s", exc)
            finally:
                self._f455_lock.release()
        return self._f455_unavailable_auth()

    @staticmethod
    def _f455_unavailable_auth() -> dict[str, Any]:
        return {
            "authenticated": False,
            "driver_id": None,
            "confidence": 0.0,
            "spoof_detected": False,
            "available": False,
            "status": "Unavailable",
            "reason": "f455_unavailable",
        }

    def faceid_users(self) -> dict[str, Any]:
        if self._f455_ready() and self._f455_lock.acquire(timeout=self._f455_wait_s):
            try:
                return {"users": [str(u) for u in self._f455().list_users()], "available": True}
            except Exception as exc:  # noqa: BLE001
                log.warning("F455 list users failed: %s", exc)
            finally:
                self._f455_lock.release()
        return {"users": [], "available": False}

    def faceid_remove(self, user_id: str) -> dict[str, Any]:
        if self._f455_ready() and self._f455_lock.acquire(timeout=self._f455_wait_s):
            try:
                return {"removed": bool(self._f455().remove_user(user_id))}
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("F455 remove user failed: %s", exc)
            finally:
                self._f455_lock.release()
        return {"removed": False}

    def faceid_enroll(self, user_id: str, timeout_s: float = _ENROLL_TIMEOUT_DEFAULT_S) -> dict[str, Any]:
        unavailable = {
            "matched": False,
            "user_id": None,
            "spoof_detected": False,
            "status": "Unavailable",
            "available": False,
            "latency_ms": 0.0,
        }
        if not self._f455_ready():
            return unavailable
        with self._f455_flag_lock:
            if self._f455_enrolling:
                return {**unavailable, "status": "Busy"}
            self._f455_enrolling = True
        locked = False
        try:
            # Enroll has priority: new scans are refused and a running one is cancelled so the device frees up.
            self.faceid_cancel()
            locked = self._f455_lock.acquire(timeout=self._f455_enroll_wait_s)
            if not locked:
                return {**unavailable, "status": "Busy"}
            return _sanitize_faceid(self._f455().enroll(user_id, timeout_s).public())
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("F455 enroll failed: %s", exc)
            return unavailable
        finally:
            self._f455_enrolling = False
            if locked:
                self._f455_lock.release()

    def faceid_cancel(self) -> dict[str, Any]:
        client = self._f455_client
        if client is not None:
            try:
                client.cancel()
            except Exception as exc:  # noqa: BLE001
                log.warning("F455 cancel failed: %s", exc)
        return {"ok": True}

    def camera_start(self) -> dict[str, Any]:
        with self._cam_lock:
            self._cap_stopped = False
            cap = self._open_capture_unlocked()
            if cap is None:
                return {"ok": False, "active": False, "source": ""}
            self._cap_pinned = True
            self._cap_last_used = time.monotonic()
            self._cap_last_frame_mono = self._cap_last_used
            self._cap_frames_served += 1
            with suppress(Exception):
                cap.read()
            return {"ok": True, "active": True, "source": str(self._cap_source)}

    def push_start(self, owner, width, height, fps, preview=False):
        import cv2
        with self._cam_lock:
            if self._stop.is_set() or (preview and self._cap_stopped) or self._push_owner not in (None, owner):
                return False
            self._cap_stopped = False
            cap = self._open_capture_unlocked()
            if cap is None:
                return False
            self._push_owner = owner
            self._push_latest = None
            for key, value in ((cv2.CAP_PROP_FOURCC, _FOURCC_MJPG),
                               (cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                               (cv2.CAP_PROP_FPS, fps), (cv2.CAP_PROP_BUFFERSIZE, 1),
                               (cv2.CAP_PROP_CONVERT_RGB, 0)):
                if not cap.set(key, value):
                    return False
            return int(cap.get(cv2.CAP_PROP_FOURCC)) == _FOURCC_MJPG

    def push_frame(self, owner):
        with self._cam_lock:
            if self._push_owner is not owner or self._cap is None or self._stop.is_set():
                return None
            ok, frame = self._cap.read()
            if not ok:
                return None
            data = frame.tobytes()
            end = data.rfind(b"\xff\xd9")
            if not data.startswith(b"\xff\xd8") or end < 2:
                return None
            self._push_latest = data[:end+2]
            self._cap_last_used = self._cap_last_frame_mono = time.monotonic()
            self._cap_frames_served += 1
            return self._push_latest

    def push_close(self, owner):
        with self._cam_lock:
            if self._push_owner is not owner:
                return
            self._push_owner = self._push_latest = None
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._cap_stopped = not self._cap_pinned

    def camera_stop(self) -> dict[str, Any]:
        with self._cam_lock:
            self._push_owner = self._push_latest = None
            self._cap_pinned = False
            self._cap_stopped = True
            if self._cap is not None:
                with suppress(Exception):
                    self._cap.release()
                self._cap = None
        return {"ok": True, "active": False}

    def camera_frame_jpeg(self) -> bytes | None:
        try:
            import cv2
        except ImportError:
            if self._video_capture_factory is None:
                return None
            cv2 = None  # type: ignore[assignment]
        with self._cam_lock:
            if self._push_owner is not None:
                return self._push_latest
            cap = self._open_capture_unlocked()
            if cap is None:
                return None
            self._cap_last_used = time.monotonic()
            self._cap_last_frame_mono = self._cap_last_used
            self._cap_frames_served += 1
            ok, frame = cap.read()
            if not ok or frame is None:
                with suppress(Exception):
                    cap.release()
                self._cap = None
                cap = self._open_capture_unlocked()
                if cap is None:
                    return None
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None
            self._cap_last_used = time.monotonic()
            self._cap_last_frame_mono = self._cap_last_used
            self._cap_frames_served += 1
        if isinstance(frame, (bytes, bytearray)):
            return bytes(frame)
        ok_enc, buf = cv2.imencode(".jpg", frame)
        return bytes(buf.tobytes()) if ok_enc else None

    def read_audio_chunk(self) -> bytes | None:
        return None

    def write_audio_chunk(self, pcm: bytes) -> None:
        _ = pcm

    def doa_snapshot(self) -> dict[str, Any]:
        return {"azimuth_deg": None, "speech_detected": False, "ts": time.time()}


FRAME_MAX_W_RANGE = (160, 1920)
FRAME_QUALITY_RANGE = (30, 95)
FRAME_DEFAULT_QUALITY = 80


def _bounded_int(raw: str | None, name: str, bounds: tuple[int, int]) -> int | None:
    """Parse an optional integer query value, clamping it to ``bounds``; non-integers are a 400."""
    if raw is None:
        return None
    from fastapi import HTTPException

    try:
        value = int(raw)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"{name} must be an integer") from None
    return max(bounds[0], min(bounds[1], value))


def _resize_jpeg(jpg: bytes, max_w: int | None, quality: int | None) -> bytes | None:
    """Downscale to ``max_w`` (never upscaling, aspect kept) and re-encode; None when the frame cannot be decoded."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(jpg)) as im:
            im.load()
            img = im.convert("RGB")
    except (OSError, ValueError):
        return None
    if max_w is not None and img.width > max_w:
        img = img.resize((max_w, max(1, round(img.height * max_w / img.width))), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality if quality is not None else FRAME_DEFAULT_QUALITY)
    return out.getvalue()


def create_app(
    provider: LocalPeripheralProvider | Any,
    secret: str,
    *,
    audio_enabled: bool = True,
    gps_interval_s: float = 1.0,
):
    """Build the authenticated FastAPI peripheral bridge ASGI app."""
    from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse, Response

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            closer = getattr(provider, "close", None)
            if callable(closer):
                await asyncio.to_thread(closer)

    app = FastAPI(title="Nova Peripheral Bridge", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.provider = provider
    app.state.audio_enabled = audio_enabled

    def check_token(token: str) -> auth.Claims:
        try:
            return auth.verify_token(secret, token)
        except auth.AuthError as exc:
            log.info("peripheral connection refused: %s", exc.reason)
            raise HTTPException(status_code=401, detail="unauthorized") from None

    async def check_ws(ws: WebSocket) -> auth.Claims | None:
        token = auth.bearer(ws.headers.get("authorization")) or ws.query_params.get("token") or ""
        try:
            return auth.verify_token(secret, token)
        except auth.AuthError as exc:
            log.info("peripheral ws refused: %s", exc.reason)
            await ws.close(code=4401, reason="unauthorized")
            return None

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/api/peripherals/status")
    async def peripheral_status(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        data = await asyncio.to_thread(provider.status)
        return JSONResponse(data)

    @app.get("/api/gps")
    async def get_gps(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        fix = await asyncio.to_thread(provider.gps_fix)
        return JSONResponse(fix)

    @app.websocket("/ws/gps")
    async def ws_gps(ws: WebSocket):
        claims = await check_ws(ws)
        if claims is None:
            return
        await ws.accept()
        try:
            fix = await asyncio.to_thread(provider.gps_fix)
            await ws.send_json({"type": "gps", **fix})
            while True:
                try:
                    raw = await asyncio.wait_for(ws.receive_text(), timeout=gps_interval_s)
                    cmd = json.loads(raw) if raw else {}
                    if cmd.get("type") == "poll":
                        fix = await asyncio.to_thread(provider.gps_fix)
                        await ws.send_json({"type": "gps", **fix})
                except TimeoutError:
                    fix = await asyncio.to_thread(provider.gps_fix)
                    await ws.send_json({"type": "gps", **fix})
        except WebSocketDisconnect:
            pass

    @app.get("/api/faceid/status")
    async def faceid_status(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        st = _sanitize_faceid(await asyncio.to_thread(provider.faceid_status))
        return JSONResponse(st)

    @app.post("/api/faceid/authenticate")
    async def faceid_authenticate(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        timeout_s = 5.0
        try:
            body = await request.json()
            if isinstance(body, dict) and "timeout_s" in body:
                timeout_s = max(0.5, min(30.0, float(body["timeout_s"])))
        except ValueError:
            pass
        res = _sanitize_faceid(await asyncio.to_thread(provider.faceid_authenticate, timeout_s))
        return JSONResponse(res)

    @app.get("/api/faceid/users")
    async def faceid_users(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        return JSONResponse(await asyncio.to_thread(provider.faceid_users))

    async def _user_id_body(request: Request) -> tuple[str, dict[str, Any]]:
        try:
            body = await request.json()
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        user_id = _valid_user_id(body.get("user_id"))
        if user_id is None:
            raise HTTPException(status_code=400, detail="user_id must be 1-64 characters of A-Z a-z 0-9 _ . -")
        return user_id, body

    @app.post("/api/faceid/enroll")
    async def faceid_enroll(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        user_id, body = await _user_id_body(request)
        try:
            timeout_s = max(1.0, min(120.0, float(body.get("timeout_s", _ENROLL_TIMEOUT_DEFAULT_S))))
        except (TypeError, ValueError):
            timeout_s = _ENROLL_TIMEOUT_DEFAULT_S
        try:
            res = await asyncio.to_thread(provider.faceid_enroll, user_id, timeout_s)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(_sanitize_faceid(res))

    @app.post("/api/faceid/remove")
    async def faceid_remove(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        user_id, _ = await _user_id_body(request)
        try:
            res = await asyncio.to_thread(provider.faceid_remove, user_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(res)

    @app.post("/api/faceid/cancel")
    async def faceid_cancel(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        return JSONResponse(await asyncio.to_thread(provider.faceid_cancel))

    @app.get("/api/faceid/preview")
    async def faceid_preview(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        read = getattr(provider, "faceid_preview_frame", None)
        frame = await asyncio.to_thread(read) if read is not None else None
        if not frame:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(content=frame, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/camera")
    async def ws_camera(ws: WebSocket):
        if await check_ws(ws) is None:
            return
        await ws.accept()
        owner = object()
        active = False
        command = asyncio.create_task(ws.receive_json())
        try:
            while True:
                if not active or command.done():
                    msg = await command
                    op = msg.get("type")
                    if op == "clock" and not active:
                        await ws.send_json({"type": "clock", "now": time.time_ns()})
                        command = asyncio.create_task(ws.receive_json())
                        continue
                    if op in ("stop", "mute"):
                        await asyncio.to_thread(provider.push_close, owner)
                        await ws.send_json({"type": "stopped"})
                        return
                    if op not in ("start", "set_profile") or (op == "set_profile" and not active):
                        await ws.close(code=4400)
                        return
                    w, h, fps = msg.get("width", 640), msg.get("height", 480), msg.get("fps", 30)
                    if (w, h) not in ((640, 480), (1280, 720)) or fps not in (15, 30):
                        await ws.close(code=4400)
                        return
                    active = await asyncio.to_thread(provider.push_start, owner, w, h, fps, msg.get("preview") is True or op == "set_profile")
                    if not active:
                        await ws.close(code=1013)
                        return
                    await ws.send_json({"type": "started", "width": w, "height": h, "fps": fps})
                    command = asyncio.create_task(ws.receive_json())
                jpg = await asyncio.to_thread(provider.push_frame, owner)
                if not jpg:
                    await ws.close(code=1011)
                    return
                if not command.done():
                    if msg.get("timing") is True:
                        await ws.send_json({"type": "frame", "sent_ns": time.time_ns()})
                    await asyncio.wait_for(ws.send_bytes(jpg), 2)
        except (WebSocketDisconnect, TimeoutError):
            pass
        finally:
            command.cancel()
            await asyncio.gather(command, return_exceptions=True)
            await asyncio.to_thread(provider.push_close, owner)

    @app.get("/api/camera/frame")
    async def camera_frame(request: Request, format: str = "jpeg", max_w: str | None = None, q: str | None = None):
        check_token(auth.bearer(request.headers.get("authorization")))
        width = _bounded_int(max_w, "max_w", FRAME_MAX_W_RANGE)
        quality = _bounded_int(q, "q", FRAME_QUALITY_RANGE)
        jpg = await asyncio.to_thread(provider.camera_frame_jpeg)
        if not jpg:
            raise HTTPException(status_code=503, detail="camera_unavailable")
        if width is not None or quality is not None:
            try:
                jpg = await asyncio.to_thread(_resize_jpeg, jpg, width, quality)
            except ModuleNotFoundError as exc:
                if exc.name != "PIL":
                    raise
                raise HTTPException(status_code=503, detail="frame_resize_unavailable: Pillow is not installed") from exc
            if jpg is None:
                raise HTTPException(status_code=503, detail="camera_unavailable")
        if (format or "jpeg").lower() == "json":
            return JSONResponse({"mime": "image/jpeg", "data_b64": base64.b64encode(jpg).decode("ascii")})
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/camera/start")
    async def camera_start(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        res = await asyncio.to_thread(provider.camera_start)
        if not res.get("ok"):
            raise HTTPException(status_code=503, detail="camera_unavailable")
        return JSONResponse(res)

    @app.post("/api/camera/stop")
    async def camera_stop(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        res = await asyncio.to_thread(provider.camera_stop)
        return JSONResponse(res)

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket):
        claims = await check_ws(ws)
        if claims is None:
            return
        if not audio_enabled:
            await ws.close(code=4404, reason="audio_disabled")
            return
        await ws.accept()
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = msg["bytes"]
                    if pcm:
                        await asyncio.to_thread(provider.write_audio_chunk, pcm)
                        out = await asyncio.to_thread(provider.read_audio_chunk)
                        if out:
                            await ws.send_bytes(out)
                elif msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    op = cmd.get("type")
                    if op == "doa":
                        doa = await asyncio.to_thread(provider.doa_snapshot)
                        await ws.send_json({"type": "doa", **doa})
                    elif op == "capture":
                        out = await asyncio.to_thread(provider.read_audio_chunk)
                        if out:
                            await ws.send_bytes(out)
        except WebSocketDisconnect:
            pass

    return app


def run_daemon(
    settings: Settings | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    cert: str | None = None,
    key: str | None = None,
    audio_enabled: bool = True,
    check_only: bool = False,
    telemetry: Any = None,
) -> int:
    """Validate security config and run the peripheral bridge daemon via Uvicorn."""
    cfg = settings or Settings.load()
    problem = config_problem(cfg, host=host, cert=cert, key=key)
    if problem:
        print(f"nova peripheral-daemon refused to start: {problem}", file=sys.stderr)
        return 2

    bind_host = (host if host is not None else cfg.get("PERIPHERAL_HOST", DEFAULT_HOST)) or DEFAULT_HOST
    bind_port = int(port if port is not None else cfg.num("PERIPHERAL_PORT", DEFAULT_PORT))
    cert_path = cert if cert is not None else (cfg.get("PERIPHERAL_TLS_CERT") or cfg.get("SESSION_TLS_CERT"))
    key_path = key if key is not None else (cfg.get("PERIPHERAL_TLS_KEY") or cfg.get("SESSION_TLS_KEY"))
    audio_flag = audio_enabled and (cfg.get("PERIPHERAL_AUDIO", "on").strip().lower() not in ("off", "false", "0"))
    if check_only:
        return 0

    import uvicorn

    provider = LocalPeripheralProvider()
    app = create_app(provider, cfg.get("SESSION_TOKEN_SECRET"), audio_enabled=audio_flag)
    ssl_kw: dict[str, Any] = {}
    if cert_path and key_path:
        ssl_kw = {"ssl_certfile": cert_path, "ssl_keyfile": key_path}
    sampler = None
    interval = cfg.num("PI_HW_SAMPLE_S", 1.0)
    if telemetry is not None and telemetry.enabled and interval > 0:
        from .health import HostSampler

        sampler = HostSampler(interval, write=lambda r: telemetry.hw(**r), provider=provider)
        sampler.start()
    try:
        uvicorn.run(app, host=bind_host, port=bind_port, access_log=False, log_level="info", **ssl_kw)
    finally:
        if sampler is not None:
            sampler.stop()
        provider.close()
    return 0
