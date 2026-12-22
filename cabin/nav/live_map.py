"""MapLibre view of the current GPS fix, drawn by DriveOS's off-screen map worker.

The shared library is built on the Pi against the MapLibre package DriveOS already
links. When that library is absent the panel keeps the still image and the app
still starts.
"""
from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
import time
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtQml import qmlRegisterType
from PySide6.QtQuick import QQuickImageProvider, QQuickPaintedItem

log = logging.getLogger("nav.map")

_PIN_M = 60.0
_MOVE_FIXES = 3
HOT_PERIOD_MS = 250
PREWARM_PERIOD_MS = 500
PREWARM_S = 30.0
PREFETCH_ZOOM = (12.0, 16.0)       # the follow camera sits at 16
OVERVIEW_EASE_MS = 800.0           # zoom out to the whole trip
OVERVIEW_HOLD_S = 3.0              # then show it, car to destination, this long
OVERVIEW_BUTTON_HOLD_S = 5.0       # explicit Overview button holds destination view for 5 seconds
FOLLOW_EASE_MS = 1500.0            # before gliding down onto the car
DRAG_HOLD_S = 10.0                 # a dragged map stays put this long before following again
MIN_ZOOM_OFFSET = -7.5
MAX_ZOOM_OFFSET = 2.5
_PIN_SPEED_MPS = 1.0

def _meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = p1 - p2, math.radians(lon1 - lon2)
    h = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * 6_371_000.0 * math.asin(math.sqrt(h))


class PositionPin:
    """Where to draw a stopped car. A weak lock wanders tens of metres, and its first fix can be a street off.

    While stopped, the pin is the accuracy-weighted mean of every fix, so it settles on the true spot the longer
    the car stands. Moving (by speed, or ``_MOVE_FIXES`` fixes in a row more than ``_PIN_M`` away) resets it.
    """

    def __init__(self) -> None:
        self._sum = [0.0, 0.0, 0.0]          # weighted lat, lon, total weight
        self._away = 0

    def update(self, lat: float, lon: float, speed_mps: float, accuracy_m: float | None = None) -> tuple[float, float]:
        w = 1.0 / max(accuracy_m or 10.0, 2.0) ** 2
        if speed_mps >= _PIN_SPEED_MPS or not self._sum[2]:
            return self._reset(lat, lon, w)
        held = (self._sum[0] / self._sum[2], self._sum[1] / self._sum[2])
        if _meters(held[0], held[1], lat, lon) > _PIN_M:
            self._away += 1
            return self._reset(lat, lon, w) if self._away >= _MOVE_FIXES else held
        self._away = 0
        self._sum = [self._sum[0] + lat * w, self._sum[1] + lon * w, self._sum[2] + w]
        return (self._sum[0] / self._sum[2], self._sum[1] / self._sum[2])

    def _reset(self, lat: float, lon: float, w: float) -> tuple[float, float]:
        self._sum, self._away = [lat * w, lon * w, w], 0
        return (lat, lon)

_EMPTY = '{"type":"FeatureCollection","features":[]}'
_HERE = {"name": "Current location", "eta": "—", "duration": "—", "distance": "—", "arrival": "—"}
_ROOT = Path(__file__).resolve().parents[2]
_lib = None
_looked = False
_session = None
_provider = None


def library_path() -> Path | None:
    env = os.environ.get("NOVA_MAP_LIB", "")
    if env and Path(env).is_file():
        return Path(env)
    for rel in ("mapservice/build/libnova_map.so", "packaging/map-service/libnova_map.so"):
        path = _ROOT / rel
        if path.is_file():
            return path
    return None


def load_library():
    """The MapLibre worker, or None when this machine has no build of it."""
    global _lib, _looked
    if _looked:
        return _lib
    _looked = True
    path = library_path()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        log.warning("live map library could not be loaded")
        return None
    if hasattr(lib, "nova_tile_guard"):
        from .tile_guard import TileGuard
        try:
            lib.tile_guard = TileGuard(lib)
        except OSError:
            log.warning("Tile validator unavailable, using native loading")
    lib.nova_map_create.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_char_p,
                                    ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nova_map_create.restype = ctypes.c_void_p
    lib.nova_map_destroy.argtypes = [ctypes.c_void_p]
    lib.nova_map_set_period.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nova_map_set_car.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.nova_map_follow.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                    ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.nova_map_set_route.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    for name, types in (
        ("nova_map_set_pins", [ctypes.c_void_p, ctypes.c_char_p]),
        ("nova_map_set_stops", [ctypes.c_void_p, ctypes.c_char_p]),
        ("nova_map_set_results", [ctypes.c_void_p, ctypes.c_char_p]),
        ("nova_map_set_maneuver", [ctypes.c_void_p, ctypes.c_char_p]),
        ("nova_map_fit", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                          ctypes.c_double, ctypes.c_double, ctypes.c_double]),
        ("nova_map_camera", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
                             ctypes.c_double, ctypes.c_double]),
        ("nova_map_ease_camera", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
                                  ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                  ctypes.c_double, ctypes.c_double]),
        ("nova_map_prefetch", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_double]),
        ("nova_map_move_by", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]),
        ("nova_map_gesture", [ctypes.c_void_p, ctypes.c_int]),
        ("nova_map_scale_by", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]),
        ("nova_map_follow_zoom", [ctypes.c_void_p, ctypes.c_double]),
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = types
    bearing_fn = getattr(lib, "nova_map_bearing", None)
    if bearing_fn is not None:
        bearing_fn.argtypes = [ctypes.c_void_p]
        bearing_fn.restype = ctypes.c_double
    lib.nova_map_take.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
                                  ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
    lib.nova_map_take.restype = ctypes.POINTER(ctypes.c_uint8)
    lib.nova_map_failed.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.nova_map_failed.restype = ctypes.c_int
    _lib = lib
    return lib


def _latlon(point) -> tuple[float, float] | None:
    lat = getattr(point, "lat", None)
    lon = getattr(point, "lon", None)
    if lat is None:
        if point is None or len(point) < 2:
            return None
        lat, lon = point[0], point[1]
    return float(lat), float(lon)


_CONG_CODE = {"low": "l", "moderate": "m", "heavy": "h", "severe": "s"}


def _json_str(s: str) -> str:
    import json
    return json.dumps(str(s), ensure_ascii=False)


def _coords_list(points) -> list[tuple[float, float]]:
    coords: list[tuple[float, float]] = []
    for point in points or ():
        lon = getattr(point, "lon", None)
        lat = getattr(point, "lat", None)
        if lon is None:
            if point is None or len(point) < 2:
                continue
            lat, lon = point[0], point[1]
        coords.append((float(lon), float(lat)))
    return coords


def route_geojson(points, limit: int = 400, congestion: list[str] | None = None) -> str:
    """Traffic-colored or blue line. Points are GeoPoints or (lat, lon) pairs, thinned to `limit`."""
    raw = _coords_list(points)
    if len(raw) < 2:
        return _EMPTY
    coords = raw
    cong_list = [str(c).lower() for c in (congestion or ())]
    if len(coords) > limit:
        from cabin.services.maps import simplify
        coords = [(lon, lat) for lat, lon in simplify([(lat, lon) for lon, lat in coords], limit)]
    if len(coords) < 2:
        return _EMPTY
    if not cong_list:
        body = ",".join(f"[{lon:.6f},{lat:.6f}]" for lon, lat in coords)
        return ('{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"c":"u"},'
                '"geometry":{"type":"LineString","coordinates":[' + body + ']}}]}')

    seg_count = len(coords) - 1
    src_count = len(cong_list)
    features: list[str] = []
    run_code: str | None = None
    run_pts: list[tuple[float, float]] = []
    for idx in range(seg_count):
        src_idx = min(src_count - 1, int(idx * src_count / seg_count))
        code = _CONG_CODE.get(cong_list[src_idx], "u")
        if run_code is None:
            run_code = code
            run_pts = [coords[idx], coords[idx + 1]]
        elif code == run_code:
            run_pts.append(coords[idx + 1])
        else:
            body = ",".join(f"[{lon:.6f},{lat:.6f}]" for lon, lat in run_pts)
            features.append(
                '{"type":"Feature","properties":{"c":"%s"},"geometry":{"type":"LineString","coordinates":[%s]}}'
                % (run_code, body)
            )
            run_code = code
            run_pts = [coords[idx], coords[idx + 1]]
    if run_code is not None and len(run_pts) >= 2:
        body = ",".join(f"[{lon:.6f},{lat:.6f}]" for lon, lat in run_pts)
        features.append(
            '{"type":"Feature","properties":{"c":"%s"},"geometry":{"type":"LineString","coordinates":[%s]}}'
            % (run_code, body)
        )
    return '{"type":"FeatureCollection","features":[' + ",".join(features) + "]}"


def stops_geojson(stops) -> str:
    """Named intermediate waypoints and final destination for `dos-stops`."""
    features: list[str] = []
    items = list(stops or ())
    for idx, stop in enumerate(items):
        if isinstance(stop, dict):
            lat, lon = stop.get("lat"), stop.get("lon")
            name = str(stop.get("name") or f"Stop {idx + 1}")
            dest = bool(stop.get("dest", idx == len(items) - 1))
        else:
            pt = _latlon(stop)
            if pt is None:
                continue
            lat, lon = pt
            name = str(getattr(stop, "name", "") or (stop[2] if not hasattr(stop, "lat") and len(stop) > 2 else f"Stop {idx + 1}"))
            dest = bool(stop[3] if not hasattr(stop, "lat") and len(stop) > 3 else (idx == len(items) - 1))
        if lat is None or lon is None:
            continue
        features.append(
            '{"type":"Feature","properties":{"name":%s,"dest":%s},"geometry":{"type":"Point","coordinates":[%.6f,%.6f]}}'
            % (_json_str(name), "true" if dest else "false", float(lon), float(lat))
        )
    return '{"type":"FeatureCollection","features":[' + ",".join(features) + "]}" if features else _EMPTY


def results_geojson(results) -> str:
    """Numbered POI search results for `dos-results`."""
    features: list[str] = []
    for idx, item in enumerate(results or (), start=1):
        if isinstance(item, dict):
            lat, lon = item.get("lat"), item.get("lon")
            name = str(item.get("name") or f"Place {idx}")
        else:
            pt = _latlon(item)
            if pt is None:
                continue
            lat, lon = pt
            name = str(getattr(item, "name", "") or f"Place {idx}")
        if lat is None or lon is None:
            continue
        features.append(
            '{"type":"Feature","properties":{"n":%d,"name":%s},"geometry":{"type":"Point","coordinates":[%.6f,%.6f]}}'
            % (idx, _json_str(name), float(lon), float(lat))
        )
    return '{"type":"FeatureCollection","features":[' + ",".join(features) + "]}" if features else _EMPTY


def maneuver_geojson(seg_points, bearing_deg: float | None = None) -> str:
    """Highlighted turn segment + 3D road-aligned arrowhead for `dos-man`."""
    coords = _coords_list(seg_points)
    if len(coords) < 2:
        return _EMPTY
    body = ",".join(f"[{lon:.6f},{lat:.6f}]" for lon, lat in coords)
    if bearing_deg is None:
        p1, p2 = coords[-2], coords[-1]
        dlon = math.radians(p2[0] - p1[0])
        la1, la2 = math.radians(p1[1]), math.radians(p2[1])
        y = math.sin(dlon) * math.cos(la2)
        x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(dlon)
        bearing_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    head_lon, head_lat = coords[-1]
    return (
        '{"type":"FeatureCollection","features":['
        '{"type":"Feature","properties":{"k":"seg"},"geometry":{"type":"LineString","coordinates":[' + body + ']}},'
        '{"type":"Feature","properties":{"k":"head","b":%.2f},"geometry":{"type":"Point","coordinates":[%.6f,%.6f]}}'
        ']}'
    ) % (float(bearing_deg), head_lon, head_lat)


_KINDS = {"dest", "poi", "charge"}


def pins_geojson(pins) -> str:
    """Place dots. The car is the live fix, so a car pin is not drawn again."""
    features: list[str] = []
    for pin in pins or ():
        if pin is None or len(pin) < 2:
            continue
        kind = str(pin[2]) if len(pin) > 2 else "poi"
        if kind == "car":
            continue
        if kind not in _KINDS:
            kind = "poi"
        features.append(
            '{"type":"Feature","properties":{"k":"%s"},"geometry":{"type":"Point","coordinates":[%.6f,%.6f]}}'
            % (kind, float(pin[1]), float(pin[0])))
    if not features:
        return _EMPTY
    return '{"type":"FeatureCollection","features":[' + ",".join(features) + "]}"


def frame_bounds(points):
    """South, west, north, east around the places, or None when they are one spot."""
    lats: list[float] = []
    lons: list[float] = []
    for point in points or ():
        lat = getattr(point, "lat", None)
        lon = getattr(point, "lon", None)
        if lat is None:
            if point is None or len(point) < 2:
                continue
            lat, lon = float(point[0]), float(point[1])
        lats.append(float(lat))
        lons.append(float(lon))
    if not lats:
        return None
    south, north = min(lats), max(lats)
    west, east = min(lons), max(lons)
    if (north - south) < 1e-5 and (east - west) < 1e-5:
        return None
    pad_lat = max((north - south) * 0.08, 0.002)
    pad_lon = max((east - west) * 0.08, 0.002)
    return south - pad_lat, west - pad_lon, north + pad_lat, east + pad_lon


class LiveMap:
    """Owns the worker. The GUI thread only copies finished frames."""

    def __init__(self, engine) -> None:
        global _session
        self.engine = engine
        self._lib = None
        self._map = None
        self._shown = False
        self._preview = False
        self._follow_only = False
        self._dismissed = False
        self._live = False
        self._pins: list = []
        self._preview_route: list = []
        self._nav_route: list = []
        self._congestion: list[str] = []
        self._stops: list = []
        self._results: list = []
        self._maneuver: tuple = ([], None)
        self._camera_mode: str = "follow_3d"
        self._zoom_offset: float = 0.0
        self._north_up_override: bool | None = None
        self._dragging: bool = False
        self._overview_timer: threading.Timer | None = None
        self._fix: dict | None = None
        self._last_fix_state: str | None = None
        self._pin = PositionPin()
        self._warned = False
        self._warmed = False
        self._prefetched = ""
        self._overviewed: tuple | None = None
        self._overview_until = 0.0
        self._overview_gen = 0
        _session = self
        if _provider is not None:
            _provider.session = self

    @property
    def available(self) -> bool:
        return load_library() is not None

    def show(self, announce: bool = True) -> bool:
        self._dismissed = False
        self._shown = True
        self._preview = False
        self._follow_only = bool(announce)
        if announce:
            self._nav_route = []
        self.engine.emit("map_open", True)
        if announce and not self._has_destination():
            self.engine.emit("nav", dict(_HERE))
        ok = self._ensure()
        self._apply_pace()
        return ok

    def hide(self) -> None:
        self._shown = False
        self._dismissed = True
        self._follow_only = False
        if self._pins or self._preview_route:
            self._preview = True
            if self._map and self._lib:
                self._frame_preview()
        self._apply_pace()
        self.engine.emit("map_open", False)

    def preview(self, pins, route=None) -> None:
        """Fit the reply card to these places. Does not open the nav page."""
        self._pins = [tuple(pin) for pin in (pins or [])]
        self._preview_route = list(route or [])
        if self._shown:
            return
        self._preview = True
        self._follow_only = False
        self._ensure()
        self._apply_pace()

    def on_card(self, value) -> None:
        hero = value.get("hero") if isinstance(value, dict) else None
        if not isinstance(hero, dict) or hero.get("kind") != "map":
            self.stop_preview()
            return
        self.preview(hero.get("pins") or [], hero.get("route"))

    def stop_preview(self) -> None:
        was = self._preview
        self._preview = False
        if self._shown:
            return
        self._pins = []
        self._preview_route = []
        if was:
            self._apply_pace()

    def on_gps(self, fix) -> None:
        if not isinstance(fix, dict) or "lat" not in fix or "lon" not in fix:
            return
        fix_state = str(fix.get("fix_state") or "")
        state_changed = bool(fix_state and fix_state != self._last_fix_state)
        if state_changed:
            self._pin = PositionPin()
            self._last_fix_state = fix_state
        speed = 0.0 if fix.get("stationary") else float(fix.get("speed_mps") or 0.0)
        lat, lon = self._pin.update(float(fix["lat"]), float(fix["lon"]), speed, fix.get("accuracy_m"))
        self._fix = {**fix, "lat": lat, "lon": lon}
        if not self._warmed and fix_state != "no_fix":
            self._warmed = True
            self.prewarm()
        if self._map and self._lib:
            self._lib.nova_map_set_car(self._map, lat, lon, float(fix.get("heading") or 0.0))
            if state_changed and not self._preview and time.monotonic() >= self._overview_until:
                self._follow(0.0)
        if self._shown or self._preview:
            self._apply_pace()

    def prewarm(self, seconds: float = PREWARM_S) -> None:
        """Load the style, sprites, fonts and nearby tiles off screen, so the first open is not a cold start."""
        cfg = getattr(self.engine, "cfg", None)
        if cfg is not None and hasattr(cfg, "flag") and not cfg.flag("MAP_PREWARM", True):
            return
        if self._map or load_library() is None or not self._ensure():
            return
        self._lib.nova_map_set_period(self._map, PREWARM_PERIOD_MS)
        lib, handle = self._lib, self._map

        def settle() -> None:
            if self._map is handle and not self._rendering():
                lib.nova_map_set_period(handle, 0)
        timer = threading.Timer(seconds, settle)
        timer.daemon = True
        timer.start()

    def clear(self) -> None:
        """Forget the last route and pins so the next trip never shows an old line."""
        self._cancel_overview()
        self._nav_route, self._pins, self._preview_route = [], [], []
        self._congestion, self._stops, self._results = [], [], []
        self._maneuver = ([], None)
        self._preview = False
        self._camera_mode = "follow_3d"
        self._zoom_offset = 0.0
        self._overviewed = None
        if self._map and self._lib:
            self._push_route()
        self._apply_pace()

    def set_camera_mode(self, mode: str) -> None:
        self._camera_mode = "overview" if str(mode).lower() == "overview" else "follow_3d"
        if not self._map or not self._lib:
            return
        points = self._line()
        if self._camera_mode == "overview" and len(points) >= 2:
            fit = self._fn("nova_map_fit")
            here = self._position()[:2]
            box = frame_bounds([here] + [p for p in (_latlon(x) for x in points) if p is not None])
            if fit is not None and box is not None:
                self._lib.nova_map_follow(self._map, 0, 0, 15.0, 0.0, 0.0, 0.0)
                fit(self._map, box[0], box[1], box[2], box[3], 72.0, 500.0)
                return
        self._follow(500.0)

    def set_stops(self, stops) -> None:
        self._stops = list(stops or ())
        fn = self._fn("nova_map_set_stops")
        if fn is not None and self._map:
            fn(self._map, stops_geojson(self._stops).encode())

    def set_results(self, results) -> None:
        self._results = list(results or ())
        fn = self._fn("nova_map_set_results")
        if fn is not None and self._map:
            fn(self._map, results_geojson(self._results).encode())

    def set_maneuver(self, seg_points, bearing_deg: float | None = None) -> None:
        self._maneuver = (list(seg_points or ()), bearing_deg)
        fn = self._fn("nova_map_set_maneuver")
        if fn is not None and self._map:
            fn(self._map, maneuver_geojson(self._maneuver[0], bearing_deg).encode())

    def on_nav(self, value) -> None:
        if isinstance(value, dict) and value.get("_patch"):
            return
        if isinstance(value, dict) and value.get("active") is False:
            self.clear()
            if self._shown:
                self.hide()
            return
        if not isinstance(value, dict):
            return
        if "congestion" in value:
            self._congestion = list(value.get("congestion") or ())
        if "stops" in value:
            self._stops = list(value.get("stops") or ())
        if "results" in value:
            self._results = list(value.get("results") or ())
        if "maneuver" in value and isinstance(value["maneuver"], dict):
            m = value["maneuver"]
            segment = (list(m.get("points") or ()), m.get("bearing"))
            if segment != self._maneuver:
                self.set_maneuver(*segment)
        if "camera_mode" in value and value["camera_mode"] in ("follow_3d", "overview"):
            self._camera_mode = str(value["camera_mode"])
        if value.get("route_started") and value.get("active") and not value.get("map"):
            self._nav_route, self._pins, self._preview_route = [], [], []
            self._stops, self._results, self._congestion = [], [], []
            self.show(announce=False)
            return
        if not value.get("map"):
            if self._shown and self._map and self._lib:
                self.set_camera_mode(self._camera_mode)
            return
        route = value.get("route")
        if route:
            self._nav_route = list(route)
        pins = value.get("pins")
        if pins:
            self._pins = list(pins)
        self._dismissed = False
        self.show(announce=False)

    async def close(self) -> None:
        self._cancel_overview()
        lib, handle, self._map = self._lib, self._map, None
        self._shown = False
        if lib is not None and handle:
            lib.nova_map_destroy(handle)

    def pull(self):
        """One BGRA frame copied out of the worker, or None when it has nothing new."""
        if self._shown or self._preview:
            self._apply_pace()
        if not self._map or not self._lib or not self._rendering():
            return None
        w, h, stride = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        ptr = self._lib.nova_map_take(self._map, ctypes.byref(w), ctypes.byref(h), ctypes.byref(stride))
        if not ptr or not w.value or not h.value:
            return None
        step = stride.value or w.value * 4
        return w.value, h.value, step, ctypes.string_at(ptr, step * h.value)

    def _rendering(self) -> bool:
        return bool((self._shown or self._preview) and self._map)

    def _heading_up(self) -> bool:
        """North-up by default: a weak fix makes the heading swing and the map spin."""
        if self._north_up_override is not None:
            return not self._north_up_override
        cfg = getattr(self.engine, "cfg", None)
        return bool(cfg is not None and str(cfg.get("MAP_HEADING_UP", "off")).lower() in ("1", "on", "true", "yes"))

    def _hot(self) -> bool:
        flags = getattr(self.engine, "thermal_flags", None) or {}
        return bool(flags.get("map_service_off"))

    def _has_destination(self) -> bool:
        agent = getattr(getattr(self.engine, "nav", None), "agent", None)
        return bool(getattr(agent, "active", False) or getattr(self.engine, "nav_open", False))

    def _token(self) -> str:
        cfg = getattr(self.engine, "cfg", None)
        if cfg is None:
            return ""
        return str(cfg.get("MAPBOX_ACCESS_TOKEN") or "")

    def _position(self) -> tuple[float, float, float]:
        if self._fix:
            return float(self._fix["lat"]), float(self._fix["lon"]), float(self._fix.get("heading") or 0.0)
        vehicle = self.engine.vehicle
        return (float(getattr(vehicle, "lat", 0.0) or 0.0), float(getattr(vehicle, "lon", 0.0) or 0.0),
                float(getattr(vehicle, "heading", 0.0) or 0.0))

    def _ensure(self) -> bool:
        if self._map:
            self._place_car()
            self._aim()
            return True
        lib = load_library()
        if lib is None:
            if not self._warned:
                self._warned = True
                log.info("live map unavailable; the panel keeps the still image")
            return False
        self._lib = lib
        lat, lon, _heading = self._position()
        cache_dir = Path.home() / ".cache" / "nova-cabin" / "maplibre"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / "cache.db"
        self._map = lib.nova_map_create(lat, lon, self._token().encode(), str(cache).encode(), 1024, 600)
        if not self._map:
            log.warning("live map failed to start")
            return False
        why = ctypes.create_string_buffer(256)
        if lib.nova_map_failed(self._map, why, 256) and why.value:
            log.warning("live map: %s", why.value.decode(errors="replace"))
        self._place_car()
        self._aim()
        return True

    def _place_car(self) -> None:
        if not self._map or not self._lib:
            return
        lat, lon, heading = self._position()
        self._lib.nova_map_set_car(self._map, lat, lon, heading)

    def _fn(self, name: str):
        if self._lib is None:
            return None
        try:
            return getattr(self._lib, name)
        except AttributeError:
            return None

    def _aim(self) -> None:
        if self._preview and not self._shown:
            self._frame_preview()
        else:
            self._push_route()

    def _line(self) -> list:
        agent = getattr(getattr(self.engine, "nav", None), "agent", None)
        route = getattr(agent, "route", None) if getattr(agent, "active", False) else None
        points = list(getattr(route, "geometry", None) or [])
        if len(points) >= 2:
            return points
        if self._nav_route:
            return list(self._nav_route)
        if not self._follow_only:
            return list(self._preview_route)
        return []

    def _push_route(self) -> None:
        if not self._map or not self._lib:
            return
        points = self._line()
        line = route_geojson(points, congestion=self._congestion if self._congestion else None)
        self._lib.nova_map_set_route(self._map, line.encode())
        self._prefetch(route_geojson(points) if self._congestion else line)
        stops_fn = self._fn("nova_map_set_stops")
        if stops_fn is not None:
            stops_fn(self._map, stops_geojson(self._stops).encode())
        results_fn = self._fn("nova_map_set_results")
        if results_fn is not None:
            results_fn(self._map, results_geojson(self._results).encode())
        man_fn = self._fn("nova_map_set_maneuver")
        if man_fn is not None:
            man_fn(self._map, maneuver_geojson(self._maneuver[0], self._maneuver[1]).encode())
        pins = self._fn("nova_map_set_pins")
        shown = [] if self._follow_only else list(self._pins)
        end = _latlon(points[-1]) if len(points) >= 2 else None
        if end is not None and not any(len(p) > 2 and p[2] == "dest" for p in shown):
            shown.append((end[0], end[1], "dest"))                    # the destination is always marked
        if pins is not None:
            pins(self._map, pins_geojson(shown).encode())
        key = (round(end[0], 4), round(end[1], 4)) if end is not None else None
        if key is not None and key != self._overviewed:              # a new destination, not a reroute
            self._overviewed = key
            self._overview(points)
            return
        if time.monotonic() < self._overview_until:
            return                                                    # the trip overview is still on screen
        if self._camera_mode == "overview" and len(points) >= 2:
            self.set_camera_mode("overview")
            return
        self._follow(400.0)

    def _follow(self, ease_ms: float) -> None:
        if self._map and self._lib:
            up = 1 if (len(self._line()) >= 2 and self._heading_up()) else 0
            cfg = getattr(self.engine, "cfg", None)
            use_3d = self._has_destination() and self._camera_mode == "follow_3d" and (
                cfg is None or not hasattr(cfg, "flag") or cfg.flag("MAP_3D", True)
            )
            base_zoom = 17.5 if use_3d else 16.0
            zoom = max(4.0, min(20.0, base_zoom + self._zoom_offset))
            if use_3d:
                self._lib.nova_map_follow(self._map, 1, up, zoom, 45.0, 180.0, ease_ms)
            else:
                self._lib.nova_map_follow(self._map, 1, up, zoom, 0.0, 0.0, ease_ms)

    def _cancel_overview(self) -> None:
        self._overview_gen += 1
        self._overview_until = 0.0
        timer, self._overview_timer = self._overview_timer, None
        if timer is not None:
            timer.cancel()

    def _emit_nav_patch(self, **fields) -> None:
        self.engine.emit("nav", {"_patch": True, **fields})

    def _overview_points(self) -> list[tuple[float, float]]:
        pts = [p for p in (_latlon(x) for x in self._line()) if p is not None]
        for item in self._stops:
            p = _latlon(item)
            if p is not None:
                pts.append(p)
        for pin in self._pins:
            p = _latlon(pin)
            if p is not None:
                pts.append(p)
        return pts

    def _schedule_overview_return(self, hold_s: float, *, reset_mode: bool = False) -> None:
        gen = self._overview_gen
        wait = (OVERVIEW_EASE_MS / 1000.0) + max(0.0, float(hold_s))
        self._overview_until = time.monotonic() + wait

        def done() -> None:
            if gen == self._overview_gen and self._map:
                self._overview_until = 0.0
                self._overview_timer = None
                if reset_mode:
                    self._camera_mode = "follow_3d"
                self._follow(FOLLOW_EASE_MS)
                if reset_mode:
                    self._emit_nav_patch(camera_mode="follow_3d")

        timer = threading.Timer(wait, done)
        timer.daemon = True
        self._overview_timer = timer
        timer.start()

    def _overview(self, points) -> None:
        """A new trip: zoom out to the car and the destination, hold, then glide down onto the car."""
        fit = self._fn("nova_map_fit")
        here = self._position()[:2]
        box = frame_bounds([here] + [p for p in (_latlon(x) for x in points) if p is not None])
        if fit is None or box is None:
            self._follow(400.0)
            return
        self._cancel_overview()
        self._lib.nova_map_follow(self._map, 0, 0, 16.0, 0.0, 0.0, 0.0)
        fit(self._map, box[0], box[1], box[2], box[3], 72.0, OVERVIEW_EASE_MS)
        self._schedule_overview_return(OVERVIEW_HOLD_S, reset_mode=False)

    def trigger_overview(self, hold_s: float = OVERVIEW_BUTTON_HOLD_S) -> bool:
        """Zoom out to top-level route + destination view for ``hold_s`` seconds, then return to puck follow."""
        if not self._map or not self._lib:
            return False
        fit = self._fn("nova_map_fit")
        here = self._position()[:2]
        pts = self._overview_points()
        box = frame_bounds([here] + pts) if pts else None
        if fit is None or box is None:
            return False
        self._cancel_overview()
        self._dragging = False
        self._camera_mode = "overview"
        self._lib.nova_map_follow(self._map, 0, 0, 16.0, 0.0, 0.0, 0.0)
        fit(self._map, box[0], box[1], box[2], box[3], 72.0, OVERVIEW_EASE_MS)
        self._emit_nav_patch(camera_mode="overview")
        self._schedule_overview_return(hold_s, reset_mode=True)
        return True

    def bearing(self) -> float:
        fn = self._fn("nova_map_bearing")
        if fn is not None and self._map:
            try:
                return float(fn(self._map))
            except Exception:  # noqa: BLE001
                return 0.0
        return 0.0

    def zoom_by(self, delta: float, ax: float | None = None, ay: float | None = None) -> float:
        """Zoom the map smoothly by ``delta`` zoom levels (mouse wheel or +/- buttons)."""
        step = max(-2.0, min(2.0, float(delta)))
        if abs(step) < 1e-4:
            return self._zoom_offset
        self._zoom_offset = max(MIN_ZOOM_OFFSET, min(MAX_ZOOM_OFFSET, self._zoom_offset + step))
        if time.monotonic() < self._overview_until:
            self._cancel_overview()
            self._camera_mode = "follow_3d"
        if self._map and self._lib:
            following = not self._preview and not self._dragging and self._camera_mode != "overview"
            follow_zoom = self._fn("nova_map_follow_zoom")
            scale_by = self._fn("nova_map_scale_by")
            if following:
                if follow_zoom is not None:
                    follow_zoom(self._map, step)
                else:
                    self._follow(200.0)
            else:
                if scale_by is not None:
                    x = 512.0 if ax is None else float(ax)
                    y = 300.0 if ay is None else float(ay)
                    scale_by(self._map, 2.0 ** step, x, y, 180.0)
                if not self._preview and follow_zoom is not None:
                    follow_zoom(self._map, step)
        return self._zoom_offset

    def calibrate_north(self) -> dict:
        """Calibrate camera bearing to North-up (0 degrees) and center on the car."""
        self._cancel_overview()
        self.hold(False)
        self._north_up_override = True
        self._camera_mode = "follow_3d"
        if self._map and self._lib:
            if self._preview and not self._shown:
                ease = self._fn("nova_map_ease_camera")
                if ease is not None:
                    ease(self._map, math.nan, math.nan, math.nan, 0.0, math.nan, -1.0, 450.0)
            else:
                self._follow(450.0)
        self._emit_nav_patch(north_up=True, bearing=0.0, camera_mode="follow_3d")
        return {"north_up": True, "bearing": 0.0}

    def drag(self, dx: float, dy: float) -> None:
        """Pan by map pixels; following pauses while the map is being looked around."""
        move = self._fn("nova_map_move_by")
        if move is not None and self._map:
            move(self._map, dx, dy)

    def hold(self, on: bool) -> None:
        self._dragging = bool(on)
        if on:
            self._cancel_overview()
        gesture = self._fn("nova_map_gesture")
        if gesture is not None and self._map:
            gesture(self._map, 1 if on else 0)

    def _prefetch(self, line_geojson: str) -> None:
        """Fetch the route's tiles while the network is idle; the drive then reads them from disk."""
        fn = self._fn("nova_map_prefetch")
        start = line_geojson.find('"geometry":')
        if fn is None or start < 0 or line_geojson == self._prefetched:
            return
        self._prefetched = line_geojson
        geometry = line_geojson[start + len('"geometry":'):line_geojson.rindex("}]}")]
        fn(self._map, geometry.encode(), PREFETCH_ZOOM[0], PREFETCH_ZOOM[1])

    def _frame_preview(self) -> None:
        if not self._map or not self._lib:
            return
        self._lib.nova_map_follow(self._map, 0, 0, 15.0, 0.0, 0.0, 0.0)
        self._lib.nova_map_set_route(self._map, route_geojson(self._preview_route).encode())
        pins = self._fn("nova_map_set_pins")
        if pins is not None:
            pins(self._map, pins_geojson(self._pins).encode())
        spots = [(float(pin[0]), float(pin[1])) for pin in self._pins if pin is not None and len(pin) >= 2]
        for point in self._preview_route:
            lat = getattr(point, "lat", None)
            lon = getattr(point, "lon", None)
            if lat is None:
                if point is None or len(point) < 2:
                    continue
                lat, lon = point[0], point[1]
            spots.append((float(lat), float(lon)))
        box = frame_bounds(spots)
        fit = self._fn("nova_map_fit")
        camera = self._fn("nova_map_camera")
        if box is not None and fit is not None:
            fit(self._map, box[0], box[1], box[2], box[3], 48.0, 400.0)
        elif camera is not None:
            if spots:
                lat = sum(p[0] for p in spots) / len(spots)
                lon = sum(p[1] for p in spots) / len(spots)
            else:
                lat, lon, _heading = self._position()
            camera(self._map, lat, lon, 15.0 if spots else 14.0, 400.0)

    def _apply_pace(self) -> None:
        live = self._rendering()
        if self._map and self._lib:
            # Hot: keep the map on screen, just redraw it slowly. Hiding it made the panel blink.
            self._lib.nova_map_set_period(self._map, (HOT_PERIOD_MS if self._hot() else 33) if live else 0)
        if live != self._live:
            self._live = live
            self.engine.emit("map_live", live)


class NovaMapProvider(QQuickImageProvider):
    """`image://novamap/frame`. Each request copies the newest worker frame."""

    def __init__(self) -> None:
        global _provider
        super().__init__(QQuickImageProvider.ImageType.Image)
        self.session = _session
        self._blank = QImage(2, 2, QImage.Format.Format_ARGB32)
        self._blank.fill(0)
        self._last = None
        _provider = self

    def current(self) -> QImage:
        """The newest frame, or the previous one when the worker has nothing new."""
        frame = self.session.pull() if self.session is not None else None
        if frame is None:
            return self._last if self._last is not None else self._blank
        w, h, stride, data = frame
        img = QImage(data, w, h, stride, QImage.Format.Format_RGB32).copy()
        self._last = img
        return img

    def requestImage(self, _id: str, size: QSize, requested: QSize) -> QImage:
        img = self.current()
        if size is not None:
            size.setWidth(img.width())
            size.setHeight(img.height())
        return img


class MapFrameItem(QQuickPaintedItem):
    """Paints the map in place. A changing image:// URL was clearing the picture every frame."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setOpaquePainting(True)
        self.setAntialiasing(False)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)
        self._timer.start()
        self._scale = 1.0
        self._img_x = 0.0
        self._img_y = 0.0
        self._last = None
        self._release = QTimer(self)
        self._release.setSingleShot(True)
        self._release.setInterval(int(DRAG_HOLD_S * 1000))
        self._release.timeout.connect(lambda: _session is not None and _session.hold(False))
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    def wheelEvent(self, event) -> None:
        if _session is None:
            event.ignore()
            return
        dy = event.angleDelta().y()
        if not dy:
            dy = event.pixelDelta().y()
        if not dy:
            event.ignore()
            return
        steps = max(-1.5, min(1.5, (dy / 120.0) * 0.65))
        pos = event.position()
        k = 1.0 / self._scale if self._scale > 0 else 1.0
        ax = (pos.x() - self._img_x) * k
        ay = (pos.y() - self._img_y) * k
        _session.zoom_by(steps, ax=ax, ay=ay)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if _session is None:
            event.ignore()
            return
        self._release.stop()
        self._last = event.position()
        _session.hold(True)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._last is None or _session is None:
            return
        p = event.position()
        k = 1.0 / self._scale if self._scale > 0 else 1.0        # item pixels to map pixels
        _session.drag((p.x() - self._last.x()) * k, (p.y() - self._last.y()) * k)
        self._last = p
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._last = None
        self._release.start()                                    # look around, then back to the car
        event.accept()

    def paint(self, painter: QPainter) -> None:
        if _provider is None or not self.isVisible():
            return
        img = _provider.current()
        target = self.boundingRect()
        if img.width() < 8 or target.width() <= 0 or target.height() <= 0:
            return
        scale = max(target.width() / img.width(), target.height() / img.height())
        self._scale = scale
        dw, dh = img.width() * scale, img.height() * scale
        x = target.x() + (target.width() - dw) / 2
        y = target.y() + (target.height() - dh) / 2
        self._img_x = x
        self._img_y = y
        painter.setClipRect(target)
        painter.drawImage(QRectF(x, y, dw, dh), img)


qmlRegisterType(MapFrameItem, "NovaMap", 1, 0, "MapFrame")
