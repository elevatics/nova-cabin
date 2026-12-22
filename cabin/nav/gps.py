"""Live position for the car: a real receiver when there is a fix, the simulator otherwise.

``GpsFeed`` wraps ``driveos.nav.gps.open_source`` and writes the fix into the shared ``Vehicle``.
``GPS_SOURCE`` is ``auto`` (gpsd, then the serial receiver only when gpsd is not running, then the simulator), ``gpsd``,
``serial:/dev/ttyUSB0@9600``, ``replay:<file>`` or ``sim``. Without a fix for ``GPS_FIX_TIMEOUT_S`` the
vehicle returns to its simulated home position and the ``gps`` event carries a visible badge; the real
sources keep being retried. The driver can turn the real receiver off (``set_enabled``); the choice is stored
next to the last fix and the vehicle then stays on its simulated home position.
"""
from __future__ import annotations

import asyncio
import json
import logging
import ssl
import statistics
import time
from collections import deque
from collections.abc import Callable

from driveos.config import LocationConfig
from driveos.domain.models import GeoPoint
from driveos.nav.geo import haversine
from driveos.nav.gps import GearInference, GpsFix, bearing, open_source

from ..peripherals.client import PeripheralClient, PeripheralConfig

log = logging.getLogger("nav.gps")


def _fix_from_remote_payload(payload: dict) -> GpsFix | None:
    if not isinstance(payload, dict) or not payload.get("fix_ok"):
        return None
    lat, lon = payload.get("lat"), payload.get("lon")
    if lat is None or lon is None:
        return None
    speed_kmh = payload.get("speed_kmh")
    speed_mps = (float(speed_kmh) / 3.6) if speed_kmh is not None else None
    hdg = payload.get("heading_deg")
    return GpsFix(
        lat=float(lat),
        lon=float(lon),
        speed_mps=speed_mps,
        track=float(hdg) if hdg is not None else None,
        accuracy_m=payload.get("accuracy_m"),
        satellites=payload.get("satellites"),
    )


async def remote_gps_stream(
    client: PeripheralClient,
    *,
    poll_s: float = 1.0,
    initial_backoff_s: float = 1.0,
    max_backoff_s: float = 5.0,
    ping_interval: float = 20.0,
    ping_timeout: float = 20.0,
    ws_connect: Callable[..., object] | None = None,
    sleep: Callable[[float], object] = asyncio.sleep,
):
    """Hold a persistent ``/ws/gps`` connection open with backoff and ``/api/gps`` fallback."""
    backoff = max(0.05, float(initial_backoff_s))
    ws_uri = client.ws_url("/ws/gps")
    ssl_ctx = ssl.create_default_context(cafile=client.tls_ca) if (ws_uri.startswith("wss://") and client.tls_ca) else None

    while True:
        disconnected_after_open = False
        try:
            connect_fn = ws_connect
            if connect_fn is None:
                import websockets

                connect_fn = websockets.connect
            hdr = client.auth_headers()
            ws_kw: dict[str, object] = {
                "open_timeout": 5.0,
                "ping_interval": ping_interval,
                "ping_timeout": ping_timeout,
            }
            if ssl_ctx is not None:
                ws_kw["ssl"] = ssl_ctx
            try:
                conn_ctx = connect_fn(ws_uri, additional_headers=hdr, **ws_kw)
            except TypeError:
                conn_ctx = connect_fn(ws_uri, extra_headers=hdr, **ws_kw)
            async with conn_ctx as ws:  # type: ignore[union-attr]
                backoff = max(0.05, float(initial_backoff_s))
                frames = aiter(ws)
                while True:
                    try:
                        raw = await asyncio.wait_for(anext(frames), timeout=5.0)
                    except StopAsyncIteration:
                        break
                    disconnected_after_open = True
                    try:
                        payload = json.loads(raw)
                    except ValueError:
                        continue
                    fix = _fix_from_remote_payload(payload)
                    if fix is not None:
                        yield fix
                disconnected_after_open = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("remote GPS websocket %s (%s)", "disconnected" if disconnected_after_open else "unavailable", exc)

        # If WS couldn't open (e.g. non-WS proxy/transport), try HTTP /api/gps before backoff sleep.
        http_ok = False
        try:
            payload = await asyncio.wait_for(client.get_gps(), timeout=3.0)
            http_ok = True
            fix = _fix_from_remote_payload(payload)
            if fix is not None:
                yield fix
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("remote GPS /api/gps fallback failed: %s", exc)

        delay = poll_s if http_ok else backoff
        if not http_ok:
            backoff = min(float(max_backoff_s), backoff * 2.0)
        if delay > 0:
            await sleep(delay)  # type: ignore[misc]

BADGES = {"fix": "Live GPS", "no_fix": "Searching for GPS", "sim": "Simulated position",
          "last": "Last known position", "off": "GPS off - simulated position"}
EMIT_INTERVAL_S = 0.5
WATCH_TICK_S = 0.25
MOVE_EPS_DEG = 1e-6
HEADING_EPS_DEG = 1.0
MIN_HEADING_SPEED_MPS = 1.0
MIN_HEADING_MOVE_M = 5.0
RETRY_PAUSE_S = 5.0
SAVE_INTERVAL_S = 30.0
KMH = 1 / 3.6
STILL_WINDOW = 5
STILL_RUN = 3
NOISY_RUN = 5
HOLD_MIN_M = 15.0
HOLD_BUFFER = 30
HOLD_SETTLE = 10


class StillFilter:
    """Tells a parked car from a moving one on noisy fixes, and holds the parked position steady.

    A receiver between tall walls reports speed spikes and positions that wander tens of metres at a standstill.
    The filter starts stationary, since a parked car is the default. Whenever the median speed of the last few fixes
    is under ``still_kmh`` (or the receiver's own speed error, ``eps`` in m/s, exceeds the speed, when the fix carries
    it) the reported speed is 0. It leaves the stationary state only after ``STILL_RUN`` fixes in a row above
    ``move_kmh``, or ``NOISY_RUN`` when the fix accuracy is worse than ``noisy_m``, and returns to it after
    ``STILL_RUN`` fixes in a row below the still threshold. Leaving also needs the median of the last
    ``STILL_RUN`` positions to be more than ``max(HOLD_MIN_M, 2 * accuracy)`` from the hold. While stationary the position is the median of the fixes
    since stopping: refined freely for the first ``HOLD_SETTLE`` fixes, then moved only when that median drifts
    further than ``max(HOLD_MIN_M, 2 * accuracy)``. A fix without a speed is skipped for speed: it holds the position
    when the filter has seen speeds and is stationary, and otherwise passes through.
    """

    def __init__(self, still_kmh: float = 3.0, move_kmh: float = 6.0, noisy_m: float = 15.0) -> None:
        self.still_mps = still_kmh * KMH
        self.move_mps = max(move_kmh, still_kmh) * KMH
        self.noisy_m = noisy_m
        self.reset()

    def reset(self) -> None:
        self.stationary = True
        self._speeds: deque[float] = deque(maxlen=STILL_WINDOW)
        self._points: deque[tuple[float, float]] = deque(maxlen=HOLD_BUFFER)
        self._held: tuple[float, float] | None = None
        self._stopped_fixes = 0
        self._below = self._above = 0
        self._seen_speed = False
        self._recent: deque[tuple[float, float]] = deque(maxlen=STILL_RUN)

    def _displaced(self, fix: GpsFix) -> bool:
        """The median of the last few positions is clear of the hold by more than the position noise."""
        if self._held is None or len(self._recent) < STILL_RUN:
            return False
        mid = (statistics.median(p[0] for p in self._recent), statistics.median(p[1] for p in self._recent))
        limit = max(HOLD_MIN_M, 2.0 * (fix.accuracy_m or 0.0))
        return haversine(GeoPoint(lat=self._held[0], lon=self._held[1]), GeoPoint(lat=mid[0], lon=mid[1])) > limit

    def _hold(self, fix: GpsFix) -> tuple[float, float]:
        self._points.append((fix.lat, fix.lon))
        centre = (statistics.median(p[0] for p in self._points), statistics.median(p[1] for p in self._points))
        limit = max(HOLD_MIN_M, 2.0 * (fix.accuracy_m or 0.0))
        self._stopped_fixes += 1
        if (self._held is None or self._stopped_fixes <= HOLD_SETTLE
                or haversine(GeoPoint(lat=self._held[0], lon=self._held[1]),
                             GeoPoint(lat=centre[0], lon=centre[1])) > limit):
            self._held = centre
        return self._held

    def update(self, fix: GpsFix) -> tuple[float, float, float]:
        """Filtered (lat, lon, speed_mps) for one fix."""
        if fix.speed_mps is None:
            if self.stationary and self._seen_speed:
                lat, lon = self._hold(fix)
                return lat, lon, 0.0
            return fix.lat, fix.lon, 0.0
        self._seen_speed = True
        speed = max(float(fix.speed_mps), 0.0)
        eps = getattr(fix, "eps", None)
        noisy = eps is not None and eps > speed
        self._speeds.append(speed)
        self._recent.append((fix.lat, fix.lon))
        median = statistics.median(self._speeds)
        below = noisy or median < self.still_mps
        weak = fix.accuracy_m is not None and fix.accuracy_m > self.noisy_m
        above = speed > self.move_mps and not noisy
        self._below = self._below + 1 if below else 0
        self._above = self._above + 1 if above else 0
        if (self.stationary and self._above >= (NOISY_RUN if weak else STILL_RUN)
                and self._displaced(fix)):
            self.stationary, self._held = False, None
            self._points.clear()
        elif not self.stationary and self._below >= STILL_RUN:
            self.stationary, self._held, self._stopped_fixes = True, None, 0
            self._points = deque(list(self._points)[-STILL_WINDOW + 1:], maxlen=HOLD_BUFFER)
        if self.stationary:
            lat, lon = self._hold(fix)
            return lat, lon, 0.0
        self._points.append((fix.lat, fix.lon))
        return fix.lat, fix.lon, 0.0 if below else median


def _last_fix_path():
    from cabin.wallet import data_dir
    return data_dir() / "last_fix.json"


def _load_last_fix(path) -> tuple[float, float] | None:
    """The last real position this device had, so a cold start without sky view stays in town."""
    try:
        d = json.loads(path.read_text())
        lat, lon = float(d["lat"]), float(d["lon"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


def _save_last_fix(path, lat: float, lon: float) -> None:
    try:
        path.write_text(json.dumps({"lat": round(lat, 6), "lon": round(lon, 6)}))
    except OSError:
        log.debug("last fix not saved")


def _pref_path():
    from cabin.wallet import data_dir
    return data_dir() / "gps_pref.json"


def _load_enabled(path) -> bool:
    try:
        return bool(json.loads(path.read_text())["enabled"])
    except (OSError, ValueError, KeyError, TypeError):
        return True


def _save_enabled(path, enabled: bool) -> None:
    try:
        path.write_text(json.dumps({"enabled": bool(enabled)}))
    except OSError:
        log.debug("GPS preference not saved")


class GpsFeed:
    def __init__(self, cfg, vehicle, emit: Callable[[str, object], None], *, spec: str | None = None,
                 opener=open_source, clock: Callable[[], float] = time.monotonic, sleep=asyncio.sleep,
                 peripheral_client: PeripheralClient | None = None) -> None:
        self.vehicle = vehicle
        self.emit = emit
        self.spec = (spec if spec is not None else cfg.get("GPS_SOURCE", "auto")).strip() or "auto"
        self.timeout_s = cfg.num("GPS_FIX_TIMEOUT_S", 30.0)
        self.max_accuracy_m = cfg.num("GPS_MAX_ACCURACY_M", LocationConfig().max_accuracy_m)
        device = cfg.get("GPS_SERIAL_DEVICE", "/dev/ttyUSB0")
        baud = int(cfg.num("GPS_BAUD", 9600))
        pcfg = PeripheralConfig.from_settings(cfg)
        self._peripheral = peripheral_client or (PeripheralClient.from_settings(cfg) if pcfg.use_remote_gps() else None)
        if self.spec.lower() != "sim" and self._peripheral is not None:
            self._candidates = ["peripheral"]
        else:
            self._candidates = (["gpsd", f"serial:{device}@{baud}"] if self.spec.lower() == "auto"
                                else [self.spec])
        self._open, self._clock, self._sleep = opener, clock, sleep
        self._home = (vehicle.lat, vehicle.lon)
        self._home_place = getattr(vehicle, "place", "")
        self._sim_home, self._sim_place = self._home, self._home_place
        self._pref = _pref_path()
        self.enabled = self.spec.lower() == "sim" or _load_enabled(self._pref)
        self._fallback = "sim"
        self._last_saved = -1e9
        self._store = _last_fix_path()
        saved = _load_last_fix(self._store) if self.spec.lower() != "sim" else None
        if saved is not None:
            self._home, self._home_place, self._fallback = saved, "", "last"
            if self.enabled:
                vehicle.lat, vehicle.lon = saved
                vehicle.place = ""
        self._gear = GearInference()
        self._still = StillFilter(cfg.num("GPS_STILL_KMH", 3.0), cfg.num("GPS_MOVE_KMH", 6.0),
                                cfg.num("GPS_NOISY_M", 15.0))
        self._tasks: list[asyncio.Task] = []
        self._cons: asyncio.Task | None = None
        self._t0 = 0.0
        self._cand_t0 = 0.0
        self._last_fix: float | None = None
        self._last_emit = -1e9
        self._prev: GeoPoint | None = None
        self.source = "none"
        self._cand_label = ""
        self._dirty = False
        self._pub: tuple | None = None
        self._park_samples = deque(maxlen=32)
        self._published_motion = None
        self._last_obj: GpsFix | None = None
        self.gear = "P"
        self._cur_spec = ""
        self._noted: set[str] = set()

    @property
    def comfort_park(self) -> bool:
        """Simulated seats and mirrors only. Never authorize a door from filtered speed."""
        samples = self._park_samples
        if (self.vehicle.fix_state != "fix" or self.gear != "P" or not self._still.stationary
                or len(samples) < 5 or not 0 <= self._clock() - samples[-1][0] <= min(3, self.timeout_s)
                or samples[-1][0] - samples[0][0] < self._gear.park_s):
            return False
        speeds = [speed for _, speed, _ in samples]
        return (speeds[-1] < self._gear.park_mps and statistics.median(speeds) < 0.35
                and sum(speed >= self._gear.park_mps for speed in speeds) <= 1
                and haversine(samples[0][2], samples[-1][2]) <= 3)

    def _calibrate_park(self, fix, now):
        """Bounded stationary window for simulated comfort controls only."""
        samples = self._park_samples
        if samples and now - samples[-1][0] > 3:
            samples.clear()
        if fix.speed_mps is None or not 0 <= fix.speed_mps < 1.5:
            samples.clear()
            return
        while samples and now - samples[0][0] > 9:
            samples.popleft()
        if samples and now - samples[-1][0] < 0.4:
            if fix.speed_mps >= self._gear.park_mps:
                samples.clear()
            return
        if not samples or now > samples[-1][0]:
            samples.append((now, fix.speed_mps, fix.point))

    @property
    def confirms_standstill(self) -> bool:
        """A filtered display speed of zero alone cannot authorize simulator door changes."""
        if self.vehicle.fix_state == "sim":
            return self.spec.lower() == "sim" or not self.enabled
        if self._last_fix is None or self._last_obj is None or self.vehicle.fix_state != "fix":
            return False
        return (0 <= self._clock() - self._last_fix <= min(3, self.timeout_s)
                and self._last_obj.speed_mps == 0 and self._still.stationary)

    def _note(self, key: str, msg: str, *args) -> None:
        """Log a line once per feed run, not once per retry cycle."""
        if key not in self._noted:
            self._noted.add(key)
            log.info(msg, *args)

    @property
    def _auto(self) -> bool:
        return self.spec.lower() == "auto"

    # ── lifecycle ──
    def start(self) -> None:
        self._t0 = self._cand_t0 = self._clock()
        if self.spec.lower() == "sim":
            self._set_state("sim")
            return
        if not self.enabled:
            self._to_off()
            return
        self._set_state("no_fix")
        self._tasks = [asyncio.ensure_future(self._run()), asyncio.ensure_future(self._watch())]

    async def set_enabled(self, on: bool) -> None:
        """Turn the real receiver on or off. Off cancels every source and parks the car on the simulated position."""
        on = bool(on)
        if self.spec.lower() == "sim":
            return
        changed = on != self.enabled
        self.enabled = on
        if changed:
            _save_enabled(self._pref, on)
        await self.stop()
        if not on:
            self._to_off()
            return
        self._park_samples.clear()
        self._last_fix = None
        self._prev = None
        self._still.reset()
        self._noted.clear()
        self.start()

    async def stop(self) -> None:
        tasks, self._tasks = self._tasks, []
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ── source loop ──
    async def _run(self) -> None:
        while True:
            for spec in self._candidates:
                self._cand_t0 = self._clock()
                self._cur_spec = spec
                self._cons = asyncio.ensure_future(self._consume(spec))
                try:
                    await asyncio.wait({self._cons})
                finally:
                    self._cons.cancel()
                err = None if self._cons.cancelled() else self._cons.exception()
                if err:
                    self._note(f"err:{spec}:{err}", "GPS source %s: %s", spec, err)
                elif self._auto and spec == "gpsd":
                    break            # gpsd is running and owns the receiver; the serial port stays closed to us
            self._cur_spec = ""
            await self._sleep(RETRY_PAUSE_S)

    async def _consume(self, spec: str) -> None:
        if spec == "peripheral" and self._peripheral is not None:
            self._cand_label = "Pi Peripheral GPS"
            async for r in remote_gps_stream(self._peripheral):
                self._note("use:peripheral", "GPS source in use: %s", self._cand_label)
                self._on_fix(r)
            return
        label, stream = await self._open(spec)
        if self._auto and spec == "gpsd":
            self._note("wait:gpsd", "GPS: gpsd is running, waiting for a fix from it")
        try:
            async for r in stream:
                if isinstance(r, GpsFix):
                    self._cand_label = label if isinstance(label, str) else (label or {}).get("label", spec)
                    self._note(f"use:{self._cand_label}", "GPS source in use: %s", self._cand_label)
                    self._on_fix(r)
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose:
                await aclose()

    async def _watch(self) -> None:
        while True:
            await self._sleep(WATCH_TICK_S)
            try:
                self._tick()
            except Exception:
                log.exception("GPS watchdog tick failed")

    def _tick(self) -> None:
        now = self._clock()
        ref = max(self._last_fix if self._last_fix is not None else self._t0, self._t0)
        if now - ref > self.timeout_s and self.vehicle.fix_state not in ("sim", "last"):
            self._to_sim()
        holding = (self._auto and self._cur_spec == "gpsd") or self._cur_spec == "peripheral"
        if self._cons and not self._cons.done() and not holding and now - max(self._cand_t0, self._last_fix or 0.0) > self.timeout_s:
            self._cons.cancel()
        if self.vehicle.fix_state == "fix" and self._published_motion != self._motion_status():
            self._dirty = True
        if self._dirty and now - self._last_emit >= EMIT_INTERVAL_S:
            self._publish(now, self._last_obj)

    # ── state ──
    def _on_fix(self, fix: GpsFix) -> None:
        if fix.accuracy_m is not None and fix.accuracy_m > self.max_accuracy_m:
            self._park_samples.clear()
            return
        now = self._clock()
        self._calibrate_park(fix, now)
        self._last_fix = now
        v = self.vehicle
        lat, lon, speed = self._still.update(fix)
        here = GeoPoint(lat=lat, lon=lon)
        if fix.track is not None and speed >= MIN_HEADING_SPEED_MPS:
            v.heading = fix.track % 360
            self._prev = here
        elif self._prev is None:
            self._prev = here
        elif haversine(self._prev, here) >= MIN_HEADING_MOVE_M:
            v.heading = bearing(self._prev, here) % 360
            self._prev = here
        v.lat, v.lon, v.speed_mps = lat, lon, speed
        self.gear = self._gear.update(speed, now)
        self.source = self._cand_label or self.source
        self._last_obj = fix
        entering = v.fix_state != "fix"
        v.fix_state = "fix"
        if entering:
            self._publish(now, fix)
        elif self._differs() or self._published_motion != self._motion_status():
            self._dirty = True
            if now - self._last_emit >= EMIT_INTERVAL_S:
                self._publish(now, fix)

    def _to_sim(self) -> None:
        v = self.vehicle
        if self._last_fix is not None:          # had a real fix this run: stay put, never jump away
            v.speed_mps = 0.0
            self._prev = None
            self._set_state("last")
            return
        v.lat, v.lon = self._home
        if self._home_place:
            v.place = self._home_place
        v.speed_mps = 0.0
        self._prev = None
        self._still.reset()
        self._set_state(self._fallback)

    def _to_off(self) -> None:
        v = self.vehicle
        v.lat, v.lon = self._sim_home
        if self._sim_place:
            v.place = self._sim_place
        v.speed_mps = 0.0
        self._prev = None
        self._still.reset()
        self._set_state("sim")

    def _set_state(self, state: str) -> None:
        self.vehicle.fix_state = state
        self._publish(self._clock())

    def _motion_status(self):
        return self.gear, self.confirms_standstill, self.comfort_park

    def _differs(self) -> bool:
        v = self.vehicle
        if self._pub is None:
            return True
        lat, lon, hdg = self._pub
        dh = abs((v.heading - hdg + 180) % 360 - 180)
        return abs(v.lat - lat) > MOVE_EPS_DEG or abs(v.lon - lon) > MOVE_EPS_DEG or dh > HEADING_EPS_DEG

    def _publish(self, now: float, fix: GpsFix | None = None) -> None:
        v = self.vehicle
        self._published_motion = self._motion_status()
        self._last_emit = now
        self._dirty = False
        self._pub = (v.lat, v.lon, v.heading)
        if fix is not None and v.fix_state == "fix" and now - self._last_saved >= SAVE_INTERVAL_S:
            self._last_saved = now
            _save_last_fix(self._store, v.lat, v.lon)
        self.emit("gps", {
            "fix_state": v.fix_state, "enabled": self.enabled,
            "badge": BADGES["off"] if not self.enabled else BADGES[v.fix_state], "lat": v.lat, "lon": v.lon,
            "heading": v.heading, "speed_mps": v.speed_mps, "stationary": self._still.stationary, "gear": self.gear, "source": self.source,
            "accuracy_m": fix.accuracy_m if fix else None, "satellites": fix.satellites if fix else None})
        self.emit("vehicle", v.snapshot())
