"""COVESA VSS vehicle signals, deterministic interlocks, optional KUKSA adapter, and plugin wiring."""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Protocol

from .guard.policy import UNKNOWN_SENTINEL
from .vehicle_domains import DOORS, PARK_ONLY, domain_snapshot
from .wallet import data_dir
from .vehicle_dispatch import VehicleDispatch, aperture, catalog_command, clarification, normalize, status_request, value_schema

log = logging.getLogger("vehicle.vss")

DEFAULT_VSS_SIGNALS: dict[str, Any] = {
    "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature": 22.0,
    "Vehicle.Cabin.HVAC.Station.Row1.Passenger.Temperature": 22.0,
    "Vehicle.Cabin.HVAC.Station.Row2.Driver.Temperature": 21.5,
    "Vehicle.Cabin.HVAC.IsAirConditioningActive": True,
    "Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed": 3,
    "Vehicle.Cabin.HVAC.IsFrontDefrosterActive": False,
    "Vehicle.Cabin.HVAC.IsRecirculationActive": False,
    "Vehicle.Cabin.HVAC.IsAutoModeActive": False,
    "Vehicle.Cabin.Seat.Row1.DriverSide.Heating": 0,
    "Vehicle.Cabin.Seat.Row1.PassengerSide.Heating": 0,
    "Vehicle.Cabin.Sunroof.Position": 0,
    "Vehicle.Cabin.Door.Row1.DriverSide.Window.Position": 0,
    "Vehicle.Cabin.Door.Row1.PassengerSide.Window.Position": 0,
    "Vehicle.Body.Lights.Beam.Low.IsOn": True,
    "Vehicle.Body.Lights.Hazard.IsSignaling": False,
    "Vehicle.Cabin.Infotainment.Media.PlaybackState": "stopped",
    "Vehicle.Cabin.Infotainment.Media.Volume": 40,
    "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current": 82.0,
    "Vehicle.Powertrain.TractionBattery.Range": 409.0,
    "Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure": 34.0,
    "Vehicle.Chassis.Axle.Row1.Wheel.Right.Tire.Pressure": 34.0,
    "Vehicle.Chassis.Axle.Row2.Wheel.Left.Tire.Pressure": 33.0,
    "Vehicle.Chassis.Axle.Row2.Wheel.Right.Tire.Pressure": 34.0,
    "Vehicle.OBD.DTCList": [],
    "Vehicle.Speed": 0.0,
}

FORBIDDEN_WRITE_PREFIXES = (
    "Vehicle.Powertrain.",
    "Vehicle.Chassis.Brake.",
    "Vehicle.Chassis.SteeringWheel.",
    "Vehicle.ADAS.",
)


class VssBackend(Protocol):
    def get(self, path: str) -> Any: ...
    def set(self, path: str, value: Any) -> None: ...
    def list_signals(self, prefix: str = "") -> dict[str, Any]: ...


class LocalVssBackend:
    """SQLite-backed COVESA VSS v4 signal tree."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (data_dir() / "vss_signals.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS signals (path TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
        )
        for k, v in DEFAULT_VSS_SIGNALS.items():
            self._db.execute(
                "INSERT OR IGNORE INTO signals(path, value_json) VALUES (?, ?)",
                (k, json.dumps(v)),
            )
        self._db.commit()

    def get(self, path: str) -> Any:
        row = self._db.execute("SELECT value_json FROM signals WHERE path = ?", (path,)).fetchone()
        return json.loads(row[0]) if row else UNKNOWN_SENTINEL

    def set(self, path: str, value: Any) -> None:
        if any(path.startswith(p) for p in FORBIDDEN_WRITE_PREFIXES):
            raise PermissionError(f"T5 forbidden VSS actuator path: {path}")
        self._db.execute(
            "INSERT INTO signals(path, value_json) VALUES (?, ?) "
            "ON CONFLICT(path) DO UPDATE SET value_json = excluded.value_json",
            (path, json.dumps(value)),
        )
        self._db.commit()

    def list_signals(self, prefix: str = "") -> dict[str, Any]:
        if prefix:
            rows = self._db.execute("SELECT path, value_json FROM signals WHERE path LIKE ?", (f"{prefix}%",)).fetchall()
        else:
            rows = self._db.execute("SELECT path, value_json FROM signals").fetchall()
        return {p: json.loads(v) for p, v in rows}

    def close(self) -> None:
        self._db.close()


class KuksaVssBackend:
    """Optional Eclipse KUKSA Databroker adapter with clean fallback to LocalVssBackend."""

    def __init__(self, endpoint: str, fallback: LocalVssBackend) -> None:
        self.endpoint = endpoint
        self.fallback = fallback
        self._host, _, raw_port = endpoint.partition(":")
        self._port = int(raw_port) if raw_port.isdigit() else 55555

    def _client(self):
        from kuksa_client.grpc import VSSClient  # type: ignore[import-not-found]
        return VSSClient(self._host, self._port)

    def get(self, path: str) -> Any:
        try:
            with self._client() as cli:
                vals = cli.get_current_values([path])
                dp = vals.get(path)
                if dp is not None and dp.value is not None:
                    self.fallback.set(path, dp.value) if not any(
                        path.startswith(p) for p in FORBIDDEN_WRITE_PREFIXES
                    ) else None
                    return dp.value
        except Exception as e:  # noqa: BLE001
            log.debug("kuksa get fallback for %s (%s)", path, type(e).__name__)
        return self.fallback.get(path)

    def set(self, path: str, value: Any) -> None:
        if any(path.startswith(p) for p in FORBIDDEN_WRITE_PREFIXES):
            raise PermissionError(f"T5 forbidden VSS actuator path: {path}")
        self.fallback.set(path, value)
        try:
            from kuksa_client.grpc import Datapoint  # type: ignore[import-not-found]
            with self._client() as cli:
                cli.set_target_values({path: Datapoint(value)})
        except Exception as e:  # noqa: BLE001
            log.debug("kuksa set fallback for %s (%s)", path, type(e).__name__)

    def list_signals(self, prefix: str = "") -> dict[str, Any]:
        return self.fallback.list_signals(prefix)


COMFORT = frozenset(("left_mirror", "right_mirror", "driver_recline", "passenger_recline",
                     "driver_position", "passenger_position"))


def playback_state(value):
    state = str(value).strip().lower()
    return {"play": "playing", "pause": "paused", "stop": "stopped"}.get(state, state)


def voice_controls(text):
    """Only complete, unambiguous simulator commands qualify for direct dispatch."""
    if request := aperture(text):
        return [request] if request[1] <= 100 else []
    s = re.sub(r"[,.!?]", " ", text.casefold())
    s = " ".join(s.split())
    s = re.sub(r"^(?:also |please |can you |could you |would you )+", "", s)
    s = re.sub(r" (?:as well|please|too)$", "", s)
    m = re.fullmatch(r"(?:turn|switch) (on|off) (?:the )?(rear wipers?|cabin lights?|interior lights?)", s)
    if m:
        return [("rear_wiper" if m[2].startswith("rear") else "cabin_lights", m[1] == "on")]
    m = re.fullmatch(r"(?:set|change|adjust) (?:the )?(driver|passenger)(?:'s)? (?:seat )?recline(?: angle)? to (\d{1,3})(?: degrees?|°)?", s)
    if m:
        return [(m[1] + "_recline", int(m[2]))]
    m = re.fullmatch(r"(fold|unfold|extend) (?:the )?(?:(?:both|boat) )?(?:(left|right) )?(?:side )?mirrors?", s)
    if m and (m[2] or s.endswith("mirrors")):
        return [(side + "_mirror", "folded" if m[1] == "fold" else "extended")
                for side in ([m[2]] if m[2] else ["left", "right"])]
    s = s.removeprefix("now ")
    # A single guarded signal write also clears the opposite side.
    pair = re.fullmatch(
        r"(?:turn|switch) (on|off) (?:the )?(left|right) (?:indicator|turn signal|blinker)"
        r" and (?:(?:turn|switch) )?(on|off) (?:the )?(left|right)(?: (?:indicator|turn signal|blinker))?", s)
    if pair and pair[1] != pair[3] and pair[2] != pair[4]:
        return [((pair[2] if pair[1] == "on" else pair[4]) + "_indicator", True)]
    m = re.fullmatch(r"(?:turn|switch) (on|off) (?:only )?(?:the )?(left|right) (?:indicator|turn signal|blinker)(?: only)?", s)
    if m:
        return [(m[2] + "_indicator", m[1] == "on")]
    m = re.fullmatch(r"(?:turn|switch) (on|off) (?:the )?(front |rear )?fog lights?", s)
    if m:
        return [((m[2] or "front ").strip() + "_fog_lights", m[1] == "on")]
    m = re.fullmatch(r"(pause|resume|stop|play)(?: (?:the )?(?:music|media|radio|playback|station|it))?", s)
    if m and s != "stop":
        return [("playback", playback_state("play" if m[1] == "resume" else m[1]))]
    m = re.fullmatch(r"(?:change|set|switch) (?:the )?playback (?:from (?:play|pause|playing|paused) )?to (play|pause|stop)", s)
    if m:
        return [("playback", playback_state(m[1]))]
    if s in ("turn on the station", "turn on the radio", "start playback", "resume playback"):
        return [("playback", "playing")]
    return []


class VssController:
    """Deterministic COVESA VSS state manager + cabin safety interlocks."""

    def __init__(self, engine, backend: VssBackend | None = None) -> None:
        self.engine = engine
        self.simulation: dict[str, Any] = {}
        self.panel_open = False
        self.preview_id = 0
        self.focus = {}
        self.activity = ""
        if backend is not None:
            self.backend = backend
        else:
            local = LocalVssBackend()
            cfg = getattr(engine, "cfg", None)
            url = (cfg.get("KUKSA_DATABROKER_URL", "") if cfg is not None else "").strip()
            self.backend = KuksaVssBackend(url, local) if url else local
        self.sync_from_vehicle()

    dispatch = None

    def focus_write(self, panel, action):
        for domain in panel["domains"]:
            for feature in domain["features"]:
                if action and feature["action"] == action and feature["value"] is not None:
                    value = feature["value"]
                    label = ("On" if value else "Off") if isinstance(value, bool) else str(value)
                    self.activity = panel["activity"] = f'{feature["name"]} · {label}{feature["unit"]}'
                    self.preview_id += 1
                    self.focus = {"preview": not self.panel_open or bool(self.focus.get("preview")),
                                  "previewId": self.preview_id, "focusAction": action,
                                  "focusDomain": domain["name"]}
                    self.panel_open = panel["open"] = True
                    return

    def publish(self, panel):
        if panel.get("open"):
            panel.update(self.focus)
        if self.dispatch is not None:
            self.dispatch.publish(panel)
        self.engine.emit("vehicle_panel", panel)

    def refresh_panel(self) -> None:
        if (self.panel_open or (self.dispatch and self.dispatch.subscribed)) and isinstance(self.backend, LocalVssBackend):
            self.publish(self.panel_snapshot(open=self.panel_open))

    def sync_from_vehicle(self) -> None:
        v = getattr(self.engine, "vehicle", None)
        if v is None:
            return
        # Refresh the local mirror in one transaction. Reading a panel must never
        # send actuator requests to a connected vehicle.
        local = self.backend.fallback if isinstance(self.backend, KuksaVssBackend) else self.backend
        if not isinstance(local, LocalVssBackend):
            return
        speed = v.speed_mps
        readings = {
            "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature": round((v.cabin_temp_f - 32) * 5 / 9, 1),
            "Vehicle.Cabin.Seat.Row1.DriverSide.Heating": int(v.seat_heat),
            "Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed": int(v.fan),
            "Vehicle.Cabin.HVAC.IsAirConditioningActive": bool(v.ac_on),
            "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current": round(v.battery_pct, 1),
            "Vehicle.Powertrain.TractionBattery.Range": round(v.range_mi * 1.60934, 1),
            "Vehicle.Speed": round(speed * 3.6, 1) if type(speed) in (float, int) and math.isfinite(speed) else UNKNOWN_SENTINEL,
        }
        with local._db:
            local._db.executemany(
                "INSERT INTO signals(path, value_json) VALUES (?, ?) "
                "ON CONFLICT(path) DO UPDATE SET value_json=excluded.value_json "
                "WHERE signals.value_json != excluded.value_json",
                [(key, json.dumps(value)) for key, value in readings.items()],
            )

    def _sync_to_vehicle(self) -> None:
        v = getattr(self.engine, "vehicle", None)
        if v is None:
            return
        drv_c = float(self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature"))
        v.cabin_temp_f = round(drv_c * 9.0 / 5.0 + 32.0, 1)
        v.seat_heat = int(self.backend.get("Vehicle.Cabin.Seat.Row1.DriverSide.Heating"))
        v.fan = int(self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed"))
        v.ac_on = bool(self.backend.get("Vehicle.Cabin.HVAC.IsAirConditioningActive"))
        if hasattr(self.engine, "emit"):
            self.engine.emit("vehicle", v.snapshot())
            self.publish(self.panel_snapshot(open=self.panel_open))

    def get_signals(self, signals: list[str] | None = None, prefix: str = "") -> dict[str, Any]:
        self.sync_from_vehicle()
        if signals:
            return {s: self.backend.get(s) for s in signals}
        return self.backend.list_signals(prefix)

    def diagnostics(self) -> dict[str, Any]:
        self.sync_from_vehicle()
        return {
            "battery_pct": self.backend.get("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current"),
            "range_km": self.backend.get("Vehicle.Powertrain.TractionBattery.Range"),
            **({"fuel_pct": self.engine.vehicle.fuel_pct, "fuel_range_km": self.engine.vehicle.fuel_range_km}
               if isinstance(self.backend, LocalVssBackend) and getattr(self.engine.vehicle, "gasoline", False) else {}),
            "speed_kmh": self.backend.get("Vehicle.Speed"),
            "tires_psi": {
                "fl": self.backend.get("Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure"),
                "fr": self.backend.get("Vehicle.Chassis.Axle.Row1.Wheel.Right.Tire.Pressure"),
                "rl": self.backend.get("Vehicle.Chassis.Axle.Row2.Wheel.Left.Tire.Pressure"),
                "rr": self.backend.get("Vehicle.Chassis.Axle.Row2.Wheel.Right.Tire.Pressure"),
            },
            "dtcs": self.backend.get("Vehicle.OBD.DTCList"),
            "sunroof_pct": self.backend.get("Vehicle.Cabin.Sunroof.Position"),
            "low_beam_on": self.backend.get("Vehicle.Body.Lights.Beam.Low.IsOn"),
        }

    def set_hvac(
        self,
        *,
        driver_temp_c: float | None = None,
        passenger_temp_c: float | None = None,
        fan_speed: int | None = None,
        ac_on: bool | None = None,
        defrost: bool | None = None,
        driver_seat_heat: int | None = None,
        passenger_seat_heat: int | None = None,
        recirculation: bool | None = None,
        auto_climate: bool | None = None,
    ) -> dict[str, Any]:
        if isinstance(self.backend, LocalVssBackend):
            if recirculation is not None:
                self.backend.set("Vehicle.Cabin.HVAC.IsRecirculationActive", bool(recirculation))
            if auto_climate is not None:
                self.backend.set("Vehicle.Cabin.HVAC.IsAutoModeActive", bool(auto_climate))
        if driver_temp_c is not None:
            self.backend.set("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature", max(15.0, min(30.0, float(driver_temp_c))))
        if passenger_temp_c is not None:
            self.backend.set("Vehicle.Cabin.HVAC.Station.Row1.Passenger.Temperature", max(15.0, min(30.0, float(passenger_temp_c))))
        if fan_speed is not None:
            self.backend.set("Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed", max(0, min(7, int(fan_speed))))
        if ac_on is not None:
            self.backend.set("Vehicle.Cabin.HVAC.IsAirConditioningActive", bool(ac_on))
        if driver_seat_heat is not None:
            self.backend.set("Vehicle.Cabin.Seat.Row1.DriverSide.Heating", max(0, min(3, int(driver_seat_heat))))
        if passenger_seat_heat is not None:
            self.backend.set("Vehicle.Cabin.Seat.Row1.PassengerSide.Heating", max(0, min(3, int(passenger_seat_heat))))
        if defrost is not None:
            self.backend.set("Vehicle.Cabin.HVAC.IsFrontDefrosterActive", bool(defrost))
            if defrost:
                # Defrost interlock: ensure compressor active and minimum demist fan speed.
                self.backend.set("Vehicle.Cabin.HVAC.IsAirConditioningActive", True)
                cur_fan = int(self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed"))
                if cur_fan < 4:
                    self.backend.set("Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed", 4)

        drv = float(self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature"))
        pax = float(self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Passenger.Temperature"))
        temp_split = abs(drv - pax) > 3.0
        self._sync_to_vehicle()
        return {
            "driver_temp_c": drv,
            "passenger_temp_c": pax,
            "fan_speed": self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed"),
            "ac_on": self.backend.get("Vehicle.Cabin.HVAC.IsAirConditioningActive"),
            "defrost": self.backend.get("Vehicle.Cabin.HVAC.IsFrontDefrosterActive"),
            "driver_seat_heat": self.backend.get("Vehicle.Cabin.Seat.Row1.DriverSide.Heating"),
            "temp_split": temp_split,
        }

    def set_aperture(
        self,
        *,
        target: str,
        position: int,
        raining: bool = False,
        override_rain: bool = False,
    ) -> dict[str, Any]:
        pos = max(0, min(100, int(position)))
        key_map = {
            "sunroof": "Vehicle.Cabin.Sunroof.Position",
            "driver_window": "Vehicle.Cabin.Door.Row1.DriverSide.Window.Position",
            "passenger_window": "Vehicle.Cabin.Door.Row1.PassengerSide.Window.Position",
        }
        vss_path = key_map.get(target)
        if not vss_path:
            return {"error": f"unknown aperture target {target!r}"}

        speed_kmh = float(self.backend.get("Vehicle.Speed") or 0.0)
        if target == "passenger_window" and pos > 0 and self.simulation.get("window_lock"):
            return {"blocked": True, "reason": "Window lock is on.", "target": target,
                    "position": self.backend.get(vss_path)}
        if pos > 0 and raining and not override_rain:
            return {
                "blocked": True,
                "reason": "Rain detected; keep aperture closed unless override_rain=True.",
                "target": target,
                "position": self.backend.get(vss_path),
            }
        if target == "sunroof" and pos > 20 and speed_kmh > 100.0:
            pos = 20
            self.backend.set(vss_path, pos)
            self._sync_to_vehicle()
            return {"target": target, "position": pos, "clamped": True, "reason": "Speed > 100 km/h limits sunroof to vent (20%)."}

        self.backend.set(vss_path, pos)
        self._sync_to_vehicle()
        return {"target": target, "position": pos, "clamped": False}

    def set_lights(self, *, low_beam: bool | None = None, hazard: bool | None = None) -> dict[str, Any]:
        if low_beam is not None:
            self.backend.set("Vehicle.Body.Lights.Beam.Low.IsOn", bool(low_beam))
        if hazard:
            self.simulation.update(left_indicator=False, right_indicator=False)
        if hazard is not None:
            self.backend.set("Vehicle.Body.Lights.Hazard.IsSignaling", bool(hazard))
        self._sync_to_vehicle()
        return {
            "low_beam": self.backend.get("Vehicle.Body.Lights.Beam.Low.IsOn"),
            "hazard": self.backend.get("Vehicle.Body.Lights.Hazard.IsSignaling"),
        }

    def set_media(self, *, playback: str | None = None, volume: int | None = None) -> dict[str, Any]:
        if playback is not None:
            playback = playback_state(playback)
            if playback not in ("playing", "paused", "stopped"):
                return {"error": "Invalid playback state"}
            self.backend.set("Vehicle.Cabin.Infotainment.Media.PlaybackState", playback)
        if volume is not None:
            self.backend.set("Vehicle.Cabin.Infotainment.Media.Volume", max(0, min(100, int(volume))))
        return {
            "playback": self.backend.get("Vehicle.Cabin.Infotainment.Media.PlaybackState"),
            "volume": self.backend.get("Vehicle.Cabin.Infotainment.Media.Volume"),
        }

    def context_line(self) -> str:
        if not isinstance(self.backend, LocalVssBackend):
            return ""
        gear, parked = self.motion()
        changes = " ".join(f"{k}={v}" for k, v in sorted(self.simulation.items()))
        return f"Simulation: gear={gear} parked={parked} {changes}".rstrip()

    def motion(self) -> tuple[str, bool]:
        """Require positive evidence of Park. Lost GPS can also report zero speed."""
        vehicle = self.engine.vehicle
        gps = getattr(self.engine, "gps", None)
        speed = getattr(vehicle, "speed_mps", None)
        state = getattr(vehicle, "fix_state", None)
        if type(speed) not in (float, int) or not math.isfinite(speed) or state not in ("sim", "fix"):
            return "Unknown", False
        gear = getattr(vehicle, "gear", getattr(gps, "gear", "P" if state == "sim" else None))
        if speed != 0:
            return ("R" if speed < 0 else "D"), False
        if not (getattr(gps, "confirms_standstill", state == "sim") or getattr(gps, "comfort_park", False)):
            return "Unknown", False
        parked = gear == "P" and getattr(gps, "gear", "P") == "P"
        return (gear or "Unknown"), parked

    def _set_simulated(self, control: dict, value: Any) -> dict:
        """Only called after resolving and validating a catalog action."""
        key = control["action"]
        current = control["value"]

        def blocked(reason):
            return {"blocked": True, "reason": reason, "action": key, "value": current}

        if not isinstance(self.backend, LocalVssBackend):
            return blocked("Simulator controls are disabled on this backend.")
        if key in PARK_ONLY and key not in COMFORT:
            gps = getattr(self.engine, "gps", None)
            if not getattr(gps, "confirms_standstill", self.engine.vehicle.fix_state == "sim"):
                return blocked("Waiting for a confirmed stop and Park.")
        if key in PARK_ONLY and not self.motion()[1]:
            if self.engine.vehicle.fix_state in ("last", "no_fix") or (
                    self.engine.vehicle.fix_state == "sim" and not getattr(getattr(self.engine, "gps", None), "confirms_standstill", True)):
                return blocked("GPS is unavailable. I can't confirm Park.")
            if self.motion()[0] == "Unknown":
                return blocked("Waiting for a stable GPS fix to confirm Park.")
            return blocked("Stop and shift to Park before changing this control.")
        if key in DOORS:
            if value == "open" and current == "locked":
                return blocked("Unlock the door first.")
            if value == "locked" and current == "open":
                return blocked("Close the door first.")
            if value == "open" and key.startswith("rear_") and self.simulation.get("child_lock"):
                return blocked("Child lock is on.")
        if key == "child_lock" and value and any(self.simulation.get(k) == "open" for k in DOORS if k.startswith("rear_")):
            return blocked("Close the rear doors first.")
        if value and key in ("left_indicator", "right_indicator"):
            if self.backend.get("Vehicle.Body.Lights.Hazard.IsSignaling"):
                return blocked("Hazard lights are on.")
            self.simulation["left_indicator" if key == "right_indicator" else "right_indicator"] = False
        self.simulation[key] = value
        return {"action": key, "value": self.simulation[key], "simulated": True}

    def panel_snapshot(self, *, open: bool = False) -> dict[str, Any]:
        self.sync_from_vehicle()
        drv_c = self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature")
        pax_c = self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Passenger.Temperature")
        panel = {
            "open": open,
            "driverTempC": drv_c,
            "passengerTempC": pax_c,
            "tempSplit": isinstance(drv_c, (float, int)) and isinstance(pax_c, (float, int)) and abs(drv_c - pax_c) > 3.0,
            "fanSpeed": self.backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed"),
            "acOn": self.backend.get("Vehicle.Cabin.HVAC.IsAirConditioningActive"),
            "defrost": self.backend.get("Vehicle.Cabin.HVAC.IsFrontDefrosterActive"),
            "driverSeatHeat": self.backend.get("Vehicle.Cabin.Seat.Row1.DriverSide.Heating"),
            "sunroofPct": self.backend.get("Vehicle.Cabin.Sunroof.Position"),
            "driverWindowPct": self.backend.get("Vehicle.Cabin.Door.Row1.DriverSide.Window.Position"),
            "lowBeam": self.backend.get("Vehicle.Body.Lights.Beam.Low.IsOn"),
            "hazard": self.backend.get("Vehicle.Body.Lights.Hazard.IsSignaling"),
            "batteryPct": self.backend.get("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current"),
            "rangeKm": self.backend.get("Vehicle.Powertrain.TractionBattery.Range"),
            "speedKmh": self.backend.get("Vehicle.Speed"),
            "tirePsi": {
                "fl": self.backend.get("Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure"),
                "fr": self.backend.get("Vehicle.Chassis.Axle.Row1.Wheel.Right.Tire.Pressure"),
                "rl": self.backend.get("Vehicle.Chassis.Axle.Row2.Wheel.Left.Tire.Pressure"),
                "rr": self.backend.get("Vehicle.Chassis.Axle.Row2.Wheel.Right.Tire.Pressure"),
            },
            "dtcs": self.backend.get("Vehicle.OBD.DTCList"),
        }
        vehicle = getattr(self.engine, "vehicle", None)
        codes = panel["dtcs"]
        signals = self.backend.list_signals("Vehicle.Cabin.")
        local = isinstance(self.backend, LocalVssBackend)
        gear, parked = self.motion() if local else ("Unknown", False)
        precise = getattr(getattr(self.engine, "gps", None), "confirms_standstill", True)
        if local and getattr(vehicle, "gasoline", False):
            panel.update(fuelPct=vehicle.fuel_pct, fuelRangeKm=vehicle.fuel_range_km)
        panel.update(simulated=local, parked=parked, doorParked=parked and precise, activity=self.activity)
        panel["domains"] = domain_snapshot({
            "simulation": ({**self.simulation, "fuel_level": vehicle.fuel_pct,
                            "fuel_range": vehicle.fuel_range_km} if local and getattr(vehicle, "gasoline", False)
                           else self.simulation if local else None),
            "gear": gear,
            "parkingBrake": "Unknown" if gear == "Unknown" else "Engaged" if parked else "Released",
            "batteryCurrent": 0 if parked else 32,
            **panel, **panel["tirePsi"],
            "vehicleName": getattr(vehicle, "name", None),
            "heading": getattr(vehicle, "heading", None),
            "dtcText": (", ".join(map(str, codes)) or "None") if isinstance(codes, list) else codes,
            "volume": signals.get("Vehicle.Cabin.Infotainment.Media.Volume"),
            "playback": playback_state(signals.get("Vehicle.Cabin.Infotainment.Media.PlaybackState", "stopped")),
            "passengerWindowPct": signals.get("Vehicle.Cabin.Door.Row1.PassengerSide.Window.Position"),
            "passengerSeatHeat": signals.get("Vehicle.Cabin.Seat.Row1.PassengerSide.Heating"),
            "recirculation": signals.get("Vehicle.Cabin.HVAC.IsRecirculationActive") if local else None,
            "autoClimate": signals.get("Vehicle.Cabin.HVAC.IsAutoModeActive") if local else None,
            "humidity": signals.get("Vehicle.Cabin.Humidity"),
        })
        return panel


DOMAINS = [d["name"] for d in domain_snapshot({})]

SCHEMAS = [
    {"type": "function", "function": {
        "name": "vss_set_feature",
        "description": "Set one simulated vehicle control. rear_wiper and cabin_lights take booleans, driver_recline and passenger_recline take degrees 0-45, left_mirror and right_mirror take folded or extended. Read vss_get_signals(domain) first for action and allowed values. "
                       "Door actions: driver_door, passenger_door, rear_left_door, rear_right_door, tailgate. "
                       "Use closed to unlock or close, locked to lock, open to open. Never retry blocked actions or claim success.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string"}, "value": {"anyOf": [{"type": "boolean"}, {"type": "number"}, {"type": "string"}]}},
            "required": ["action", "value"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "vss_get_signals",
        "description": "Read vehicle state and allowed actions by domain, or raw VSS signals by name list or prefix.",
        "parameters": {"type": "object", "properties": {
            "domain": {"type": "string", "enum": DOMAINS},
            "signals": {"type": "array", "items": {"type": "string"}},
            "prefix": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "vss_diagnostics",
        "description": "Read battery SOC, driving range, speed, tire pressures, DTC list, and body summary.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "vss_set_hvac",
        "description": "Adjust zone HVAC temperatures (C), fan speed (0-7), AC, defrost, or seat heating (0-3).",
        "parameters": {"type": "object", "properties": {
            "driver_temp_c": {"type": "number"}, "passenger_temp_c": {"type": "number"},
            "fan_speed": {"type": "integer"}, "ac_on": {"type": "boolean"},
            "recirculation": {"type": "boolean"}, "auto_climate": {"type": "boolean"},
            "defrost": {"type": "boolean"}, "driver_seat_heat": {"type": "integer"},
            "passenger_seat_heat": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "vss_set_aperture",
        "description": "Open/close sunroof, driver_window, or passenger_window (position 0-100) with rain/speed interlocks.",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "enum": ["sunroof", "driver_window", "passenger_window"]},
            "position": {"type": "integer"}, "override_rain": {"type": "boolean"}},
            "required": ["target", "position"]}}},
    {"type": "function", "function": {
        "name": "vss_set_lights",
        "description": "Toggle low beam headlights or hazard lights.",
        "parameters": {"type": "object", "properties": {
            "low_beam": {"type": "boolean"}, "hazard": {"type": "boolean"}}}}},
    {"type": "function", "function": {
        "name": "vss_set_media",
        "description": "Set cabin infotainment playback state or volume (0-100).",
        "parameters": {"type": "object", "properties": {
            "playback": {"type": "string"}, "volume": {"type": "integer"}}}}},
]


def install(engine) -> None:
    vss = VssController(engine)
    engine.vss = vss
    if isinstance(vss.backend, LocalVssBackend):
        engine.vehicle_clarification = clarification

        def commands(text):
            direct = voice_controls(text)
            if direct or not normalize(text).startswith(("set ", "turn ", "switch ", "adjust ", "change ")):
                return direct
            return catalog_command(text, vss.panel_snapshot()["domains"])

        engine.vehicle_commands = commands
        # Names are stable. Resolve values only through the guarded live read.
        names = domain_snapshot({})
        engine.vehicle_status_request = lambda text: status_request(text, names)

    async def _rain_now() -> bool:
        wx = getattr(engine, "weather", None)
        v = getattr(engine, "vehicle", None)
        if wx is None or v is None:
            return False
        try:
            fc = await wx.forecast(v.lat, v.lon, 1)
            today = (fc.get("days") or [{}])[0]
            return float(today.get("rain_in_h") or 0.0) > 0.0
        except Exception:  # noqa: BLE001
            return False

    async def vss_get_signals(signals: list[str] | None = None, prefix: str = "", domain: str = ""):
        if domain:
            if isinstance(domain, str) and domain.casefold() == "battery level":
                domain = "EV Battery"
            if not isinstance(domain, str) or domain.casefold() not in {name.casefold() for name in DOMAINS}:
                return {"error": "Unknown vehicle domain", "domains": DOMAINS}, None, None
            panel = vss.panel_snapshot()
            group = next(d for d in panel["domains"] if d["name"].casefold() == domain.casefold())
            for feature in group["features"]:
                feature["schema"] = value_schema(feature)
            if domain == "Fuel" and panel["simulated"]:
                vss.preview_id += 1
                vss.focus = {"previewId": vss.preview_id, "focusDomain": domain,
                             "preview": not vss.panel_open or bool(vss.focus.get("preview"))}
                vss.panel_open = panel["open"] = True
                vss.activity = panel["activity"] = ""
                vss.publish(panel)
            return {**group, "simulated": panel["simulated"],
                    "parked": panel["doorParked" if domain.casefold() == "door" else "parked"]}, None, None
        return vss.get_signals(signals=signals, prefix=prefix), None, None

    async def vss_diagnostics():
        return vss.diagnostics(), None, None

    def publish_write(result, changes):
        if not result.get("error") and not result.get("blocked"):
            panel = vss.panel_snapshot(open=vss.panel_open)
            action = next((k for k, v in changes.items() if v is not None), "")
            vss.focus_write(panel, action)
            vss.publish(panel)
        return result, None, None

    # Keep the original climate tool's units, bounds and return shape.
    if isinstance(vss.backend, LocalVssBackend) and hasattr(engine.tools, "t_set_climate"):
        async def climate(**kwargs):
            result, card, nav = await engine.tools.t_set_climate(**kwargs)
            keys = {"temperature_f": "driver_temp_c", "seat_heat": "driver_seat_heat", "fan": "fan_speed"}
            publish_write(result, {keys.get(k, k): v for k, v in kwargs.items()})
            return result, card, nav

        engine.tools.extend([], {"set_climate": climate})

    async def vss_set_hvac(**kwargs):
        return publish_write(vss.set_hvac(**kwargs), kwargs)

    async def vss_set_aperture(target: str, position: int, override_rain: bool = False):
        raining = await _rain_now()
        vss.sync_from_vehicle()
        res = vss.set_aperture(target=target, position=position, raining=raining, override_rain=override_rain)
        return publish_write(res, {target: position})

    async def vss_set_lights(**kwargs):
        return publish_write(vss.set_lights(**kwargs), kwargs)

    async def vss_set_media(**kwargs):
        return publish_write(vss.set_media(**kwargs), kwargs)

    async def toggle_panel(payload: dict) -> None:
        want = payload.get("open") if isinstance(payload, dict) and "open" in payload else (not vss.panel_open)
        if isinstance(payload, dict) and "previewId" in payload and payload["previewId"] != vss.focus.get("previewId"):
            return
        vss.focus = {}
        vss.panel_open = bool(want)
        vss.activity = ""
        vss.publish(vss.panel_snapshot(open=vss.panel_open))

    async def vss_action(payload: dict) -> None:
        if not isinstance(payload, dict):
            return
        act = str(payload.get("action") or "")
        if not act:
            return
        defaults = {"defrost": True, "hazard": False, "low_beam": True, "sunroof": payload.get("position", 0)}
        result = await vss.dispatch.write(act, payload.get("value", defaults.get(act)))
        if result.get("blocked") or result.get("error"):
            engine.emit("toast", result.get("reason") or result["error"])

    async def vss_set_feature(action: str, value: Any):
        if not isinstance(vss.backend, LocalVssBackend):
            return {"error": "Simulator controls are disabled on this backend."}, None, None
        guard = getattr(engine, "guard", None)
        if guard is not None:
            allowed, reason = guard.check("vss_set_feature")
            if not allowed:
                return {"error": "blocked", "blocked": True, "reason": reason}, None, None
        return await vss.dispatch.write(action, value, from_model=True), None, None

    async def apply_feature(act: str, value: Any, *, from_model: bool = False) -> dict:
        panel = vss.panel_snapshot()
        control = next((f for d in panel["domains"] for f in d["features"] if act and f["action"] == act), None)
        if control is None:
            return {"error": "Unknown or read-only control"}
        kind = control["kind"]
        if from_model and (act not in PARK_ONLY or act in COMFORT) and isinstance(value, str):
            token = value.strip().lower()
            if kind == "toggle" and token in ("true", "false", "on", "off"):
                value = token in ("true", "on")
            elif kind in ("step", "slider") and re.fullmatch(r"-?\d{1,4}(?:\.\d{1,2})?", token):
                value = float(token)
            elif act == "playback":
                value = playback_state(token)
        if kind == "toggle":
            valid = isinstance(value, bool)
        elif kind == "choice":
            valid = value in control["choices"]
        else:
            valid = (type(value) in (float, int) and control["min"] <= value <= control["max"]
                     and (value - control["min"]) % control["step"] == 0)
        if not valid:
            return {"error": "Invalid control value", "action": act}
        vss.activity = ""
        if act in ("sunroof", "driver_window", "passenger_window"):
            raining = await _rain_now()
            vss.sync_from_vehicle()
            result = vss.set_aperture(target=act, position=int(value), raining=raining)
        elif act in ("hazard", "low_beam"):
            result = vss.set_lights(**{act: value})
        elif act in ("volume", "playback"):
            result = vss.set_media(**{act: value})
        elif act in ("driver_temp_c", "passenger_temp_c", "fan_speed", "ac_on", "defrost",
                     "driver_seat_heat", "passenger_seat_heat", "auto_climate", "recirculation"):
            result = vss.set_hvac(**{act: value})
        else:
            result = vss._set_simulated(control, value)
        if result.get("blocked"):
            result["error"] = "blocked"
        updated = vss.panel_snapshot(open=vss.panel_open)
        actual = next((f["value"] for d in updated["domains"] for f in d["features"] if f["action"] == act), None)
        if actual is None:
            return {"error": "Readback unavailable", "action": act}
        if act in ("left_indicator", "right_indicator") and value and not result.get("error"):
            opposite = "left_indicator" if act == "right_indicator" else "right_indicator"
            other = next((f["value"] for d in updated["domains"] for f in d["features"]
                          if f["action"] == opposite), None)
            if other is not False:
                result["error"] = "Opposite indicator did not switch off."
            else:
                result["cleared_indicator"] = opposite
        if not result.get("error") and actual != value and not result.get("clamped"):
            result["error"] = "Requested value did not match vehicle readback."
        if not result.get("error"):
            label = ("On" if actual else "Off") if isinstance(actual, bool) else str(actual)
            vss.activity = updated["activity"] = f'{control["name"]} · {label}{control["unit"]}'
            if from_model:
                vss.focus_write(updated, act)
            else:
                vss.focus = {}
        vss.publish(updated)
        return {**result, "action": act, "value": actual, "unit": control["unit"], "simulated": updated["simulated"]}

    vss.dispatch = VehicleDispatch(vss.panel_snapshot, apply_feature)
    engine.tools.extend(
        SCHEMAS,
        {
            "vss_set_feature": vss_set_feature,
            "vss_get_signals": vss_get_signals,
            "vss_diagnostics": vss_diagnostics,
            "vss_set_hvac": vss_set_hvac,
            "vss_set_aperture": vss_set_aperture,
            "vss_set_lights": vss_set_lights,
            "vss_set_media": vss_set_media,
        },
        {
            "vss_set_feature": "Adjusting vehicle controls",
            "vss_get_signals": "Reading vehicle signals",
            "vss_diagnostics": "Running vehicle diagnostics",
            "vss_set_hvac": "Adjusting cabin HVAC",
            "vss_set_aperture": "Adjusting aperture",
            "vss_set_lights": "Adjusting vehicle lights",
            "vss_set_media": "Adjusting media",
        },
    )
    handlers = getattr(engine, "action_handlers", None)
    if handlers is not None:
        handlers["vss_panel_toggle"] = toggle_panel
        handlers["vss_action"] = vss_action
