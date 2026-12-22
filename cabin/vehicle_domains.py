"""Vehicle capabilities shared by the panel and model. Simulator state is session-local."""
from typing import Any

from .guard.policy import UNKNOWN_SENTINEL

DOORS = ("driver_door", "passenger_door", "rear_left_door", "rear_right_door", "tailgate")
PARK_ONLY = frozenset((*DOORS, "child_lock", "window_lock", "left_mirror", "right_mirror",
                       "driver_position", "driver_recline", "passenger_position", "passenger_recline",
                       "charge_limit"))


def domain_snapshot(values: dict[str, Any]) -> list[dict[str, Any]]:
    values = values.copy()
    simulation = values.get("simulation")

    def feature(name, key, unit="", kind="read", action="", low=0, high=100, step=1, hint="", choices=()):
        value = values.get(key)
        if not isinstance(value, (str, float, int)) or value == UNKNOWN_SENTINEL:
            value = None
            action = ""
            hint = "Signal unavailable"
            if kind != "gauge":
                kind = "read"
        return {"name": name, "hint": hint, "value": value, "unit": unit, "kind": kind, "choices": list(choices),
                "parkedOnly": action in PARK_ONLY,
                "min": low, "max": high, "step": step, "action": action}

    def sim(name, default, unit="", kind="read", low=0, high=100, step=1, choices=(), hint=""):
        key = name.lower().replace(" ", "_")
        if simulation is not None:
            values[key] = simulation.get(key, default)
        if choices:
            kind = "choice"
        if kind == "toggle":
            high = 1
        return feature(name, key, unit, kind, key if kind not in ("read", "gauge") else "",
                       low, high, step, hint or ("Park only" if key in PARK_ONLY else ""), choices)

    def switch(name, default=False):
        return sim(name, default, kind="toggle")

    def level(name):
        return sim(name, 0, kind="segments", high=3)

    def toggle(name, key, action, hint=""):
        return feature(name, key, "", "toggle", action, 0, 1, hint=hint)

    def heat(zone):
        return feature(f"{zone.capitalize()} seat heat", f"{zone}SeatHeat", "", "segments",
                       f"{zone}_seat_heat", 0, 3, hint="Off to high")

    domains = {
        "Brake": [sim("Brake pedal", "Released"), sim("Parking brake", values.get("parkingBrake"))],
        "Car Info": [
            feature("Vehicle", "vehicleName"), feature("Speed", "speedKmh", " km/h"),
            feature("Heading", "heading", "°"), feature("Diagnostic trouble codes", "dtcText"),
            sim("Model year", 2026), sim("Body type", "Crossover"),
        ],
        "Display": [
            feature("Media volume", "volume", "%", "slider", "volume"),
            feature("Playback", "playback", "", "choice", "playback", choices=("playing", "paused", "stopped")),
            sim("Display brightness", 70, "%", "slider", 10),
        ],
        "Door": [sim(key.replace("_", " ").capitalize(), "closed", choices=("locked", "closed", "open"),
                     hint="Park to open or unlock") for key in DOORS],
        "Drive Mode": [sim("Drive mode", "Normal"), sim("Gear", values.get("gear")),
                       sim("Traction control", True), sim("Regeneration level", 2)],
        "EV Battery": [
            feature("State of charge", "batteryPct", "%", "gauge"),
            feature("Estimated range", "rangeKm", " km"),
            sim("Charging status", "Unplugged"), sim("Charge limit", 90, "%", "slider", 50, 100, 5),
            sim("Time to full", "Not charging"), sim("Battery temperature", 26, "°C"),
            sim("Battery voltage", 385, " V"), sim("Battery current", values.get("batteryCurrent"), " A"),
        ],
        "Fuel": [sim("Fuel level", 64, "%", "gauge"), sim("Fuel range", 420, " km"),
                 sim("Consumption", 5.8, " L/100 km")],
        "HVAC": [
            feature("Driver temperature", "driverTempC", "°C", "step", "driver_temp_c", 16, 30, 0.5, "Driver zone"),
            feature("Passenger temperature", "passengerTempC", "°C", "step", "passenger_temp_c", 16, 30, 0.5, "Front passenger zone"),
            feature("Fan speed", "fanSpeed", "", "slider", "fan_speed", 0, 7, hint="0 turns the fan off"),
            toggle("A/C", "acOn", "ac_on", "Air conditioning"),
            toggle("Recirculation", "recirculation", "recirculation", "Reuse cabin air"),
            toggle("Front defrost", "defrost", "defrost", "Clear the windshield"),
            heat("driver"),
            toggle("Auto climate", "autoClimate", "auto_climate", "Automatic climate control"),
            sim("Cabin humidity", 46, "%", "gauge", hint="Relative humidity") if simulation is not None
            else feature("Cabin humidity", "humidity", "%", "gauge"),
        ],
        "Light": [
            toggle("Low beam", "lowBeam", "low_beam"), toggle("Hazard lights", "hazard", "hazard"),
            switch("High beam"), switch("Front fog lights"), switch("Rear fog lights"),
            sim("Daytime running lights", True), switch("Cabin lights"),
        ],
        "Odometer": [sim("Total distance", 12480, " km"), sim("Trip A", 18.4, " km"),
                     sim("Trip B", 245.7, " km"), sim("Distance since charge", 72, " km"),
                     sim("Distance to service", 2520, " km")],
        "Safety": [sim("Driver seat belt", "Fastened"), sim("Passenger seat belt", "Unfastened"),
                   sim("Airbag status", "Ready"), switch("Child lock")],
        "Seat": [
            heat("driver"), heat("passenger"), level("Driver ventilation"), level("Passenger ventilation"),
            sim("Driver position", 45, "%", "slider"), sim("Passenger position", 55, "%", "slider"),
            sim("Driver recline", 15, "°", "step", 0, 45), sim("Passenger recline", 15, "°", "step", 0, 45),
        ],
        "Side Mirror": [sim(side + " mirror", "extended", choices=("extended", "folded"))
                        for side in ("Left", "Right")],
        "Steering": [sim("Steering angle", 0, "°"), sim("Steering assist", "Normal"), switch("Steering wheel heat")],
        "Tire": [feature(name, key, " psi") for name, key in zip(
            ("Front left", "Front right", "Rear left", "Rear right"), ("fl", "fr", "rl", "rr")
        )],
        "Toll": [sim("Toll pass status", "Active"), sim("Last toll", "No trips")],
        "Turn Signal": [switch("Left indicator"), switch("Right indicator")],
        "Window": [
            feature("Driver window", "driverWindowPct", "%", "slider", "driver_window"),
            feature("Passenger window", "passengerWindowPct", "%", "slider", "passenger_window"),
            feature("Sunroof", "sunroofPct", "%", "slider", "sunroof"),
            switch("Window lock"),
        ],
        "Wiper": [sim("Front wipers", "off", choices=("off", "auto", "low", "high")),
                  switch("Rear wiper"), sim("Rain sensor", "Dry")],
    }
    return [{"name": name, "features": features} for name, features in domains.items()]
