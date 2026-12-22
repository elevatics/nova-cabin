"""Tests for COVESA VSS plugin, interlocks, KUKSA fallback, and engine.vehicle sync."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.guard.classes import tool_class
from cabin.guard.policy import UNKNOWN_SENTINEL
from cabin.tools import Vehicle
from cabin.vehicle_tools import KuksaVssBackend, LocalVssBackend, VssController, install


class _FakeTools:
    def __init__(self) -> None:
        self.schemas = []
        self.methods = {}
        self.captions = {}

    def extend(self, schemas, methods, captions=None):
        self.schemas.extend(schemas)
        self.methods.update(methods)
        if captions:
            self.captions.update(captions)


def test_local_vss_backend_reads_writes_and_forbids_powertrain(tmp_path):
    backend = LocalVssBackend(tmp_path / "vss.db")
    assert backend.get("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current") == 82.0
    assert backend.get("Vehicle.NonExistent.Signal") == UNKNOWN_SENTINEL

    backend.set("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature", 23.0)
    assert backend.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature") == 23.0

    with pytest.raises(PermissionError):
        backend.set("Vehicle.Powertrain.TorqueLimit", 500)
    with pytest.raises(PermissionError):
        backend.set("Vehicle.ADAS.CruiseControl.IsActive", True)
    backend.close()


def test_vss_controller_interlocks_and_sync(tmp_path):
    emitted: list[tuple[str, object]] = []
    veh = Vehicle("Sedan", 37.3, -122.0, "Palo Alto", 80.0, 300.0, 72.0, seat_heat=0, fan=2, ac_on=False)
    engine = SimpleNamespace(
        vehicle=veh,
        cfg=SimpleNamespace(get=lambda _k, d="": d),
        emit=lambda k, v: emitted.append((k, v)),
        tools=_FakeTools(),
        action_handlers={},
        weather=None,
    )
    ctrl = VssController(engine, backend=LocalVssBackend(tmp_path / "vss.db"))

    # Defrost activates AC + minimum fan speed 4; zone split > 3C triggers temp_split flag.
    res = ctrl.set_hvac(driver_temp_c=19.0, passenger_temp_c=24.5, defrost=True, driver_seat_heat=2)
    assert res["temp_split"] is True
    assert res["ac_on"] is True
    assert res["fan_speed"] >= 4
    assert veh.seat_heat == 2
    assert any(k == "vehicle" for k, _ in emitted)
    assert any(k == "vehicle_panel" for k, _ in emitted)

    # Rain interlock blocks opening sunroof unless overridden.
    blocked = ctrl.set_aperture(target="sunroof", position=60, raining=True, override_rain=False)
    assert blocked["blocked"] is True
    assert blocked["position"] == 0

    # High-speed interlock clamps sunroof opening > 20%.
    veh.speed_mps = 32.0  # ~115 km/h
    ctrl.sync_from_vehicle()
    clamped = ctrl.set_aperture(target="sunroof", position=80, raining=False)
    assert clamped["clamped"] is True
    assert clamped["position"] == 20


def test_kuksa_backend_falls_back_cleanly(tmp_path):
    local = LocalVssBackend(tmp_path / "vss.db")
    kuksa = KuksaVssBackend("127.0.0.1:59999", local)
    assert kuksa.get("Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure") == 34.0
    kuksa.set("Vehicle.Body.Lights.Hazard.IsSignaling", True)
    assert kuksa.get("Vehicle.Body.Lights.Hazard.IsSignaling") is True
    with pytest.raises(PermissionError):
        kuksa.set("Vehicle.Chassis.Brake.PedalPosition", 0)
    local.close()


def test_plugin_install_and_guard_tiers(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_CABIN_DATA", str(tmp_path))
    emitted: list[tuple[str, object]] = []
    engine = SimpleNamespace(
        vehicle=Vehicle("Sedan", 37.3, -122.0, "Palo Alto", 80.0, 300.0, 72.0),
        cfg=SimpleNamespace(get=lambda _k, d="": d),
        emit=lambda k, v: emitted.append((k, v)),
        tools=_FakeTools(),
        action_handlers={},
        weather=None,
    )
    install(engine)
    assert "vss_get_signals" in engine.tools.methods
    assert "vss_set_hvac" in engine.tools.methods
    assert tool_class("vss_get_signals") == "T0"
    assert tool_class("vss_set_hvac") == "T2"
    assert tool_class("powertrain_override") == "T5"

    asyncio.run(engine.action_handlers["vss_panel_toggle"]({}))
    assert any(k == "vehicle_panel" and v["open"] is True for k, v in emitted)

    domains = emitted[-1][1]["domains"]
    assert [d["name"] for d in domains] == [
        "Brake", "Car Info", "Display", "Door", "Drive Mode", "EV Battery", "Fuel", "HVAC",
        "Light", "Odometer", "Safety", "Seat", "Side Mirror", "Steering", "Tire", "Toll",
        "Turn Signal", "Window", "Wiper",
    ]
    assert [len(d["features"]) for d in domains] == [2, 6, 3, 5, 4, 8, 3, 9, 7, 5, 4, 8, 2, 3, 4, 2, 2, 4, 3]
    assert all(not f["action"] for d in domains for f in d["features"] if f["value"] is None)
    hvac = domains[7]["features"]
    assert hvac[-1]["kind"] == "gauge" and hvac[-1]["value"] == 46
    action = engine.action_handlers["vss_action"]
    for feature, value in zip(hvac, [22.5, 24, 5, True, True, True, 2, True]):
        asyncio.run(action({"action": feature["action"], "value": value}))
    assert [f["value"] for f in emitted[-1][1]["domains"][7]["features"]] == [
        22.5, 24, 5, True, True, True, 2, True, 46,
    ]
    asyncio.run(action({"action": "sunroof", "position": 25}))
    assert emitted[-1][1]["sunroofPct"] == 25
    engine.vehicle.speed_mps = 33
    asyncio.run(action({"action": "sunroof", "value": 80}))
    assert emitted[-1][1]["sunroofPct"] == 20
    asyncio.run(action({"action": "driver_temp_c", "value": 18.2}))
    asyncio.run(action({"action": "Vehicle.Cabin.Humidity", "value": 35}))
    assert engine.vss.panel_snapshot()["driverTempC"] == 22.5
    assert engine.vss.backend.get("Vehicle.Cabin.Humidity") == UNKNOWN_SENTINEL
    engine.vss.backend.close()


@pytest.fixture
def cockpit(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_CABIN_DATA", str(tmp_path))
    events = []
    engine = SimpleNamespace(
        vehicle=Vehicle("Demo", 0, 0, "", 80, 300, 72),
        tools=_FakeTools(), action_handlers={}, weather=None, events=events,
        emit=lambda k, v: events.append((k, v)),
    )
    install(engine)
    yield engine
    engine.vss.backend.close()


def write(engine, action, value):
    return asyncio.run(engine.tools.methods["vss_set_feature"](action, value))[0]


def read(engine, domain):
    return asyncio.run(engine.tools.methods["vss_get_signals"](domain=domain))[0]


def test_simulator_capabilities_and_roundtrip(cockpit):
    assert tool_class("vss_set_feature") == "T2"
    groups = cockpit.vss.panel_snapshot()["domains"]
    assert len(groups) == 19 and sum(len(d["features"]) for d in groups) == 84
    for group in groups:
        state = read(cockpit, group["name"])
        assert state["simulated"]
        for f in state["features"]:
            assert f["value"] is not None, f["name"]
            if not f["action"]:
                assert "error" in write(cockpit, f["name"], True)
                continue
            if f["kind"] == "choice":
                value = next(c for c in f["choices"] if c != f["value"])
            elif f["kind"] == "toggle":
                value = not f["value"]
            else:
                value = f["max"] if f["value"] != f["max"] else f["min"]
            result = write(cockpit, f["action"], value)
            assert result.get("value") == value, result
            assert any(item["name"] == f["name"] and item["value"] == value
                       for item in read(cockpit, group["name"])["features"])
            if f["action"] in ("child_lock", "hazard", "defrost"):
                write(cockpit, f["action"], False)


@pytest.mark.parametrize("speed,gear,fix", [
    (0.001, "P", "sim"), (-1, "R", "sim"), (0, "D", "sim"), (0, "P", "last"),
    (0, "P", "no_fix"), (0, "P", "fix"), (float("nan"), "P", "sim"),
])
def test_doors_recheck_motion_for_touch_and_model(cockpit, speed, gear, fix):
    doors = read(cockpit, "Door")["features"]
    cockpit.vehicle.speed_mps = speed
    cockpit.vehicle.fix_state = fix
    cockpit.gps = SimpleNamespace(gear=gear)
    for door in doors:
        assert write(cockpit, door["action"], "open")["blocked"]
        asyncio.run(cockpit.action_handlers["vss_action"]({"action": door["action"], "value": "open"}))
        assert cockpit.events[-1][0] == "toast"
    assert all(f["value"] == "closed" for f in read(cockpit, "Door")["features"])


def test_door_transitions_and_shared_state(cockpit):
    assert write(cockpit, "driver_door", "locked")["value"] == "locked"
    assert write(cockpit, "driver_door", "open")["blocked"]
    asyncio.run(cockpit.action_handlers["vss_action"]({"action": "driver_door", "value": "closed"}))
    assert write(cockpit, "driver_door", "open")["value"] == "open"
    assert write(cockpit, "driver_door", "locked")["blocked"]
    assert write(cockpit, "child_lock", True)["value"]
    assert write(cockpit, "rear_left_door", "open")["blocked"]
    assert write(cockpit, "window_lock", True)["value"]
    assert cockpit.vss.set_aperture(target="passenger_window", position=50)["blocked"]
    for key, value in (("gear", "P"), ("brake_pedal", True), ("driver_door", True),
                       ("charge_limit", 96), ("driver_recline", 46), ("child_lock", "false")):
        assert "error" in write(cockpit, key, value)


def test_simulated_write_cannot_be_forwarded(cockpit):
    local = cockpit.vss.backend
    try:
        cockpit.vss.backend = object()
        assert "error" in write(cockpit, "driver_door", "open")
    finally:
        cockpit.vss.backend = local


def test_raw_movement_and_stale_fix_block_even_if_display_reads_zero(cockpit):
    from cabin.config import Settings
    from cabin.nav.gps import GpsFeed

    now = [1.0]
    gps = cockpit.gps = GpsFeed(Settings(), cockpit.vehicle, cockpit.emit, clock=lambda: now[0])
    cockpit.vehicle.fix_state = "fix"
    gps._last_fix = now[0]
    gps._last_obj = SimpleNamespace(speed_mps=0.0)
    assert read(cockpit, "Door")["parked"]
    for raw in (None, 0.1, -1.0):
        gps._last_obj.speed_mps = raw
        assert write(cockpit, "tailgate", "open")["blocked"]
    gps._last_obj.speed_mps = 0
    now[0] += gps.timeout_s + 1
    assert write(cockpit, "tailgate", "open")["blocked"]


def test_router_exposes_controls_and_guard_blocks_untrusted_turn(cockpit):
    from cabin.guard.classes import Guard
    from cabin.orchestration.toolset_router import AutoToolsetCoordinator

    router = AutoToolsetCoordinator()
    assert "vehicle" in router.active_domains("Open the passenger door")
    assert "vss_set_feature" in router.routing["domains"]["vehicle"]["tools"]
    cockpit.guard = Guard()
    cockpit.guard.mark_tainted()
    assert write(cockpit, "passenger_door", "open")["blocked"]
    assert not cockpit.vss.simulation


def test_model_focus_motion_refresh_and_hazard_priority(cockpit):
    result = write(cockpit, "left_indicator", True)
    assert result["value"] is True
    assert cockpit.events[-1][1]["focusDomain"] == "Turn Signal"
    write(cockpit, "right_indicator", True)
    assert [row["value"] for row in read(cockpit, "Turn Signal")["features"]] == [False, True]
    write(cockpit, "hazard", True)
    assert write(cockpit, "left_indicator", True)["error"] == "blocked"
    assert not any(row["value"] for row in read(cockpit, "Turn Signal")["features"])
    cockpit.vehicle.speed_mps = 1
    cockpit.vss.refresh_panel()
    assert not cockpit.events[-1][1]["parked"]


def test_inspection_does_not_send_actuator_requests(cockpit, monkeypatch):
    local = cockpit.vss.backend
    adapter = KuksaVssBackend("unused", local)
    monkeypatch.setattr(adapter, "set", lambda *_: pytest.fail("unexpected actuator request"))
    monkeypatch.setattr(adapter, "get", local.get)
    try:
        cockpit.vss.backend = adapter
        assert not read(cockpit, "Door")["simulated"]
        assert all(f["value"] is None and not f["action"] for f in read(cockpit, "Door")["features"])
    finally:
        cockpit.vss.backend = local


def test_compact_vehicle_context_preserves_controls(cockpit):
    import json
    from cabin.tools import tool_result_json
    for group in cockpit.vss.panel_snapshot()["domains"]:
        body = read(cockpit, group["name"])
        sent = json.loads(tool_result_json(body))
        assert sent["parked"] == body["parked"] and sent["simulated"]
        for orig, wire in zip(body["features"], sent["features"], strict=True):
            for key in ("name", "kind", "value", "parkedOnly"):
                assert wire[key] == orig[key]
            if orig["action"]:
                assert wire["action"] == orig["action"]
            if orig["choices"]:
                assert wire["choices"] == orig["choices"]
    write(cockpit, "driver_door", "open")
    assert "driver_door=open" in cockpit.vss.context_line()


def test_voice_replay_and_wire_types(cockpit):
    from respond_rig import Rig, ScriptedLLM, run

    async def tool(name, args):
        return await cockpit.tools.methods[name](**args)

    rig = Rig(llm=ScriptedLLM(), run=tool)
    rig.eng.vehicle_commands = cockpit.vehicle_commands
    for phrase, key, expected in [
        ("Also turn on the rear wiper as well.", "rear_wiper", True),
        ("Can you turn on the cabin lights?", "cabin_lights", True),
        ("Can you change the driver recline to 10 degrees?", "driver_recline", 10),
        ("Fold the boat mirrors.", "right_mirror", "folded"),
        ("Fold both side mirrors", "right_mirror", "folded"),
        ("Turn on the front fog lights.", "front_fog_lights", True),
        ("Now turn it off.", "front_fog_lights", False),
        ("Turn on the right indicator only.", "right_indicator", True),
        ("Can you turn on the station?", "playback", "playing"),
        ("Pause playback.", "playback", "paused"),
        ("Resume it.", "playback", "playing"),
    ]:
        run(rig.turn(phrase, entry="respond"))
        assert rig.tool_calls[-1] == ("vss_set_feature", {"action": key, "value": expected})
        assert "simulation" not in rig.spoken[-1].lower()
        assert cockpit.events[-1][1]["focusAction"] == key
        assert cockpit.events[-1][1]["open"]
        cockpit.vss.refresh_panel()
        panel = cockpit.events[-1][1]
        assert panel["preview"] and panel["focusAction"] == key
        assert next(f["value"] for d in panel["domains"] for f in d["features"] if f["action"] == key) == expected
    assert not rig.llm.seen
    assert not cockpit.vehicle_commands("Don't turn on the cabin lights")
    assert write(cockpit, "rear_wiper", "true")["value"] is True
    assert write(cockpit, "cabin_lights", "false")["value"] is False
    assert write(cockpit, "rear_wiper", "maybe").get("error")
    assert cockpit.vss.set_media(playback="play")["playback"] == "playing"


def test_simulated_gps_noise_allows_only_comfort_after_dwell(cockpit):
    from cabin.config import Settings
    from cabin.nav.gps import GpsFeed
    from driveos.nav.gps import GpsFix

    now = [1.]
    gps = cockpit.gps = GpsFeed(Settings(), cockpit.vehicle, cockpit.emit, clock=lambda: now[0])
    for _ in range(9):
        gps._on_fix(GpsFix(0., 0., 0.12, None))
        now[0] += 1
    assert write(cockpit, "driver_recline", 10)["value"] == 10
    assert write(cockpit, "tailgate", "open")["blocked"]
    gps._on_fix(GpsFix(0., 0., 3., None))
    assert write(cockpit, "left_mirror", "folded")["blocked"]


def test_comfort_calibration_recovers_after_spike_and_expires(cockpit):
    from cabin.config import Settings
    from cabin.nav.gps import GpsFeed
    from driveos.nav.gps import GpsFix

    now = [1.]
    gps = cockpit.gps = GpsFeed(Settings(), cockpit.vehicle, cockpit.emit, clock=lambda: now[0])
    for speed in [0.1] * 7 + [1.1, 0.1]:
        gps._on_fix(GpsFix(0., 0., speed, None, satellites=9))
        if speed > 1:
            assert not gps.comfort_park
        now[0] += 1
    assert gps.comfort_park and not gps.confirms_standstill
    assert write(cockpit, "left_mirror", "folded")["value"] == "folded"
    assert write(cockpit, "driver_door", "open")["blocked"]
    now[0] += 4
    assert write(cockpit, "right_mirror", "folded")["blocked"]


def test_percent_voice_panel_stream_and_ambiguous_mirrors(cockpit):
    from cabin.brain.planner import vss_rule
    from respond_rig import Rig, ScriptedLLM, run

    async def tool(name, args):
        return await cockpit.tools.methods[name](**args)

    rig = Rig(llm=ScriptedLLM(), run=tool)
    rig.eng.vehicle_commands = cockpit.vehicle_commands
    rig.eng.vehicle_clarification = cockpit.vehicle_clarification
    rig.eng.vehicle_status_request = cockpit.vehicle_status_request
    events = []
    bus = cockpit.vss.dispatch
    unsubscribe = bus.subscribe("Window", lambda rev, d: events.append((rev, d)))
    phrase = "Can you open the sunroof of 30%?"
    assert vss_rule(phrase, {"vss_set_aperture": set()}).args["position"] == 30
    assert vss_rule("Open sunroof to 130%", {"vss_set_aperture": set()}) is None
    run(rig.turn(phrase, entry="respond"))
    assert "30 percent" in rig.spoken[-1]
    run(rig.turn("What is the sunroof position?", entry="respond"))
    assert "30 percent" in rig.spoken[-1]
    assert events[-1][1]["features"][2]["value"] == 30
    assert cockpit.events[-1][1]["sunroofPct"] == 30
    assert len(events) == 2 and events[1][0] > events[0][0]
    unsubscribe()
    write(cockpit, "sunroof", 25)
    assert len(events) == 2
    count = len(rig.tool_calls)
    run(rig.turn("Hold on the mirrors.", entry="respond"))
    assert len(rig.tool_calls) == count and "?" in rig.spoken[-1]
    run(rig.turn("Fold both mirrors.", entry="respond"))
    assert [f["value"] for f in read(cockpit, "Side Mirror")["features"]] == ["folded", "folded"]
    run(rig.turn("Check both mirrors.", entry="respond"))
    assert rig.spoken[-1].count("folded") == 2
    assert not rig.llm.seen


def test_dispatch_schema_and_typed_commands(cockpit):
    for domain in cockpit.vss.panel_snapshot()["domains"]:
        for feature in cockpit.vss.dispatch.capabilities(domain["name"]):
            assert feature["schema"]["type"]
            assert bool(feature["action"]) != feature["schema"].get("readOnly", False)
    assert cockpit.vehicle_commands("Set the display brightness to 45%") == [("display_brightness", 45)]
    assert cockpit.vehicle_commands("Set front wipers to high") == [("front_wipers", "high")]
    assert cockpit.vehicle_commands("Set fan speed to 3") == [("fan_speed", 3)]


def test_specialized_voice_tools_preview_and_stale_close(cockpit):
    close = cockpit.action_handlers["vss_panel_toggle"]
    for tool, action, value in [("media", "playback", "paused"), ("lights", "low_beam", False),
                                ("hvac", "fan_speed", 2)]:
        asyncio.run(cockpit.tools.methods["vss_set_" + tool](**{action: value}))
        panel = cockpit.events[-1][1]
        assert panel["preview"] and panel["focusAction"] == action
        asyncio.run(close({"open": False, "previewId": panel["previewId"] - 1}))
        assert cockpit.vss.panel_open
    asyncio.run(close({"open": False, "previewId": panel["previewId"]}))
    assert not cockpit.vss.panel_open


def test_vehicle_tools_skip_geocoding_and_share_climate_preview(tmp_path, monkeypatch):
    from cabin.tools import Toolbox

    monkeypatch.setenv("NOVA_CABIN_DATA", str(tmp_path))
    vehicle = Vehicle("Demo", 0, 0, "", 80, 300, 72)
    vehicle.fix_state = "fix"
    events = []

    async def reverse(*args):
        pytest.fail("local control requested a location")

    tools = Toolbox(SimpleNamespace(metric=True), SimpleNamespace(reverse=reverse), None, None, None, vehicle)
    engine = SimpleNamespace(vehicle=vehicle, tools=tools, action_handlers={},
                             emit=lambda k, v: events.append((k, v)))
    install(engine)
    try:
        for name, args, action in [("set_climate", {"fan": 3}, "fan_speed"),
                                    ("vss_set_feature", {"action": "right_indicator", "value": True}, "right_indicator")]:
            result, _, _ = asyncio.run(tools.run(name, args))
            assert "error" not in result
            assert events[-1][1]["focusAction"] == action
    finally:
        engine.vss.backend.close()


def test_gasoline_and_compound_indicator_voice(cockpit):
    from respond_rig import Rig, ScriptedLLM, run

    async def tool(name, args):
        return await cockpit.tools.methods[name](**args)

    rig = Rig(llm=ScriptedLLM(), run=tool)
    cockpit.vehicle = rig.eng.vehicle
    assert cockpit.vehicle.gasoline
    assert "gasoline" in rig.eng._static_system()["content"]
    rig.eng.vehicle_commands = cockpit.vehicle_commands
    rig.eng.vehicle_status_request = cockpit.vehicle_status_request
    run(rig.turn("Check my fuel level and fuel range", entry="respond"))
    assert "64 percent" in rig.spoken[-1] and "420 km" in rig.spoken[-1]
    assert cockpit.events[-1][1]["focusDomain"] == "Fuel"
    cockpit.vehicle.fuel_pct = 32
    cockpit.vehicle.fuel_range_km = 210
    run(rig.turn("Check my fuel level and range", entry="respond"))
    assert "32 percent" in rig.spoken[-1] and "210 km" in rig.spoken[-1]
    assert cockpit.vehicle.fuel_at_arrival(105000) == 16
    run(rig.turn("Turn on the left indicator", entry="respond"))
    run(rig.turn("Now turn on the right indicator and turn off the left", entry="respond"))
    assert [f["value"] for f in read(cockpit, "Turn Signal")["features"]] == [False, True]
    assert cockpit.events[-1][1]["focusAction"] == "right_indicator"
    assert rig.spoken[-1] == "Right indicator on. Left indicator off."
    assert not rig.llm.seen
    assert not cockpit.vehicle_commands("Don't turn on the right indicator and turn off the left")
