"""Unit tests for Native 3D Map GeoJSON, geospatial ops, style hygiene, and NavControllerPlane."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace


def test_mapbox_token_validation_and_security_audit_without_leakage():
    from cabin.nav.style_validator import audit_mapbox_token, validate_cabin_layers, wcag_contrast_ratio
    from cabin.services.maps import is_valid_mapbox_token

    assert is_valid_mapbox_token("") is False
    assert is_valid_mapbox_token("YOUR_MAPBOX_TOKEN") is False
    assert is_valid_mapbox_token("pk.abc123def456") is True

    secret = "sk.super-secret-xyz"
    audit = audit_mapbox_token(secret)
    assert audit["kind"] == "secret" and audit["valid"] is True
    assert secret not in json.dumps(audit)

    assert wcag_contrast_ratio("#e8eef7", "#10141c") > 4.5
    rep = validate_cabin_layers([
        {"id": "dos-3d-buildings", "type": "fill-extrusion", "source": "composite", "minzoom": 15},
        {"id": "dos-stop-name", "type": "symbol", "source": "dos-stops",
         "paint": {"text-color": "#e8eef7", "text-halo-color": "#10141c"}},
    ])
    assert rep["ok"] is True and not rep["warnings"]


def test_geospatial_corridor_and_tsp_optimization():
    from cabin.nav.geospatial import bearing_deg, corridor_filter, optimize_waypoints_tsp

    route = [(10.8000, 78.6800), (10.8100, 78.6800), (10.8200, 78.6800)]
    places = [
        {"name": "Right On Route", "lat": 10.8100, "lon": 78.6802},
        {"name": "Far Off Route", "lat": 10.8100, "lon": 78.7500},
    ]
    ranked = corridor_filter(places, route, max_detour_m=500.0)
    assert [p["name"] for p in ranked] == ["Right On Route"]

    origin = (10.80, 78.68)
    stops = [(10.83, 78.68), (10.81, 78.68), (10.82, 78.68)]
    opt = optimize_waypoints_tsp(origin, stops)
    assert opt == [(10.81, 78.68), (10.82, 78.68), (10.83, 78.68)]
    assert 0.0 <= bearing_deg((10.8, 78.68), (10.81, 78.68)) < 1.0


def test_geojson_congestion_stops_results_and_maneuver():
    from cabin.nav.live_map import maneuver_geojson, results_geojson, route_geojson, stops_geojson

    fc = json.loads(route_geojson(
        [(10.80, 78.68), (10.81, 78.68), (10.82, 78.68), (10.83, 78.68)],
        congestion=["low", "heavy", "severe"],
    ))
    assert [f["properties"]["c"] for f in fc["features"]] == ["l", "h", "s"]

    stops = json.loads(stops_geojson([
        {"name": "Charger", "lat": 10.81, "lon": 78.68, "dest": False},
        {"name": "Home", "lat": 10.83, "lon": 78.69, "dest": True},
    ]))
    assert [f["properties"] for f in stops["features"]] == [
        {"name": "Charger", "dest": False},
        {"name": "Home", "dest": True},
    ]

    res = json.loads(results_geojson([{"name": "Cafe A", "lat": 10.81, "lon": 78.68}]))
    assert res["features"][0]["properties"] == {"n": 1, "name": "Cafe A"}

    man = json.loads(maneuver_geojson([(10.80, 78.68), (10.81, 78.68)]))
    assert man["features"][0]["properties"] == {"k": "seg"}
    assert man["features"][1]["properties"]["k"] == "head"


def test_nav_controller_plane_tools_and_planner_wiring():
    from cabin.agents.nav import NavigationAgent
    from cabin.nav.controller_plane import NavControllerPlane
    from cabin.services.maps import Place, Route
    from cabin.tools import Toolbox

    class _Cfg:
        metric = True

        def get(self, _k, default=""):
            return default

        def flag(self, _k, default=False):
            return default

    class _FakeMaps:
        async def reverse(self, lat, lon):
            return f"MG Road, Bengaluru ({lat:.2f}, {lon:.2f})"

        async def places(self, q, near, limit=5):
            if "indiranagar" in q.lower():
                return [Place("Indiranagar", 12.98, 77.60, "Indiranagar")]
            return [Place("Fast Charger", 12.972, 77.595, "MG Road"), Place("Cafe", 12.975, 77.596, "Brigade Rd")]

        async def search(self, query, near=None, limit=5):
            return await self.places(query, near or (12.9716, 77.5946), limit=limit)

        async def geocode(self, q, near):
            return Place(q, 12.98, 77.60, "Indiranagar")

        async def route(self, a, b, exclude_tolls=False):
            return await self.route_stops([a, b], exclude_tolls=exclude_tolls)

        async def route_stops(self, stops, exclude_tolls=False):
            return Route(2400.0, 360.0, stops, congestion=["low"] * (len(stops) - 1),
                         steps=[{"name": "MG Road", "maneuver": {"instruction": "Turn right onto MG Road"}}])

        async def render(self, **_kw):
            return "file:///tmp/map.png"

    async def _run():
        emitted = []
        maps = _FakeMaps()
        veh = SimpleNamespace(lat=12.9716, lon=77.5946, heading=0.0, speed_mps=0.0,
                              pos=(12.9716, 77.5946), battery_pct=80.0, range_full_mi=300.0)
        eng = SimpleNamespace(
            cfg=_Cfg(), http=None, maps=maps, vehicle=veh, sim=False,
            live_map=None, nav_open=False, orchestrator=None,
            emit=lambda k, v: emitted.append((k, v)),
        )
        eng.tools = Toolbox(_Cfg(), maps, None, None, None, veh)
        ctrl = NavControllerPlane(eng)
        eng.nav_controller = ctrl
        eng.mapbox = ctrl
        ctrl.install_tools()

        # NavigationAgent._planner() now gets engine.mapbox without ImportError
        assert NavigationAgent(eng)._planner() is not None

        res_g, _, _ = await eng.tools.run("mapbox_ground_location", {})
        assert "MG Road" in res_g["formatted"]

        res_m = await ctrl.navigate_multi_stop(["Fast Charger", "Indiranagar"])
        assert res_m["navigating_to"] == "Indiranagar"
        assert eng.nav_open is True and any(k == "nav" for k, _ in emitted)

        res_c, _, _ = await eng.tools.run("nav_corridor_search", {"query": "charger", "max_detour_m": 5000})
        assert res_c["count"] >= 1 and res_c["results"][0]["index"] == 1

    asyncio.run(_run())
