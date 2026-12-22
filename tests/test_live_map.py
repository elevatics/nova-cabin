"""The live map stays optional: no MapLibre library, the panel still opens."""

import math
import random
import time
from types import SimpleNamespace

import pytest

from cabin.nav.live_map import LiveMap, PositionPin, frame_bounds, pins_geojson, route_geojson


def _engine():
    events = []
    eng = SimpleNamespace(
        emit=lambda k, v: events.append((k, v)),
        vehicle=SimpleNamespace(lat=37.7, lon=-122.4, heading=12.0),
        thermal_flags={}, cfg=SimpleNamespace(get=lambda *_a, **_k: ""),
        nav=SimpleNamespace(agent=None), nav_open=False)
    eng.events = events
    return eng


def test_missing_library_still_opens_the_panel(monkeypatch):
    monkeypatch.setattr("cabin.nav.live_map.load_library", lambda: None)
    eng = _engine()
    live = LiveMap(eng)
    assert live.available is False
    assert live.show() is False
    assert ("map_open", True) in eng.events
    assert ("map_live", True) not in eng.events
    names = [v["name"] for k, v in eng.events if k == "nav"]
    assert names == ["Current location"]
    live.hide()
    assert ("map_open", False) in eng.events


def test_a_hot_pi_keeps_the_map_and_slows_it(monkeypatch):
    monkeypatch.setattr("cabin.nav.live_map.load_library", lambda: None)
    eng = _engine()
    live = LiveMap(eng)
    periods = []
    live._lib = SimpleNamespace(nova_map_set_period=lambda _m, ms: periods.append(ms))
    live._shown = True
    live._map = object()
    eng.thermal_flags["map_service_off"] = True
    assert live._rendering() is True
    live._apply_pace()
    eng.thermal_flags["map_service_off"] = False
    live._apply_pace()
    assert periods == [250, 33]


def test_pin_averages_a_stopped_car_and_follows_a_real_move():
    pin = PositionPin()
    pin.update(10.80050, 78.68690, 0.0, 40.0)              # a weak first lock, ~55 m north
    for _ in range(20):
        lat, lon = pin.update(10.80000, 78.68690, 0.0, 5.0)  # then good fixes at the true spot
    assert abs(lat - 10.80000) < 0.00002
    assert pin.update(10.80100, 78.68690, 0.0, 5.0)[0] < 10.8001   # one stray jump is ignored
    pin.update(10.80100, 78.68690, 0.0, 5.0)
    assert pin.update(10.80100, 78.68690, 0.0, 5.0)[0] == 10.80100  # three in a row is a move
    assert pin.update(10.80300, 78.68690, 8.0)[0] == 10.80300       # driving is never held



def test_route_line_is_lon_lat_and_thinned():
    assert route_geojson([]) == '{"type":"FeatureCollection","features":[]}'
    line = route_geojson([SimpleNamespace(lat=1.5, lon=2.25), (3.0, 4.5)])
    assert '"c":"u"' in line and "[2.250000,1.500000]" in line and "[4.500000,3.000000]" in line
    long = route_geojson([(i / 100, i / 50) for i in range(1000)], limit=10)
    assert long.count("[") <= 16


def test_a_place_card_previews_without_opening_the_nav_page(monkeypatch):
    monkeypatch.setattr("cabin.nav.live_map.load_library", lambda: None)
    eng = _engine()
    live = LiveMap(eng)
    live.on_card({"hero": {"kind": "map", "pins": [[37.78, -122.41, "dest"], [37.77, -122.42, "car"]]}})
    assert live._preview is True
    assert ("map_open", True) not in eng.events
    assert ("map_live", True) not in eng.events
    live.on_card({"hero": {"kind": "image", "source": "photo"}})
    assert live._preview is False
    assert live._pins == []


def test_agreeing_to_navigate_opens_the_page_on_that_route(monkeypatch):
    monkeypatch.setattr("cabin.nav.live_map.load_library", lambda: None)
    eng = _engine()
    live = LiveMap(eng)
    live.on_card({"hero": {"kind": "map", "pins": [[37.8, -122.3, "dest"]],
                          "route": [[37.7, -122.4], [37.8, -122.3]]}})
    live.on_nav({"map": "still.png", "name": "Cafe",
                 "route": [[37.7, -122.4], [37.8, -122.3]],
                 "pins": [[37.8, -122.3, "dest"]]})
    assert ("map_open", True) in eng.events
    assert live._preview is False
    assert live._line()[0] == [37.7, -122.4]
    live.hide()
    assert ("map_open", False) in eng.events
    assert live._preview is True


def test_pins_skip_the_car_and_a_single_spot_has_no_box():
    pins = pins_geojson([(37.7, -122.4, "car"), (37.8, -122.3, "dest"), (37.6, -122.5, "shop")])
    assert '"k":"dest"' in pins and '"k":"poi"' in pins and "car" not in pins
    assert frame_bounds([(37.7, -122.4)]) is None
    south, west, north, east = frame_bounds([(37.7, -122.4), (37.8, -122.3)])
    assert south < 37.7 and north > 37.8 and west < -122.4 and east > -122.3


def test_simplify_keeps_corners():
    from cabin.services.maps import simplify
    leg1 = [(10.80 + i * 1e-4, 78.68) for i in range(300)]          # north 3.3 km
    leg2 = [(leg1[-1][0], 78.68 + i * 1e-4) for i in range(1, 300)]  # then east
    out = simplify(leg1 + leg2, 50)
    assert len(out) <= 50
    assert leg1[-1] in out                                            # the turn survives


class _Lib:
    """Records what the map would be asked to do."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if not name.startswith("nova_map_"):
            raise AttributeError(name)
        return lambda *a: self.calls.append((name, a))


def _live_with_route(route):
    from types import SimpleNamespace
    eng = SimpleNamespace(emit=lambda *a: None, nav=SimpleNamespace(agent=None), cfg=None,
                          vehicle=SimpleNamespace(lat=10.80, lon=78.68, heading=0.0))
    live = LiveMap(eng)
    live._lib, live._map = _Lib(), 1
    live._nav_route = route
    return live


def test_new_trip_shows_the_whole_route_then_follows_and_reroute_does_not():
    import json
    route = [(10.80, 78.68), (10.83, 78.69), (10.86, 78.69)]
    live = _live_with_route(route)
    live._push_route()
    names = [c[0] for c in live._lib.calls]
    assert "nova_map_fit" in names                                  # zoomed out to the trip
    assert names[-1] == "nova_map_fit"                              # and not following yet
    pins = json.loads(next(c[1][1] for c in live._lib.calls if c[0] == "nova_map_set_pins"))
    assert pins["features"][0]["properties"]["k"] == "dest"         # the destination is marked
    live._lib.calls.clear()
    live._overview_until = 0.0
    live._nav_route = [(10.80, 78.68), (10.82, 78.70), (10.86, 78.69)]   # a reroute, same destination
    live._push_route()
    names = [c[0] for c in live._lib.calls]
    assert "nova_map_fit" not in names and names[-1] == "nova_map_follow"


def _off_line_ref(p, a, b):
    k = math.cos(math.radians(a[0]))
    ax, ay, bx, by, px, py = a[1] * k, a[0], b[1] * k, b[0], p[1] * k, p[0]
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy) * 111_320.0


def _rdp_ref(coords, tol_m):
    """Textbook pure-Python Douglas-Peucker: the reference the fast version must reproduce."""
    keep = [False] * len(coords)
    keep[0] = keep[-1] = True
    stack = [(0, len(coords) - 1)]
    while stack:
        i, j = stack.pop()
        far, at = 0.0, -1
        for k in range(i + 1, j):
            d = _off_line_ref(coords[k], coords[i], coords[j])
            if d > far:
                far, at = d, k
        if at >= 0 and far > tol_m:
            keep[at] = True
            stack += [(i, at), (at, j)]
    return [c for c, k in zip(coords, keep) if k]


def _wiggly_route(n, seed):
    rnd = random.Random(seed)
    lat, lon, h = 12.97, 77.59, 0.3
    pts = [(lat, lon)]
    for i in range(n):
        if i % 40 == 0:
            h += rnd.choice([-1, 1]) * rnd.uniform(0.3, 1.6)
        h += rnd.gauss(0, 0.02)
        lat += 0.00009 * math.cos(h)
        lon += 0.00009 * math.sin(h)
        pts.append((lat, lon))
    return pts


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_significance_matches_douglas_peucker_at_every_tolerance(seed):
    from cabin.services.maps import _significance
    pts = _wiggly_route(600, seed)
    sig = _significance(tuple(pts))
    for tol in (1.0, 2.0, 5.0, 12.0, 40.0, 150.0):
        expect = _rdp_ref(pts, tol)
        got = [p for p, s in zip(pts, sig) if s > tol]
        assert got == expect, tol


def test_simplify_fits_budget_keeps_order_and_ends():
    from cabin.services.maps import simplify
    pts = _wiggly_route(3000, 9)
    for n in (2, 60, 120, 400):
        out = simplify(pts, n)
        assert 2 <= len(out) <= n
        assert out[0] == pts[0] and out[-1] == pts[-1]
        idx = [pts.index(p) for p in out]
        assert idx == sorted(idx)


def test_simplify_is_fast_on_a_long_route():
    from cabin.services.maps import _significance_cached, simplify
    pts = _wiggly_route(12000, 5)
    _significance_cached.cache_clear()
    t = time.perf_counter()
    for n in (60, 90, 120, 400):
        simplify(pts, n)
    assert time.perf_counter() - t < 1.5          # was ~4 s on the Pi; well under 1 s now


def test_simplify_accepts_list_points_and_short_input():
    from cabin.services.maps import simplify
    pts = [[12.0 + i * 1e-4, 77.0] for i in range(10)]
    assert simplify(pts, 20) is pts
    out = simplify([list(p) for p in _wiggly_route(500, 4)], 30)
    assert all(isinstance(p, list) for p in out) and len(out) <= 30


def test_live_map_snaps_from_no_fix_to_stationary_real_fix(monkeypatch):
    monkeypatch.setattr("cabin.nav.live_map.load_library", lambda: None)
    eng = _engine()
    live = LiveMap(eng)
    live._lib, live._map = _Lib(), 1
    live.on_gps({"fix_state": "no_fix", "lat": 37.4419, "lon": -122.1430, "stationary": True, "speed_mps": 0.0})
    assert live._warmed is False
    live.on_gps({
        "fix_state": "fix", "lat": 10.9130, "lon": 78.6969,
        "stationary": True, "speed_mps": 0.0, "accuracy_m": 60.0,
    })
    assert live._fix["lat"] == 10.9130 and live._fix["lon"] == 78.6969
    assert any(c[0] == "nova_map_follow" for c in live._lib.calls)


def test_route_start_without_image_respects_subsequent_dismissal(monkeypatch):
    monkeypatch.setattr("cabin.nav.live_map.load_library", lambda: None)
    eng = _engine()
    live = LiveMap(eng)
    live.on_nav({"active": True, "route_started": True})
    assert ("map_open", True) in eng.events
    live.hide()
    live.on_nav({"active": True, "distance": "200 m"})
    assert [v for k, v in eng.events if k == "map_open"] == [True, False]
