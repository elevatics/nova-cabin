"""Dedicated Layer 3 Navigation Controller Plane (Mapbox MCP, 3D map layers, and A2A endpoint)."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from ..services.maps import Place, Route, is_valid_mapbox_token
from .geospatial import bearing_deg, corridor_filter, haversine_m, optimize_waypoints_tsp
from .mapbox_mcp import MapboxMCPClient
from .style_validator import audit_mapbox_token

log = logging.getLogger("nav.controller")


def _fmt_duration(seconds: float) -> str:
    mins = max(1, int(round(float(seconds) / 60.0)))
    if mins < 60:
        return f"{mins} min"
    h, m = divmod(mins, 60)
    return f"{h} hr {m} min" if m else f"{h} hr"


def _fmt_distance(meters: float, metric: bool = True) -> str:
    if metric:
        return f"{meters / 1000.0:.1f} km" if meters >= 1000 else f"{int(round(meters))} m"
    miles = meters / 1609.344
    return f"{miles:.1f} mi" if miles >= 0.2 else f"{int(round(meters * 3.28084))} ft"


class NavControllerPlane:
    """Authoritative Navigation Controller Plane managing route state, waypoints, corridor POIs, and 3D map layers."""

    def __init__(self, engine) -> None:
        self.engine = engine
        cfg = getattr(engine, "cfg", None)
        http = getattr(engine, "http", None)
        maps = getattr(engine, "maps", None)
        self.mcp = MapboxMCPClient(cfg, http, maps)
        self.waypoints: list[dict[str, Any]] = []
        self.avoid_tolls: bool = False
        self.camera_mode: str = "follow_3d"
        self.last_results: list[dict[str, Any]] = []
        self.grounded_here: dict[str, Any] | None = None
        self.active_route: Route | None = None
        self.token_audit = audit_mapbox_token(cfg.get("MAPBOX_ACCESS_TOKEN") if cfg else None)

    def _vehicle_fix(self) -> tuple[float, float, float, float, str]:
        live = getattr(self.engine, "live_map", None)
        fix = getattr(live, "_fix", None) if live is not None else None
        if isinstance(fix, dict) and "lat" in fix and "lon" in fix:
            return (
                float(fix["lat"]),
                float(fix["lon"]),
                float(fix.get("heading") or 0.0),
                float(fix.get("speed_mps") or 0.0),
                str(fix.get("fix_state") or "fix"),
            )
        v = getattr(self.engine, "vehicle", None)
        return (
            float(getattr(v, "lat", 0.0) or 0.0),
            float(getattr(v, "lon", 0.0) or 0.0),
            float(getattr(v, "heading", 0.0) or 0.0),
            float(getattr(v, "speed_mps", 0.0) or 0.0),
            "sim" if getattr(self.engine, "sim", False) else "cached",
        )

    async def directions(self, points: list[Any], names: list[str] | None = None):
        """DriveOS-compatible directions adapter so ``engine.mapbox`` works in ``NavigationAgent``."""
        if not points or len(points) < 2:
            raise ValueError("need at least origin and destination")
        token = str((getattr(self.engine, "cfg", None).get("MAPBOX_ACCESS_TOKEN") if getattr(self.engine, "cfg", None) else "") or "")
        if is_valid_mapbox_token(token):
            try:
                from driveos.config import MapboxConfig
                from driveos.core.http import Http
                from driveos.nav.mapbox import MapboxClient
                client = MapboxClient(MapboxConfig(token=token), Http(timeout=8))
                return await client.directions(points, names=names)
            except Exception as exc:  # noqa: BLE001
                log.debug("driveos MapboxClient directions fallback (%s)", type(exc).__name__)
        coords = [(float(getattr(p, "lat", p[0])), float(getattr(p, "lon", p[1]))) for p in points]
        maps = getattr(self.engine, "maps", None)
        if maps is None:
            raise RuntimeError("engine.maps unavailable")
        rt = await maps.route_stops(coords, exclude_tolls=self.avoid_tolls)
        from driveos.domain.models import GeoPoint, Route as DriveRoute, RouteStep
        steps = [
            RouteStep(
                instruction=str(((st.get("maneuver") or {}).get("instruction")) or st.get("name") or "Continue"),
                distance_m=float(st.get("distance") or 0.0),
                duration_s=float(st.get("duration") or 0.0),
                maneuver_type=str((st.get("maneuver") or {}).get("type") or ""),
                modifier=str((st.get("maneuver") or {}).get("modifier") or ""),
                name=str(st.get("name") or ""),
            )
            for st in rt.steps
        ]
        return DriveRoute(
            distance_m=float(rt.distance_m),
            duration_s=float(rt.duration_s),
            geometry=[GeoPoint(lat=la, lon=lo) for la, lo in rt.coords],
            steps=steps,
        )

    async def ground_current_location(self) -> dict[str, Any]:
        """Reverse-geocode live vehicle GPS coordinates and surface fix accuracy/state."""
        lat, lon, heading, speed_mps, fix_state = self._vehicle_fix()
        grounded = await self.mcp.ground_location(lat, lon, heading=heading, speed_mps=speed_mps)
        grounded["fix_state"] = fix_state
        self.grounded_here = grounded
        return grounded

    async def _resolve_place(self, query: str) -> dict[str, Any] | None:
        lat, lon, _, _, _ = self._vehicle_fix()
        hits = await self.mcp.search_poi(query, lat=lat, lon=lon, limit=1)
        if hits:
            return hits[0]
        maps = getattr(self.engine, "maps", None)
        if maps is not None:
            place = await maps.geocode(query, (lat, lon))
            if place is not None:
                return {"name": place.name, "lat": place.lat, "lon": place.lon, "address": place.address, "category": place.category}
        return None

    async def navigate_multi_stop(
        self,
        destinations: list[str],
        *,
        optimize: bool = True,
        avoid_tolls: bool | None = None,
    ) -> dict[str, Any]:
        """Resolve one or more destinations, optionally TSP-optimize intermediate stops, and activate 3D route."""
        if not destinations:
            return {"error": "no destination specified"}
        if avoid_tolls is not None:
            self.avoid_tolls = bool(avoid_tolls)
        lat, lon, _, _, _ = self._vehicle_fix()
        origin = (lat, lon)
        resolved: list[dict[str, Any]] = []
        for dest in destinations:
            pl = await self._resolve_place(dest)
            if pl is None:
                return {"error": f"Could not find {dest!r}"}
            resolved.append(pl)

        if optimize and len(resolved) > 2:
            final_dest = resolved[-1]
            mid = optimize_waypoints_tsp(origin, resolved[:-1], final_dest)
            resolved = [*mid, final_dest]

        self.waypoints = [
            {
                "name": r["name"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "address": r.get("address", ""),
                "dest": idx == len(resolved) - 1,
            }
            for idx, r in enumerate(resolved)
        ]
        return await self._activate_waypoints()

    async def _activate_waypoints(self) -> dict[str, Any]:
        lat, lon, _, _, _ = self._vehicle_fix()
        maps = getattr(self.engine, "maps", None)
        if maps is None or not self.waypoints:
            return {"error": "routing unavailable"}
        stop_coords = [(lat, lon), *((w["lat"], w["lon"]) for w in self.waypoints)]
        rt = await maps.route_stops(stop_coords, exclude_tolls=self.avoid_tolls)
        self.active_route = rt

        live = getattr(self.engine, "live_map", None)
        if live is not None:
            live._congestion = list(rt.congestion)
            live.set_stops(self.waypoints)
            if len(rt.coords) >= 2:
                seg = rt.coords[: min(5, len(rt.coords))]
                live.set_maneuver(seg, bearing_deg(seg[-2], seg[-1]))

        dest = self.waypoints[-1]
        nav_ui = await self.engine.tools.build_nav(dest["name"], dest["lat"], dest["lon"], dest.get("address", ""))
        first_step = rt.steps[0] if rt.steps else {}
        next_man = str((first_step.get("maneuver") or {}).get("instruction") or first_step.get("name") or dest["name"])
        road_name = str(first_step.get("name") or "")
        eta_dt = datetime.now() + timedelta(seconds=float(rt.duration_s))
        nav_ui.update({
            "active": True,
            "name": dest["name"],
            "address": dest.get("address", ""),
            "eta": eta_dt.strftime("%-I:%M %p"),
            "duration": _fmt_duration(rt.duration_s),
            "distance": _fmt_distance(rt.distance_m),
            "next_maneuver": next_man,
            "modifier": str((first_step.get("maneuver") or {}).get("modifier") or ""),
            "road_name": road_name,
            "lanes": [],
            "route": rt.coords,
            "congestion": rt.congestion,
            "stops": self.waypoints,
            "waypoints": [w["name"] for w in self.waypoints],
            "has_tolls": rt.has_tolls,
            "camera_mode": self.camera_mode,
        })
        self.engine.nav_open = True
        self.engine.emit("nav", nav_ui)
        orch = getattr(self.engine, "orchestrator", None)
        if orch is not None:
            orch.events.publish("nav.route_updated", {"destination": dest["name"], "stops": len(self.waypoints)})
        return {
            "navigating_to": dest["name"],
            "stops": [w["name"] for w in self.waypoints],
            "distance": nav_ui["distance"],
            "duration": nav_ui["duration"],
            "eta": nav_ui["eta"],
            "has_tolls": rt.has_tolls,
            "nav": nav_ui,
        }

    async def add_stop_along_route(
        self,
        query: str,
        *,
        max_detour_m: float = 2500.0,
        avoid_tolls: bool | None = None,
    ) -> dict[str, Any]:
        """Add an intermediate stop (along active route corridor if navigating, else nearest) and recompute."""
        if avoid_tolls is not None:
            self.avoid_tolls = bool(avoid_tolls)
        corridor = await self.search_corridor_pois(query, max_detour_m=max_detour_m, limit=3)
        results = corridor.get("results") or []
        if not results:
            return {"error": f"No {query!r} found near route"}
        chosen = results[0]
        if self.waypoints:
            self.waypoints.insert(-1, {"name": chosen["name"], "lat": chosen["lat"], "lon": chosen["lon"], "address": chosen.get("address", ""), "dest": False})
        else:
            self.waypoints = [{"name": chosen["name"], "lat": chosen["lat"], "lon": chosen["lon"], "address": chosen.get("address", ""), "dest": True}]
        out = await self._activate_waypoints()
        out["added_stop"] = chosen["name"]
        out["detour_m"] = chosen.get("detour_m")
        return out

    async def search_corridor_pois(
        self,
        query: str,
        *,
        max_detour_m: float = 2500.0,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Search POIs along active route corridor (or near car), rank by detour, and push numbered 3D map pins."""
        lat, lon, _, _, _ = self._vehicle_fix()
        coords = list(getattr(self.active_route, "coords", None) or ())
        if not coords:
            live = getattr(self.engine, "live_map", None)
            if live is not None:
                coords = [(float(getattr(p, "lat", p[0])), float(getattr(p, "lon", p[1]))) for p in live._line() if p is not None]
        raw = await self.mcp.search_poi(query, lat=lat, lon=lon, limit=max(limit * 2, 6))
        if len(coords) >= 2:
            ranked = corridor_filter(raw, coords, max_detour_m=max_detour_m)[:limit]
            if not ranked and raw:
                ranked = [{**r, "detour_m": round(haversine_m((lat, lon), (r["lat"], r["lon"])), 1), "along_m": 0.0} for r in raw[:limit]]
        else:
            ranked = [{**r, "detour_m": round(haversine_m((lat, lon), (r["lat"], r["lon"])), 1), "along_m": 0.0} for r in raw[:limit]]

        clean = [
            {
                "index": idx,
                "name": item["name"],
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "address": item.get("address", ""),
                "detour_m": item.get("detour_m", 0.0),
            }
            for idx, item in enumerate(ranked, start=1)
        ]
        self.last_results = clean
        live = getattr(self.engine, "live_map", None)
        if live is not None:
            live.set_results(clean)
        return {"query": query, "count": len(clean), "results": clean}

    async def reachable_isochrone(self, minutes: int = 15) -> dict[str, Any]:
        lat, lon, _, _, _ = self._vehicle_fix()
        return await self.mcp.isochrone(lat, lon, minutes=minutes)

    async def set_camera_mode(self, mode: str, *, avoid_tolls: bool | None = None) -> dict[str, Any]:
        self.camera_mode = "overview" if str(mode).lower() == "overview" else "follow_3d"
        if avoid_tolls is not None and bool(avoid_tolls) != self.avoid_tolls:
            self.avoid_tolls = bool(avoid_tolls)
            if self.waypoints:
                return await self._activate_waypoints()
        live = getattr(self.engine, "live_map", None)
        if live is not None:
            if self.camera_mode == "overview" and hasattr(live, "trigger_overview"):
                live.trigger_overview(hold_s=5.0)
            else:
                live.set_camera_mode(self.camera_mode)
                self.engine.emit("nav", {"_patch": True, "camera_mode": self.camera_mode})
        else:
            self.engine.emit("nav", {"_patch": True, "camera_mode": self.camera_mode})
        return {"camera_mode": self.camera_mode, "avoid_tolls": self.avoid_tolls}

    async def handle_a2a(self, ctx) -> None:
        """Handle A2A messages targeted at ``nav-controller``."""
        meta = dict(getattr(ctx, "metadata", None) or {})
        action = str(meta.get("action") or "").lower()
        if action == "ground":
            out = await self.ground_current_location()
            summary = out.get("formatted") or f"{out['lat']:.4f}, {out['lon']:.4f}"
        elif action == "corridor_search":
            q = str(meta.get("query") or ctx.prompt)
            out = await self.search_corridor_pois(q, max_detour_m=float(meta.get("max_detour_m") or 2500.0))
            summary = f"Found {out['count']} places for {q}"
        elif action == "add_stop":
            q = str(meta.get("query") or ctx.prompt)
            out = await self.add_stop_along_route(q, avoid_tolls=meta.get("avoid_tolls"))
            summary = out.get("added_stop") or out.get("error") or "Stop updated"
        elif action == "multi_stop":
            stops = list(meta.get("destinations") or [ctx.prompt])
            out = await self.navigate_multi_stop(stops, optimize=bool(meta.get("optimize", True)), avoid_tolls=meta.get("avoid_tolls"))
            summary = f"Navigating via {', '.join(out.get('stops') or stops)}" if not out.get("error") else str(out["error"])
        elif action == "isochrone":
            out = await self.reachable_isochrone(int(meta.get("minutes") or 15))
            summary = f"Isochrone computed for {out['minutes']} minutes"
        else:
            nav_agent = getattr(self.engine, "agents", None) and self.engine.agents.get("nav")
            if nav_agent is None:
                out = await self.ground_current_location()
                summary = out.get("formatted") or "Location grounded"
            else:
                from ..agents.base import AgentRequest
                res = await nav_agent.run(AgentRequest(ctx.prompt, meta))
                out = dict(res.data)
                summary = res.summary or res.error or "Done"
        await ctx.emit_artifact("navigation", out, summary)
        from ..orchestration.a2a_mesh import TaskState
        await ctx.update_status(TaskState.COMPLETED if not out.get("error") else TaskState.FAILED, summary)

    def install_tools(self) -> None:
        tools = getattr(self.engine, "tools", None)
        if tools is None or not hasattr(tools, "extend"):
            return

        schemas = [
            {
                "type": "function",
                "function": {
                    "name": "mapbox_ground_location",
                    "description": "Reverse-geocode the vehicle's live GPS fix into exact street, neighborhood, city, and nearby landmarks.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "nav_corridor_search",
                    "description": "Search POIs (chargers, coffee, parking, gas) along the active route corridor or nearby, pinned numbered on the 3D map.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Place or category to search"},
                            "max_detour_m": {"type": "number", "description": "Maximum off-route detour in meters (default 2500)"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "nav_add_stop",
                    "description": "Add a stop/waypoint along the current route (or start a multi-stop route) and recompute traffic ETA.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Stop name or place to add"},
                            "avoid_tolls": {"type": "boolean", "description": "Avoid toll roads when recomputing route"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "nav_set_view",
                    "description": "Switch live 3D map camera between 3D perspective follow ('follow_3d') and full route overview ('overview'), or toggle toll avoidance.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "mode": {"type": "string", "enum": ["follow_3d", "overview"]},
                            "avoid_tolls": {"type": "boolean"},
                        },
                    },
                },
            },
        ]

        async def _ground(**_kwargs):
            res = await self.ground_current_location()
            return res, None, None

        async def _corridor(query: str = "", max_detour_m: float = 2500.0, **_kwargs):
            res = await self.search_corridor_pois(str(query), max_detour_m=float(max_detour_m or 2500.0))
            return res, None, None

        async def _add_stop(query: str = "", avoid_tolls: bool | None = None, **_kwargs):
            res = await self.add_stop_along_route(str(query), avoid_tolls=avoid_tolls)
            return res, None, res.get("nav")

        async def _set_view(mode: str = "follow_3d", avoid_tolls: bool | None = None, **_kwargs):
            res = await self.set_camera_mode(str(mode or "follow_3d"), avoid_tolls=avoid_tolls)
            return res, None, None

        tools.extend(
            schemas,
            {
                "mapbox_ground_location": _ground,
                "nav_corridor_search": _corridor,
                "nav_add_stop": _add_stop,
                "nav_set_view": _set_view,
            },
            {
                "mapbox_ground_location": "Checking exact street & neighborhood",
                "nav_corridor_search": "Searching along route",
                "nav_add_stop": "Adding stop to route",
                "nav_set_view": "Updating map view",
            },
        )


__all__ = ["NavControllerPlane"]
