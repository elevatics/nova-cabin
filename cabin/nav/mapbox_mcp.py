"""Mapbox MCP + Mapbox REST v6/v5/v1 client with offline/keyless fallback."""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from ..services.maps import Maps, Route, is_valid_mapbox_token
from .geospatial import bbox_around, haversine_m

log = logging.getLogger("nav.mapbox_mcp")

_DEFAULT_MCP_URL = "https://mcp.mapbox.com/mcp"


class MapboxMCPClient:
    """Unified geospatial client combining optional hosted Mapbox MCP, REST APIs, and local fallbacks."""

    def __init__(self, cfg: Any, http: httpx.AsyncClient | None, maps: Maps | None) -> None:
        self.cfg = cfg
        self.http = http
        self.maps = maps
        self.token = str(cfg.get("MAPBOX_ACCESS_TOKEN") or "") if cfg else ""
        self.use_mapbox = is_valid_mapbox_token(self.token)
        self.mcp_url = str((cfg.get("MAPBOX_MCP_URL") if cfg else "") or _DEFAULT_MCP_URL)
        self.mcp_enabled = bool(
            self.use_mapbox
            and cfg is not None
            and (not hasattr(cfg, "flag") or cfg.flag("MAPBOX_MCP_ENABLED", False))
        )
        self._mcp_tools: list[str] | None = None

    async def call_mcp(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """Invoke hosted Mapbox MCP Streamable HTTP JSON-RPC when explicitly enabled."""
        if not (self.mcp_enabled and self.http is not None and self.use_mapbox):
            return None
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.monotonic() * 1000),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        try:
            resp = await self.http.post(
                self.mcp_url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Accept": "application/json, text/event-stream",
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "result" in data:
                return data["result"]
        except Exception as exc:  # noqa: BLE001
            log.debug("Mapbox MCP %s fallback to REST (%s)", tool_name, type(exc).__name__)
        return None

    async def reverse_geocode(self, lat: float, lon: float) -> dict[str, Any]:
        """Reverse-geocode ``(lat, lon)`` into street, neighborhood, city, region, and country."""
        if self.use_mapbox and self.http is not None:
            try:
                r = await self.http.get(
                    "https://api.mapbox.com/search/geocode/v6/reverse",
                    params={
                        "longitude": f"{float(lon):.6f}",
                        "latitude": f"{float(lat):.6f}",
                        "language": "en",
                        "access_token": self.token,
                    },
                    timeout=8.0,
                )
                r.raise_for_status()
                feats = r.json().get("features") or []
                if feats:
                    props = feats[0].get("properties") or {}
                    ctx = props.get("context") or {}
                    street = (ctx.get("street") or {}).get("name") or props.get("name") or ""
                    neighborhood = (ctx.get("neighborhood") or {}).get("name") or (ctx.get("locality") or {}).get("name") or ""
                    city = (ctx.get("place") or {}).get("name") or ""
                    region = (ctx.get("region") or {}).get("name") or ""
                    country = (ctx.get("country") or {}).get("name") or ""
                    formatted = props.get("full_address") or props.get("place_formatted") or props.get("name") or ""
                    return {
                        "provider": "mapbox",
                        "lat": float(lat),
                        "lon": float(lon),
                        "street": street,
                        "neighborhood": neighborhood,
                        "city": city,
                        "region": region,
                        "country": country,
                        "formatted": formatted,
                    }
            except Exception as exc:  # noqa: BLE001
                log.debug("Mapbox reverse geocode failed (%s)", type(exc).__name__)
        if self.maps is not None:
            try:
                label = await self.maps.reverse(float(lat), float(lon))
                parts = [p.strip() for p in str(label).split(",") if p.strip()]
                return {
                    "provider": "nominatim",
                    "lat": float(lat),
                    "lon": float(lon),
                    "street": parts[0] if parts else "",
                    "neighborhood": parts[1] if len(parts) > 2 else "",
                    "city": parts[-2] if len(parts) >= 2 else (parts[0] if parts else ""),
                    "region": parts[-1] if parts else "",
                    "country": "",
                    "formatted": label,
                }
            except Exception as exc:  # noqa: BLE001
                log.debug("Nominatim reverse geocode failed (%s)", type(exc).__name__)
        return {
            "provider": "coords",
            "lat": float(lat),
            "lon": float(lon),
            "street": "",
            "neighborhood": "",
            "city": "",
            "region": "",
            "country": "",
            "formatted": f"{lat:.4f}, {lon:.4f}",
        }

    async def search_poi(
        self,
        query: str,
        *,
        lat: float | None = None,
        lon: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search POIs/places using Mapbox Search Box v1 -> Maps.places fallback."""
        if self.use_mapbox and self.http is not None:
            try:
                params: dict[str, Any] = {
                    "q": query,
                    "limit": max(1, min(10, int(limit))),
                    "language": "en",
                    "access_token": self.token,
                }
                if lat is not None and lon is not None:
                    params["proximity"] = f"{float(lon):.6f},{float(lat):.6f}"
                if bbox is not None:
                    s, w, n, e = bbox
                    params["bbox"] = f"{w:.6f},{s:.6f},{e:.6f},{n:.6f}"
                r = await self.http.get("https://api.mapbox.com/search/searchbox/v1/forward", params=params, timeout=8.0)
                r.raise_for_status()
                out: list[dict[str, Any]] = []
                for feat in r.json().get("features") or []:
                    coords = (feat.get("geometry") or {}).get("coordinates") or []
                    props = feat.get("properties") or {}
                    if len(coords) < 2:
                        continue
                    out.append({
                        "name": str(props.get("name") or query),
                        "lat": float(coords[1]),
                        "lon": float(coords[0]),
                        "address": str(props.get("full_address") or props.get("place_formatted") or ""),
                        "category": ",".join(str(c) for c in (props.get("poi_category") or ())[:2]),
                    })
                if out:
                    return out
            except Exception as exc:  # noqa: BLE001
                log.debug("Mapbox searchbox forward failed (%s)", type(exc).__name__)
        if self.maps is not None and lat is not None and lon is not None:
            places = await self.maps.search(query, (float(lat), float(lon)), limit=limit)
            return [
                {
                    "name": p.name,
                    "lat": p.lat,
                    "lon": p.lon,
                    "address": p.address,
                    "category": p.category,
                }
                for p in places
            ]
        return []

    async def category_search(self, category: str, lat: float, lon: float, limit: int = 5) -> list[dict[str, Any]]:
        """Search a POI category near ``(lat, lon)``."""
        return await self.search_poi(category, lat=lat, lon=lon, bbox=bbox_around([(lat, lon)], 5000.0), limit=limit)

    async def directions_traffic(self, stops: list[tuple[float, float]], *, exclude_tolls: bool = False) -> Route | None:
        if self.maps is None:
            return None
        return await self.maps.route_stops(stops, exclude_tolls=exclude_tolls)

    async def travel_matrix(
        self,
        origin: tuple[float, float],
        destinations: list[tuple[float, float]],
    ) -> list[dict[str, Any]]:
        """Compute pairwise ETA / distance from *origin* to up to 10 *destinations*."""
        targets = list(destinations or ())[:10]
        if not targets:
            return []
        if self.use_mapbox and self.http is not None:
            try:
                pts = [origin, *targets]
                coords = ";".join(f"{lo:.6f},{la:.6f}" for la, lo in pts)
                dest_idx = ";".join(str(i) for i in range(1, len(pts)))
                r = await self.http.get(
                    f"https://api.mapbox.com/directions-matrix/v1/mapbox/driving-traffic/{coords}",
                    params={"sources": "0", "destinations": dest_idx, "annotations": "duration,distance", "access_token": self.token},
                    timeout=8.0,
                )
                r.raise_for_status()
                data = r.json()
                durs = (data.get("durations") or [[]])[0]
                dists = (data.get("distances") or [[]])[0]
                return [
                    {
                        "lat": targets[i][0],
                        "lon": targets[i][1],
                        "duration_s": durs[i] if i < len(durs) else None,
                        "distance_m": dists[i] if i < len(dists) else None,
                    }
                    for i in range(len(targets))
                ]
            except Exception as exc:  # noqa: BLE001
                log.debug("Mapbox matrix failed (%s)", type(exc).__name__)
        return [
            {
                "lat": pt[0],
                "lon": pt[1],
                "duration_s": round(haversine_m(origin, pt) / 13.9, 1),
                "distance_m": round(haversine_m(origin, pt), 1),
                "estimated": True,
            }
            for pt in targets
        ]

    async def isochrone(self, lat: float, lon: float, minutes: int = 15) -> dict[str, Any]:
        """Return reachable contour polygon or local radius estimate within *minutes* driving."""
        mins = max(1, min(60, int(minutes)))
        if self.use_mapbox and self.http is not None:
            try:
                r = await self.http.get(
                    f"https://api.mapbox.com/isochrone/v1/mapbox/driving-traffic/{float(lon):.6f},{float(lat):.6f}",
                    params={"contours_minutes": str(mins), "polygons": "true", "access_token": self.token},
                    timeout=8.0,
                )
                r.raise_for_status()
                feats = r.json().get("features") or []
                return {
                    "minutes": mins,
                    "provider": "mapbox",
                    "contour_count": len(feats),
                    "bbox": bbox_around([(lat, lon)], mins * 800.0),
                }
            except Exception as exc:  # noqa: BLE001
                log.debug("Mapbox isochrone failed (%s)", type(exc).__name__)
        est_radius_m = mins * 750.0
        return {
            "minutes": mins,
            "provider": "estimate",
            "estimated_radius_m": est_radius_m,
            "bbox": bbox_around([(lat, lon)], est_radius_m),
        }

    async def ground_location(
        self,
        lat: float,
        lon: float,
        *,
        heading: float | None = None,
        speed_mps: float | None = None,
    ) -> dict[str, Any]:
        """Ground raw GPS coordinates into street, neighborhood, city, and immediate landmarks."""
        rev = await self.reverse_geocode(lat, lon)
        nearby = await self.search_poi("landmark", lat=lat, lon=lon, bbox=bbox_around([(lat, lon)], 300.0), limit=3)
        landmarks = [
            {"name": p["name"], "distance_m": round(haversine_m((lat, lon), (p["lat"], p["lon"])), 0)}
            for p in nearby
            if haversine_m((lat, lon), (p["lat"], p["lon"])) <= 350.0
        ]
        out = {
            **rev,
            "heading_deg": round(float(heading), 1) if heading is not None else None,
            "speed_mps": round(float(speed_mps), 2) if speed_mps is not None else None,
            "nearby_landmarks": landmarks,
        }
        return out


__all__ = ["MapboxMCPClient"]
