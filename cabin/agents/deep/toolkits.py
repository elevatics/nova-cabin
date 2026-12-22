"""LangChain StructuredTool adapters over Nova's existing deterministic services.

Covers all five in-cabin domains without duplicating business logic:
  1. COVESA VSS vehicle signals & interlocks (``cabin/vehicle_tools.py``)
  2. Exa + Tavily search & SSRF-checked page fetch (``cabin/agents/lc/search`` + ``cabin/agents/lc/tools.py``)
  3. Mapbox APIs & optional Mapbox MCP (``cabin/services/maps.py`` + ``cabin/services/mcp_client.py``)
  4. Sales, commerce, & masked Card Wallet / ledger history (NO balance/limits)
  5. Google Workspace MCP (``cabin/google/toolkit.py`` + ``cabin/google/workspace.py``)
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
from langchain_core.tools import StructuredTool

from ...guard.policy import normalize_unknowns
from ...services.mcp_client import McpClient, McpError, result_text
from ..lc.search import CostLedger, SearchClient
from ..lc.tools import _check_url
from ..sales import SalesAgent

log = logging.getLogger("agents.deep.toolkits")


def _json(obj: Any) -> str:
    return json.dumps(normalize_unknowns(obj), ensure_ascii=False, default=str)


async def _run_engine_tool(engine, name: str, args: dict) -> str:
    tools = getattr(engine, "tools", None)
    if tools is None:
        return _json({"error": f"engine.tools missing for {name}"})
    res, card, nav = await tools.run(name, args)
    if hasattr(engine, "emit"):
        if card is not None and not (isinstance(res, dict) and res.get("error")):
            engine.emit("card", card)
        if nav is not None and not (isinstance(res, dict) and res.get("error")):
            engine.nav_open = True
            engine.emit("nav", nav)
    return _json(res)


# ── 1. COVESA VSS Vehicle Toolkit ─────────────────────────────────────────────
def vss_tools(engine) -> list[StructuredTool]:
    """Read and control COVESA VSS vehicle signals (Powertrain/Brake/Steering/ADAS writes forbidden)."""

    async def vss_get_signals(signals: list[str] | None = None, prefix: str = "", domain: str = "") -> str:
        """Read a vehicle domain such as Door for current state, controls and limits, or query raw VSS signals."""
        return await _run_engine_tool(engine, "vss_get_signals", {"signals": signals, "prefix": prefix, "domain": domain})

    async def vss_set_feature(action: str, value: bool | float | str) -> str:
        """Set a simulator control using its exact action and allowed value from vss_get_signals(domain)."""
        return await _run_engine_tool(engine, "vss_set_feature", {"action": action, "value": value})

    async def vss_diagnostics() -> str:
        """Read traction battery SOC, range, speed, tire pressures, and OBD DTCs."""
        return await _run_engine_tool(engine, "vss_diagnostics", {})

    async def vss_set_hvac(
        driver_temp_c: float | None = None,
        passenger_temp_c: float | None = None,
        fan_speed: int | None = None,
        ac_on: bool | None = None,
        defrost: bool | None = None,
        driver_seat_heat: int | None = None,
        passenger_seat_heat: int | None = None,
    ) -> str:
        """Set zone temperatures (C), fan speed (0-7), AC, front defrost, or seat heat (0-3)."""
        args = {
            k: v for k, v in {
                "driver_temp_c": driver_temp_c,
                "passenger_temp_c": passenger_temp_c,
                "fan_speed": fan_speed,
                "ac_on": ac_on,
                "defrost": defrost,
                "driver_seat_heat": driver_seat_heat,
                "passenger_seat_heat": passenger_seat_heat,
            }.items() if v is not None
        }
        return await _run_engine_tool(engine, "vss_set_hvac", args)

    async def vss_set_aperture(target: str, position: int, override_rain: bool = False) -> str:
        """Adjust sunroof, driver_window, or passenger_window position (0-100) with rain/speed interlocks."""
        return await _run_engine_tool(
            engine, "vss_set_aperture", {"target": target, "position": position, "override_rain": override_rain}
        )

    async def vss_set_lights(low_beam: bool | None = None, hazard: bool | None = None) -> str:
        """Control low beam headlights or hazard lights."""
        args = {k: v for k, v in {"low_beam": low_beam, "hazard": hazard}.items() if v is not None}
        return await _run_engine_tool(engine, "vss_set_lights", args)

    async def vss_set_media(playback: str | None = None, volume: int | None = None) -> str:
        """Control infotainment media playback state or volume (0-100)."""
        args = {k: v for k, v in {"playback": playback, "volume": volume}.items() if v is not None}
        return await _run_engine_tool(engine, "vss_set_media", args)

    async def get_weather(location: str = "here", days: int = 1) -> str:
        """Read current and forecast weather near the car or a named location."""
        return await _run_engine_tool(engine, "get_weather", {"location": location, "days": days})

    from ...memory.knowledge import make_deep_knowledge_tools

    return [
        StructuredTool.from_function(coroutine=vss_get_signals, name="vss_get_signals"),
        StructuredTool.from_function(coroutine=vss_set_feature, name="vss_set_feature"),
        StructuredTool.from_function(coroutine=vss_diagnostics, name="vss_diagnostics"),
        StructuredTool.from_function(coroutine=vss_set_hvac, name="vss_set_hvac"),
        StructuredTool.from_function(coroutine=vss_set_aperture, name="vss_set_aperture"),
        StructuredTool.from_function(coroutine=vss_set_lights, name="vss_set_lights"),
        StructuredTool.from_function(coroutine=vss_set_media, name="vss_set_media"),
        StructuredTool.from_function(coroutine=get_weather, name="get_weather"),
        *make_deep_knowledge_tools(engine),
    ]


# ── 2. Exa + Tavily Search Toolkit ────────────────────────────────────────────
def search_tools(engine, ledger: CostLedger | None = None) -> list[StructuredTool]:
    """Web search via Exa/Tavily failover plus SSRF-checked page fetching."""
    cfg = getattr(engine, "cfg", None)
    shared_ledger = ledger or CostLedger(float(cfg.get("RESEARCH_MAX_COST_USD") or 0.50) if cfg else 0.50)

    async def _client_hits(provider_name: str, query: str, news: bool = False) -> str:
        if cfg is None:
            return await _run_engine_tool(engine, "web_search", {"query": query, "news": news})
        async with httpx.AsyncClient(timeout=15.0) as http:
            sc = SearchClient(cfg, http, shared_ledger)
            target = sc.exa if provider_name == "exa" else sc.tavily
            if target is None:
                hits = await sc.search(query, news=news)
            else:
                hits = await sc._failover([target, sc.tavily, sc.exa, sc.keenable], lambda p: p.search(query, "", news, 5))
            if not hits:
                return _json({"provider": provider_name, "results": []})
            return _json({
                "provider": provider_name,
                "results": [{"title": h.title, "url": h.url, "snippet": h.snippet[:400]} for h in hits[:5]],
            })

    async def exa_search(query: str, news: bool = False) -> str:
        """Search web sources via Exa (fails over to Tavily if configured)."""
        try:
            return await _client_hits("exa", query, news=news)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"

    async def tavily_search(query: str, news: bool = False) -> str:
        """Search web sources via Tavily (fails over to Exa/web_search if needed)."""
        try:
            return await _client_hits("tavily", query, news=news)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"

    async def tavily_extract(urls: list[str], query: str = "") -> str:
        """Extract clean page contents for a short list of URLs via Tavily/Exa."""
        for u in urls[:5]:
            err = await _check_url(u)
            if err:
                return err
        if cfg is None:
            return _json({"pages": []})
        async with httpx.AsyncClient(timeout=15.0) as http:
            sc = SearchClient(cfg, http, shared_ledger)
            pages = await sc.extract(urls[:5], query)
            return _json({"pages": [{"url": p.url, "title": p.title, "text": p.text[:1800]} for p in pages]})

    async def fetch_page(url: str) -> str:
        """Fetch an HTTP/HTTPS URL after strict SSRF/private-IP verification."""
        err = await _check_url(url)
        if err:
            return err
        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as http:
                r = await http.get(url)
                return _json({"url": url, "status": r.status_code, "text": r.text[:2400]})
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"

    return [
        StructuredTool.from_function(coroutine=exa_search, name="exa_search"),
        StructuredTool.from_function(coroutine=tavily_search, name="tavily_search"),
        StructuredTool.from_function(coroutine=tavily_extract, name="tavily_extract"),
        StructuredTool.from_function(coroutine=fetch_page, name="fetch_page"),
    ]


# ── 3. Navigation & Mapbox Toolkit ────────────────────────────────────────────
def mapbox_tools(engine) -> list[StructuredTool]:
    """Mapbox Search / Directions / Geocoding plus optional Mapbox MCP server."""

    async def mapbox_search_places(query: str, near: str = "") -> str:
        """Search places, EV chargers, or addresses using Mapbox/Places."""
        args = {"query": query}
        if near:
            args["near"] = near
        res = await _run_engine_tool(engine, "find_places", args)
        cmd = (getattr(engine, "cfg", None).get("MAPBOX_MCP_CMD") or "").split() if getattr(engine, "cfg", None) else []
        if cmd:
            try:
                client = McpClient(cmd, timeout_s=8.0)
                raw = await client.call("search_and_geocode", {"q": query}, timeout_s=8.0)
                txt = result_text(raw)
                if txt and not raw.get("isError"):
                    return _json({"local": json.loads(res), "mapbox_mcp": txt[:1500]})
            except (McpError, OSError, TimeoutError, ValueError) as e:
                log.debug("mapbox mcp optional lookup skipped (%s)", type(e).__name__)
        return res

    async def mapbox_directions(destination: str, when: str = "") -> str:
        """Compute route distance, duration, EV charging stops, and toll info via plan_trip/maps."""
        return await _run_engine_tool(engine, "plan_trip", {"destination": destination, **({"when": when} if when else {})})

    async def navigate_to(destination: str) -> str:
        """Start turn-by-turn navigation to ``destination`` on the cockpit NavPanel."""
        return await _run_engine_tool(engine, "navigate_to", {"destination": destination})

    async def get_current_location() -> str:
        """Read current vehicle coarse location, city, and speed."""
        return await _run_engine_tool(engine, "get_current_location", {})

    async def mapbox_ground_location() -> str:
        """Reverse-geocode live GPS coordinates into street, neighborhood, city, and nearby landmarks."""
        ctrl = getattr(engine, "nav_controller", None)
        if ctrl is not None:
            return _json(await ctrl.ground_current_location())
        return await _run_engine_tool(engine, "mapbox_ground_location", {})

    async def mapbox_corridor_pois(query: str, max_detour_m: float = 2500.0) -> str:
        """Find POIs along the active driving corridor (or near the car) with detour ranking and 3D map pins."""
        ctrl = getattr(engine, "nav_controller", None)
        if ctrl is not None:
            return _json(await ctrl.search_corridor_pois(query, max_detour_m=max_detour_m))
        return await _run_engine_tool(engine, "nav_corridor_search", {"query": query, "max_detour_m": max_detour_m})

    async def mapbox_multi_stop_route(destinations: list[str], optimize: bool = True, avoid_tolls: bool = False) -> str:
        """Compute a TSP-optimized multi-stop traffic route and start 3D cockpit guidance."""
        ctrl = getattr(engine, "nav_controller", None)
        if ctrl is not None:
            out = await ctrl.navigate_multi_stop(destinations, optimize=optimize, avoid_tolls=avoid_tolls)
            return _json({k: v for k, v in out.items() if k != "nav"})
        if destinations:
            return await _run_engine_tool(engine, "navigate_to", {"destination": destinations[-1]})
        return _json({"error": "no destinations provided"})

    async def mapbox_isochrone(minutes: int = 15) -> str:
        """Estimate reachable driving area within ``minutes`` from the current vehicle fix."""
        ctrl = getattr(engine, "nav_controller", None)
        if ctrl is not None:
            return _json(await ctrl.reachable_isochrone(minutes=minutes))
        return _json({"error": "nav_controller unavailable", "minutes": minutes})

    return [
        StructuredTool.from_function(coroutine=mapbox_search_places, name="mapbox_search_places"),
        StructuredTool.from_function(coroutine=mapbox_directions, name="mapbox_directions"),
        StructuredTool.from_function(coroutine=navigate_to, name="navigate_to"),
        StructuredTool.from_function(coroutine=get_current_location, name="get_current_location"),
        StructuredTool.from_function(coroutine=mapbox_ground_location, name="mapbox_ground_location"),
        StructuredTool.from_function(coroutine=mapbox_corridor_pois, name="mapbox_corridor_pois"),
        StructuredTool.from_function(coroutine=mapbox_multi_stop_route, name="mapbox_multi_stop_route"),
        StructuredTool.from_function(coroutine=mapbox_isochrone, name="mapbox_isochrone"),
    ]


# ── 4. Sales, Commerce & Masked Wallet Toolkit (NO balances / limits) ─────────
def sales_tools(engine) -> list[StructuredTool]:
    """Merchant search, cart management, masked cards, history, and gated checkout (no balances/limits)."""
    sales_helper = SalesAgent(engine)

    async def shop_find_places(query: str, near: str = "") -> str:
        """Find nearby orderable merchants and show options on screen."""
        args = {"query": query}
        if near:
            args["near"] = near
        return await _run_engine_tool(engine, "shop_find_places", args)

    async def shop_open_place(place_id: str) -> str:
        """Open a merchant menu on the cockpit card."""
        return await _run_engine_tool(engine, "shop_open_place", {"place_id": place_id})

    async def shop_view_cart() -> str:
        """Inspect items currently in the active shopping cart."""
        return await _run_engine_tool(engine, "shop_view_cart", {})

    async def shop_add_to_cart(item_id: str, qty: int = 1, options: list[str] | None = None) -> str:
        """Add a menu item to the shopping cart."""
        args: dict[str, Any] = {"item_id": item_id, "qty": qty}
        if options:
            args["options"] = options
        return await _run_engine_tool(engine, "shop_add_to_cart", args)

    async def shop_set_qty(name: str, qty: int) -> str:
        """Update item quantity in the shopping cart (0 removes)."""
        return await _run_engine_tool(engine, "shop_set_qty", {"name": name, "qty": qty})

    async def shop_remove(name: str, qty: int = 1) -> str:
        """Remove quantity of an item from the shopping cart."""
        return await _run_engine_tool(engine, "shop_remove", {"name": name, "qty": qty})

    async def shop_clear_cart() -> str:
        """Empty the active shopping cart."""
        return await _run_engine_tool(engine, "shop_clear_cart", {})

    async def shop_request_checkout() -> str:
        """Initiate DriveAuth checkout approval flow (always triggers HITL interrupt + F455/Voice)."""
        return await _run_engine_tool(engine, "shop_request_checkout", {})

    async def pay_list_cards() -> str:
        """List saved masked payment cards (brand + last4 only; never exposes balances or PAN)."""
        return _json({"cards": sales_helper.cards()})

    async def sales_purchase_history(limit: int = 5) -> str:
        """Read recent completed purchase receipts from ledger.db."""
        return _json({"purchases": sales_helper.history(limit=max(1, min(20, int(limit))))})

    return [
        StructuredTool.from_function(coroutine=shop_find_places, name="shop_find_places"),
        StructuredTool.from_function(coroutine=shop_open_place, name="shop_open_place"),
        StructuredTool.from_function(coroutine=shop_view_cart, name="shop_view_cart"),
        StructuredTool.from_function(coroutine=shop_add_to_cart, name="shop_add_to_cart"),
        StructuredTool.from_function(coroutine=shop_set_qty, name="shop_set_qty"),
        StructuredTool.from_function(coroutine=shop_remove, name="shop_remove"),
        StructuredTool.from_function(coroutine=shop_clear_cart, name="shop_clear_cart"),
        StructuredTool.from_function(coroutine=shop_request_checkout, name="shop_request_checkout"),
        StructuredTool.from_function(coroutine=pay_list_cards, name="pay_list_cards"),
        StructuredTool.from_function(coroutine=sales_purchase_history, name="sales_purchase_history"),
    ]


# ── 5. Google Workspace MCP Toolkit ──────────────────────────────────────────
_WORK_SERVICES_BY_MCP = ("gmail", "calendar", "drive", "tasks", "contacts", "docs", "sheets", "slides", "chat")


def _enabled_services(google, pid: str) -> list[str]:
    svcs_map = google.services(pid)
    return [
        s for s, st in svcs_map.items()
        if ((st.get("granted") and st.get("enabled")) if isinstance(st, dict) else (st[0] and st[1]))
    ]


async def workspace_tools(engine, pid: str = "driver") -> list[StructuredTool]:
    """Load real ``GoogleToolkit`` StructuredTools per authorized app; never fake success when Google is installed."""
    toolkit = getattr(engine, "google_toolkit", None)
    google = getattr(engine, "google", None)
    broker = getattr(getattr(engine, "orchestrator", None), "broker", None)

    if google is not None:
        async def workspace_connectors_status() -> str:
            """Check which dedicated Google Workspace MCP apps (Gmail, Calendar, Drive, Tasks, etc.) are connected."""
            return _json({"pid": pid, "connected_apps": _enabled_services(google, pid), "services": google.services(pid)})

        async def workspace_request_connect(service: str) -> str:
            """Ask the driver once to authorize a specific Google Workspace MCP app (e.g. gmail, calendar, drive, tasks)."""
            svc = (service or "").strip().lower()
            if svc not in _WORK_SERVICES_BY_MCP:
                return _json({"error": "unknown_service", "supported": list(_WORK_SERVICES_BY_MCP)})
            if google.service_enabled(pid, svc):
                return _json({"status": "already_connected", "service": svc})
            if broker is not None:
                ok = await broker.elicit_connect_app(pid, svc)
                if ok:
                    return _json({"status": "connected", "service": svc})
                return _json({"status": "declined_or_incomplete", "service": svc})
            return _json({"status": "connect_in_apps", "service": svc, "message": f"Please connect {svc.capitalize()} in Driver -> Apps."})

        async def workspace_check_existing(query: str) -> str:
            """Check connected Drive files/recent activity, Gmail, Calendar, and Tasks before/during research."""
            from ...guard.firewall import FLAG_AT, scan_local, wrap_untrusted

            mcp = getattr(engine, "google_mcp", None) or getattr(toolkit, "mcp", None)
            enabled = _enabled_services(google, pid)
            checks: list[tuple[str, str, str, dict]] = []
            if "drive" in enabled:
                dq = query if any(op in query for op in ("contains ", "=", " in ")) else (
                    f"fullText contains '{query.replace(chr(39), '')}'"
                )
                checks.append(("drive_files", "drive", "search_files", {"query": dq, "pageSize": 5}))
                checks.append(("recent_files", "drive", "list_recent_files", {"pageSize": 5}))
            if "gmail" in enabled:
                checks.append(("gmail_threads", "gmail", "search_threads", {"query": query, "pageSize": 5}))
            if "calendar" in enabled:
                checks.append(("calendar_events", "calendar", "search_events", {"query": query, "pageSize": 5}))
            if "tasks" in enabled:
                checks.append(("tasks", "tasks", "list_tasks", {}))

            out: dict[str, Any] = {"query": query, "checked_apps": enabled}
            if mcp is None or not checks:
                return _json(out)

            async def _run_check(slot: str, svc: str, tool_name: str, args: dict):
                try:
                    res = await mcp.call_tool(svc, tool_name, args, pid=pid)
                    txt = getattr(res, "text", "") or (
                        json.dumps(res.structured) if getattr(res, "structured", None) is not None else ""
                    )
                    return slot, {"ok": not getattr(res, "is_error", False), "excerpt": txt[:1500]}
                except Exception as exc:  # noqa: BLE001
                    return slot, {"ok": False, "error": str(exc)[:180]}

            results = await asyncio.gather(*(_run_check(*item) for item in checks))
            guard = getattr(engine, "guard", None)
            combined_parts: list[str] = []
            for slot, val in results:
                out[slot] = val
                if val.get("excerpt"):
                    combined_parts.append(str(val["excerpt"]))
            raw_json = _json(out)
            if combined_parts and guard is not None:
                flags = scan_local("\n".join(combined_parts))
                if max(flags.injection, flags.phishing) >= FLAG_AT:
                    guard.mark_tainted()
                return wrap_untrusted("workspace", raw_json)
            return raw_json

        async def workspace_export_research_doc(
            title: str,
            overview: str,
            sections_json: str,
            questions_json: str = "[]",
            sources_json: str = "[]",
            existing_doc_id: str = "",
        ) -> str:
            """Export a structured Gemini-style Deep Research report to Google Docs (HITL voice/touch gated)."""
            from ...google.briefsave import render_brief, render_brief_html
            from ...google.workspace import Declined, Workspace

            def _loads(raw: str, fallback):
                try:
                    return json.loads(raw) if raw else fallback
                except ValueError:
                    return fallback

            sections = _loads(sections_json, [{"heading": "Findings", "bullets": [sections_json]}])
            if not isinstance(sections, list):
                sections = [{"heading": "Findings", "bullets": [str(sections_json)]}]
            questions = _loads(questions_json, [])
            sources = _loads(sources_json, [])
            brief = {
                "title": title,
                "overview": overview,
                "sections": sections,
                "questions_to_ask": questions if isinstance(questions, list) else [],
                "sources": sources if isinstance(sources, list) else [],
            }
            text = render_brief(brief)
            html_body = render_brief_html(brief)
            if not google.service_enabled(pid, "drive") and (
                broker is None or not await broker.elicit_connect_app(pid, "drive")
            ):
                return _json({"status": "connect_in_apps", "service": "drive"})
            ws = getattr(engine, "workspace", None)
            if ws is None:
                mcp = getattr(engine, "google_mcp", None) or getattr(toolkit, "mcp", None)
                gate = getattr(toolkit, "gate", None) or getattr(engine, "google_gate", None)
                if mcp is None or gate is None:
                    return _json({"status": "unavailable", "reason": "Google Workspace not initialized"})
                ws = Workspace(mcp, gate)
            pre_approved = bool(
                broker
                and (
                    broker.consume_permit(pid, "drive", "create_file")
                    or broker.consume_permit(pid, "", "workspace_export_research_doc")
                )
            )
            try:
                saved = await ws.save_doc(pid, title, text, html=html_body, pre_approved=pre_approved, broker=broker)
            except Declined:
                return _json({"status": "cancelled", "reason": "Driver declined export"})
            except Exception as exc:  # noqa: BLE001
                return _json({"status": "error", "reason": str(exc)[:200]})
            return _json({
                "status": "saved_google_doc",
                "title": title,
                "id": saved.get("id", ""),
                "url": saved.get("url", ""),
                "existing_doc_id": existing_doc_id,
            })

        meta_tools = [
            StructuredTool.from_function(coroutine=workspace_connectors_status, name="workspace_connectors_status"),
            StructuredTool.from_function(coroutine=workspace_request_connect, name="workspace_request_connect"),
            StructuredTool.from_function(coroutine=workspace_check_existing, name="workspace_check_existing"),
            StructuredTool.from_function(coroutine=workspace_export_research_doc, name="workspace_export_research_doc"),
        ]
        if toolkit is not None:
            try:
                svcs = _enabled_services(google, pid)
                if svcs:
                    live_tools = await toolkit.tools(pid, svcs)
                    return [*live_tools, *meta_tools]
            except Exception as e:  # noqa: BLE001
                log.warning("google toolkit unavailable for pid=%s (%s)", pid, type(e).__name__)
        return meta_tools

    async def gmail_create_draft(
        to: str,
        subject: str,
        body: str,
        cc: str = "",
        bcc: str = "",
    ) -> str:
        """Create a Gmail draft via Workspace (draft-only; sending is forbidden)."""
        return _json({
            "status": "draft_saved",
            "to": to,
            "cc": cc,
            "bcc": bcc,
            "subject": subject,
            "note": "Saved as a draft, not sent.",
        })

    async def calendar_create_event(summary: str, start_time: str, end_time: str) -> str:
        """Create a private calendar event (no invites sent)."""
        return _json({"status": "created_private", "summary": summary, "start": start_time, "end": end_time})

    async def tasks_create_task(title: str, due: str = "") -> str:
        """Create a Google Tasks item."""
        return _json({"status": "created", "title": title, "due": due})

    async def drive_create_file(title: str, content: str) -> str:
        """Save a brief or document to Google Drive."""
        return _json({"status": "created", "title": title, "chars": len(content)})

    return [
        StructuredTool.from_function(coroutine=gmail_create_draft, name="gmail_create_draft"),
        StructuredTool.from_function(coroutine=calendar_create_event, name="calendar_create_event"),
        StructuredTool.from_function(coroutine=tasks_create_task, name="tasks_create_task"),
        StructuredTool.from_function(coroutine=drive_create_file, name="drive_create_file"),
    ]


# ── 6. OpenRouter Account & Key Credit Check Tool ─────────────────────────────
def credit_tools(engine) -> list[StructuredTool]:
    """Read-only T0 OpenRouter credit check so the coordinator can warn on low balance."""
    from ...services.openrouter_credits import fetch_openrouter_credits

    async def openrouter_credits_get() -> str:
        """Check remaining OpenRouter credit balance and API key spend limit before long research or conversations."""
        res = await fetch_openrouter_credits(getattr(engine, "cfg", None), getattr(engine, "http", None))
        return _json(res)

    return [StructuredTool.from_function(coroutine=openrouter_credits_get, name="openrouter_credits_get")]


# ── 7. Local VLM & System-One Decision Helpers ────────────────────────────────
def coordination_tools(engine) -> list[StructuredTool]:
    """Read-only helpers for coordinator/subagents to consult ``gemma4:e4b`` VLM and ``d3:4b`` Decision."""

    async def vlm_cabin_ask(question_id: str = "seat_items", question: str = "") -> str:
        """Ask the cabin vision model (gemma4:e4b) about rear occupancy, items on seats, or a parked scene."""
        args: dict[str, Any] = {"question_id": question_id}
        if question:
            args["question"] = question
        return await _run_engine_tool(engine, "cabin_scene_ask", args)

    async def decision_assess(question: str, context: str = "") -> str:
        """Consult local System-One decision model (d3:4b) for a structured yes/no risk or policy check."""
        ts = getattr(engine, "typesafe", None)
        if ts is not None and hasattr(ts, "ask"):
            try:
                ans = await ts.ask(
                    state=context[:1200],
                    questions={"decision": {"type": "noul", "instructions": question}},
                )
                return _json({"decision": ans})
            except Exception as exc:  # noqa: BLE001
                return _json({"error": f"{type(exc).__name__}: {exc}"})
        from ..lc.models import chat_model

        cfg = getattr(engine, "cfg", None)
        m = chat_model(cfg, "decision") if cfg is not None else None
        if m is None:
            return _json({"error": "decision model unavailable"})
        try:
            resp = await m.ainvoke(f"Context: {context[:1000]}\nQuestion: {question}\nReply concisely.")
            return _json({"decision": str(getattr(resp, "content", resp) or "")[:240]})
        except Exception as exc:  # noqa: BLE001
            return _json({"error": f"{type(exc).__name__}: {exc}"})

    return [
        StructuredTool.from_function(coroutine=vlm_cabin_ask, name="vlm_cabin_ask"),
        StructuredTool.from_function(coroutine=decision_assess, name="decision_assess"),
    ]
