"""Tool classes and the gate every tool call passes in fixed code.

T0 read or lookup. T1 UI only (opens or closes a card, moves a flow step). T2 changes state: climate, navigation,
cart, a checkout request, or a Google action that still needs the spoken yes. T3 and T4 move money or change account
or security settings with no later fixed-code confirmation; they need a confirm no older than ``CONFIRM_MAX_AGE_S``.
T5 is never allowed, and is what an unlisted tool gets.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable

log = logging.getLogger("guard")

CONFIRM_MAX_AGE_S = 120.0

TOOL_CLASS: dict[str, str] = {
    # reads and lookups
    "plan_trip": "T0", "find_places": "T0", "web_search": "T0", "get_current_location": "T0",
    "get_datetime": "T0", "get_weather": "T0", "vehicle_status": "T0",
    "shop_find_places": "T0", "shop_view_cart": "T0", "pay_list_cards": "T0",
    "agent_time": "T0", "agent_research": "T0", "cabin_presence_get": "T0", "cabin_scene_ask": "T0",
    "vss_get_signals": "T0", "vss_diagnostics": "T0",
    "mapbox_search_places": "T0", "mapbox_directions": "T0",
    "exa_search": "T0", "tavily_search": "T0", "tavily_extract": "T0", "fetch_page": "T0",
    "sales_purchase_history": "T0", "openrouter_credits_get": "T0",
    "workspace_connectors_status": "T0", "workspace_check_existing": "T0",
    "gmail_inbox_read": "T0", "calendar_agenda_read": "T0",
    "drive_files_read": "T0", "tasks_list_read": "T0", "contacts_read": "T0",
    "mapbox_ground_location": "T0", "nav_corridor_search": "T0",
    "mapbox_corridor_pois": "T0", "mapbox_isochrone": "T0",
    "agent_task_status": "T0",
    "memory_recall": "T0", "knowledge_search": "T0", "vlm_cabin_ask": "T0", "decision_assess": "T0",
    # UI only: opens a card, or moves a flow along without changing anything outside it
    "shop_open_place": "T1", "research_open_brief": "T1", "workspace_request_connect": "T1",
    "ui_open_vehicle_panel": "T1", "ui_dismiss_card": "T1", "nav_set_view": "T1",
    "confirm_navigation": "T1", "set_destination": "T1", "change_destination": "T1", "cancel_navigation": "T1",
    "back_to_cart": "T1", "cancel_order": "T1", "cancel_checkout": "T1",
    # state changes (DriveAuth and the spoken-yes gate still run after these)
    "navigate_to": "T2", "nav_add_stop": "T2", "mapbox_multi_stop_route": "T2", "set_climate": "T2",
    "vss_set_feature": "T2", "vss_set_hvac": "T2", "vss_set_aperture": "T2", "vss_set_lights": "T2", "vss_set_media": "T2",
    "shop_add_to_cart": "T2", "shop_set_qty": "T2", "shop_remove": "T2", "shop_clear_cart": "T2",
    "shop_request_checkout": "T2", "start_checkout": "T2", "approve_payment": "T2", "change_card": "T2",
    "confirm_destination": "T2",
    "research_steer": "T2", "research_cancel": "T2", "workspace_export_research_doc": "T2",
    "gmail_draft_create": "T2", "gmail_draft_read": "T0", "gmail_draft_update": "T2",
    "calendar_event_create": "T2", "calendar_event_update": "T2", "calendar_event_delete": "T2",
    "tasks_create": "T2", "tasks_complete": "T2", "gmail_send": "T2", "gmail_reply": "T2",
    "agent_task_update": "T2", "agent_task_cancel": "T2", "respond_permission": "T2",
    "agent_workspace": "T2", "agent_nav": "T2", "agent_sales": "T2", "agent_vehicle": "T2", "agent_deep": "T2",
    "memory_remember": "T2", "memory_forget": "T2", "cabin_snapshot_remember": "T2",
}

GOOGLE_SERVICES = ("gmail", "calendar", "drive", "docs", "tasks", "chat", "sheets", "slides", "contacts", "people")
_GOOGLE_CLASS = {"read": "T0", "outward": "T2", "destructive": "T5", "never": "T5"}


def tool_class(tool: str) -> str:
    """The class of a tool name. Workspace tools (``<service>_<tool>``) follow the Google toolkit's own policy;
    anything unlisted is T5."""
    found = TOOL_CLASS.get(tool)
    if found:
        return found
    service, _, rest = tool.partition("_")
    if service in GOOGLE_SERVICES and rest:
        from ..google.toolkit import classify
        kind = classify(rest)
        if kind:
            return _GOOGLE_CLASS[kind]
    return "T5"


def gate_check(tool: str, *, tainted: bool, confirmed_age_s: float | None) -> tuple[bool, str]:
    """Whether ``tool`` may run now, and why not."""
    cls = tool_class(tool)
    if cls in ("T0", "T1"):
        return True, ""
    if cls == "T5":
        return False, f"{tool} is not allowed"
    if tainted:
        return False, f"{tool} is blocked in a turn that read untrusted content"
    if cls in ("T3", "T4") and (confirmed_age_s is None or confirmed_age_s > CONFIRM_MAX_AGE_S):
        return False, f"{tool} needs a fresh confirmation"
    return True, ""


class Guard:
    """Per-engine state for the gate: whether this turn has read untrusted content, and when the driver last confirmed."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.tainted = False
        self._confirmed_at: float | None = None

    def begin_turn(self) -> None:
        self.tainted = False

    def mark_tainted(self) -> None:
        self.tainted = True

    def confirm(self) -> None:
        self._confirmed_at = self._clock()

    def confirmed_age_s(self) -> float | None:
        return None if self._confirmed_at is None else self._clock() - self._confirmed_at

    def check(self, tool: str) -> tuple[bool, str]:
        ok, why = gate_check(tool, tainted=self.tainted, confirmed_age_s=self.confirmed_age_s())
        if not ok:
            log.warning("tool blocked: %s (%s)", tool, tool_class(tool))
        return ok, why
