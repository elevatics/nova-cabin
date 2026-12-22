"""Declarative surface routing & dynamic AutoToolsetCoordinator across Layer 1 and A2A peers."""
from __future__ import annotations

import json
import logging
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..dspy_modules import load_compiled_instructions
from ..trt_broker.oneshot import ROUTER_SCHEMA, trt_chat_json_sync

log = logging.getLogger("orchestration.router")

_ROUTING_PATH = Path(__file__).with_name("surface_routing.json")

_DOMAIN_KEYWORDS: dict[str, re.Pattern[str]] = {
    "vehicle": re.compile(
        r"\b(ac|air|temp|climate|heat|heater|seat|fan|window|sunroof|light|battery|range|tire|diagnostic|volume|music|car|cabin|"
        r"doors?|tailgate|trunk|mirrors?|wipers?|lights?|indicators?|brakes?|tires?|odometer|toll|display|fuel|"
        r"steering|windows|seats|headlights?|defrost|hvac|gear|child lock|seat belt|turn signal|drive mode)\b",
        re.IGNORECASE,
    ),
    "navigation": re.compile(
        r"\b(nav|navigate|route|drive|directions?|traffic|map|gps|where am i|near|nearby|charger|ev|supercharger|stop|waypoint|home|work|office|school|eta|detour|3d|overview|north)\b",
        re.IGNORECASE,
    ),
    "workspace_read": re.compile(
        r"\b(mail|email|gmail|inbox|message|calendar|schedule|meeting|event|agenda|drive|doc|docs|document|file|folder|task|tasks|todo|workspace|brief|contact|contacts|people|draft|cc|bcc|reply|compose)\b",
        re.IGNORECASE,
    ),
    "workspace_write": re.compile(
        r"\b(create|schedule|book|set up|add|remind|reminder|reminders|meet|meeting|invite|send|reply|respond|cancel|delete|reschedule|move|complete|mark|task|todo|email|mail|draft)\b",
        re.IGNORECASE,
    ),
    "commerce": re.compile(
        r"\b(order|buy|food|coffee|menu|cart|checkout|pay|card|wallet|purchase|shop|store|restaurant|delivery)\b",
        re.IGNORECASE,
    ),
}


def load_surface_routing(path: Path | None = None) -> dict[str, Any]:
    target = path or _ROUTING_PATH
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "domains": {}, "a2a_backends": {}}


def _router_messages(instructions: str, utterance: str, cockpit_state: str, valid_domains: set[str]) -> list[dict]:
    avail = ", ".join(sorted(valid_domains))
    return [
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": (
                f"utterance: {utterance}\n"
                f"cockpit_state: {cockpit_state}\n"
                f"available_domains: {avail}\n"
                'Reply as JSON with a "domains" string or list.'
            ),
        },
    ]


def _trt_route_domains(
    instructions: str,
    utterance: str,
    cockpit_state: str,
    cfg: Any,
    valid_domains: set[str],
) -> set[str] | None:
    """Route on the TRT router engine with guided JSON; None when the daemon fails or names no valid domain."""
    parsed = trt_chat_json_sync(
        cfg,
        _router_messages(instructions, utterance, cockpit_state, valid_domains),
        schema=ROUTER_SCHEMA,
        lane="voice_rt",
        max_tokens=160,
        timeout_s=1.5,
    )
    items = (parsed or {}).get("domains")
    if not isinstance(items, list):
        return None
    return {d for d in (str(x).strip().lower() for x in items) if d in valid_domains} or None


def _ollama_route_domains(
    instructions: str,
    utterance: str,
    cockpit_state: str,
    cfg: Any,
    valid_domains: set[str],
) -> set[str] | None:
    """Invoke local Ollama ``bonsai-2`` with compiled ``tool_router.json`` prompt; None on failure."""
    model = str(cfg.get("OLLAMA_ROUTER_MODEL", "bonsai-2:latest") or "bonsai-2:latest").strip()
    base = cfg.ollama_base_url() if hasattr(cfg, "ollama_base_url") else "http://127.0.0.1:11434"
    payload = {
        "model": model,
        "messages": _router_messages(instructions, utterance, cockpit_state, valid_domains),
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 160,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if not content:
            return None
        m = re.search(r"\{[\s\S]*\}", content)
        raw_domains: Any = json.loads(m.group(0)).get("domains") if m else content
        items = raw_domains if isinstance(raw_domains, list) else str(raw_domains or "").replace("|", ",").split(",")
        parsed = {str(x).strip().lower() for x in items if str(x).strip().lower() in valid_domains}
        return parsed or None
    except Exception as exc:  # noqa: BLE001
        log.debug("DSPy Ollama tool router skipped: %s", exc)
        return None


class AutoToolsetCoordinator:
    """Selects active foreground tool schemas dynamically from utterance + live cockpit state.

    Guarantees that:
    - Core + Gateway task/delegation tools (``agent_deep``, ``agent_research``,
      ``agent_task_*``, ``respond_permission``, etc.) are always available.
    - When the utterance or live cockpit state (active navigation, open cart, running jobs)
      indicates specific domains, matching toolsets are attached cleanly without bloating prompts.
    - When intent is open/ambiguous (no strong domain signal), uses optional compiled DSPy router
      (when Ollama is active) or exposes all schemas so tool recall is never hurt.
    """

    def __init__(
        self,
        routing: dict[str, Any] | None = None,
        *,
        llm_router_fn: Callable[[str, str, str], set[str] | None] | None = None,
    ) -> None:
        self.routing = routing or load_surface_routing()
        self._llm_router_fn = llm_router_fn
        domains = self.routing.get("domains") or {}
        self._by_domain: dict[str, set[str]] = {
            name: set(cfg.get("tools") or [])
            for name, cfg in domains.items()
            if isinstance(cfg, dict)
        }
        self._tool_to_domain: dict[str, str] = {}
        for dom, names in self._by_domain.items():
            for n in names:
                self._tool_to_domain[n] = dom

    def active_domains(self, user_text: str, engine=None) -> set[str]:
        matched: set[str] = {"core", "gateway_contract"}
        text = (user_text or "").strip()
        hits = 0
        for domain, rx in _DOMAIN_KEYWORDS.items():
            if rx.search(text):
                matched.add(domain)
                hits += 1
        if "workspace_read" in matched:
            matched.add("workspace_write")           # "put it on my calendar" reads, then writes

        # Include live state-active domains regardless of exact wording (follow-up turns).
        state_flags: list[str] = []
        if engine is not None:
            if getattr(engine, "nav_open", False) or getattr(getattr(getattr(engine, "nav", None), "agent", None), "active", False):
                matched.add("navigation")
                state_flags.append("nav_active")
            shop = getattr(engine, "shop", None)
            if shop is not None and (getattr(shop, "co", None) is not None or getattr(shop, "place", None) is not None):
                matched.add("commerce")
                state_flags.append("cart_active")
            pay = getattr(engine, "payment", None)
            if pay is not None and getattr(pay, "co", None) is not None:
                matched.add("commerce")
                state_flags.append("payment_active")

        if hits == 0 and text:
            cfg = getattr(engine, "cfg", None) if engine is not None else None
            cockpit_state = ", ".join(state_flags) if state_flags else "idle"
            instructions = load_compiled_instructions("tool_router")
            if instructions:
                if self._llm_router_fn is not None:
                    routed = self._llm_router_fn(instructions, text, cockpit_state)
                    valid_routed = {d for d in (routed or set()) if d in self._by_domain}
                    if valid_routed:
                        matched.update(valid_routed)
                        return matched
                elif (
                    cfg is not None
                    and str(cfg.get("LLM_PROVIDER", "")).lower() == "trt_edgellm"
                    and (not hasattr(cfg, "flag") or cfg.flag("DSPY_ROUTER_ENABLED", True))
                ):
                    routed = _trt_route_domains(instructions, text, cockpit_state, cfg, set(self._by_domain.keys()))
                    if routed:
                        matched.update(routed)
                        return matched
                elif cfg is not None and (
                    str(cfg.get("LLM_PROVIDER", "")).lower() == "ollama" or str(cfg.get("OLLAMA_ROUTER_MODEL", ""))
                ) and (not hasattr(cfg, "flag") or cfg.flag("DSPY_ROUTER_ENABLED", True)):
                    routed = _ollama_route_domains(instructions, text, cockpit_state, cfg, set(self._by_domain.keys()))
                    if routed:
                        matched.update(routed)
                        return matched

        # Ambiguous conversational turn -> keep all foreground tools available for 100% recall.
        if hits == 0:
            matched.update(self._by_domain.keys())
        return matched

    def select_schemas(self, schemas: list[dict], user_text: str, engine=None) -> list[dict]:
        if not schemas:
            return []
        active = self.active_domains(user_text, engine=engine)
        out: list[dict] = []
        for s in schemas:
            name = str((s.get("function") or {}).get("name") or "")
            dom = self._tool_to_domain.get(name)
            # Any plugin-registered tool not listed in static surface_routing stays exposed.
            if dom is None or dom in active:
                out.append(s)
        return out or list(schemas)

    def match_a2a_peers(self, objective: str, mesh=None) -> list[str]:
        """Rank registered A2A peer agent IDs whose AgentCard skills match ``objective``."""
        text = (objective or "").lower()
        scores: list[tuple[int, str]] = []
        if mesh is not None:
            for card in mesh.list_cards():
                score = sum(
                    1
                    for sk in card.skills
                    for tag in sk.tags
                    if tag.lower() in text
                )
                if score > 0:
                    scores.append((score, card.id))
        else:
            for peer_id, tags in (self.routing.get("a2a_backends") or {}).items():
                score = sum(1 for t in tags if str(t).lower() in text)
                if score > 0:
                    scores.append((score, peer_id))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [pid for _, pid in scores]


__all__ = ["AutoToolsetCoordinator", "load_surface_routing"]
