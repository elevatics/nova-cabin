"""Automotive guard, taint, unknown-sentinel, and Policy-as-Code middleware for Deep Agents."""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware, wrap_tool_call
from langchain_core.messages import AIMessage, ToolMessage

from ...guard.classes import Guard
from ...guard.firewall import assess, wrap_untrusted
from ...guard.policy import (
    ResponseObligations,
    TurnOutcomes,
    contains_unknown,
    normalize_unknowns,
)
from ..lc.guards import middleware_for
from ..lc.models import chat_model

log = logging.getLogger("agents.deep.middleware")

EXTERNAL_UNTRUSTED_PREFIXES = (
    "gmail_",
    "chat_",
    "calendar_",
    "tasks_",
    "drive_",
    "docs_",
    "sheets_",
)
EXTERNAL_UNTRUSTED_TOOLS = frozenset({
    "exa_search",
    "tavily_search",
    "tavily_extract",
    "fetch_page",
    "read_pdf",
    "web_search",
})
INTERNAL_HARNESS_TOOLS = frozenset({
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
    "write_todos",
    "task",
})


def _is_external_text_tool(tool_name: str) -> bool:
    return tool_name in EXTERNAL_UNTRUSTED_TOOLS or tool_name.startswith(EXTERNAL_UNTRUSTED_PREFIXES)


def _content_text(msg: Any) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)


def _record_obligations(tool_name: str, args: dict, body_text: str, obligations: ResponseObligations) -> None:
    low = body_text.lower()
    if tool_name == "gmail_create_draft":
        obligations.require("draft_not_sent")
    elif tool_name == "calendar_create_event" and "invite" not in low and not args.get("approved_attendees"):
        obligations.require("calendar_private")
    if tool_name == "vss_set_hvac":
        try:
            parsed = json.loads(body_text)
        except ValueError:
            parsed = {}
        if isinstance(parsed, dict) and parsed.get("temp_split"):
            obligations.require("temp_split")
    if tool_name in ("mapbox_directions", "plan_trip", "navigate_to"):
        try:
            parsed = json.loads(body_text)
        except ValueError:
            parsed = {}
        if isinstance(parsed, dict) and (parsed.get("has_tolls") or parsed.get("tolls")):
            obligations.require("toll_road")
    try:
        parsed_any = json.loads(body_text)
    except ValueError:
        parsed_any = body_text
    if contains_unknown(normalize_unknowns(parsed_any)):
        obligations.require("unknown_data")


def make_guard_middleware(
    guard: Guard,
    obligations: ResponseObligations,
    outcomes: TurnOutcomes,
    *,
    typesafe=None,
    bypass_harness_tools: bool = True,
):
    """Build `@wrap_tool_call` middleware enforcing `T0-T5`, taint lockout, firewall, and obligations."""

    @wrap_tool_call
    async def nova_guard_tool_call(request, handler):
        call = getattr(request, "tool_call", None) or {}
        tool_name = str(call.get("name") or getattr(request, "name", "") or "")
        args = dict(call.get("args") or {})
        call_id = call.get("id") or tool_name

        if not (bypass_harness_tools and tool_name in INTERNAL_HARNESS_TOOLS):
            ok, reason = guard.check(tool_name)
            if not ok:
                outcomes.record(tool_name, str(args.get("target") or tool_name), False, reason)
                return ToolMessage(
                    content=f"BLOCKED: {reason}",
                    tool_call_id=call_id,
                    name=tool_name,
                    status="error",
                )

        result = await handler(request)
        if not isinstance(result, ToolMessage):
            return result

        raw_text = _content_text(result)
        target = str(args.get("destination") or args.get("query") or args.get("to") or tool_name)
        is_err = getattr(result, "status", None) == "error" or raw_text.startswith("ERROR:")

        # Normalize ambiguous strings so callers never synthesize guesses from "unknown"/"n/a".
        try:
            parsed = json.loads(raw_text)
            normalized = normalize_unknowns(parsed)
            if normalized != parsed:
                raw_text = json.dumps(normalized, ensure_ascii=False)
                result = ToolMessage(content=raw_text, tool_call_id=result.tool_call_id, name=result.name, status=result.status)
        except ValueError:
            pass

        if _is_external_text_tool(tool_name) and not is_err and raw_text:
            flags = (await assess([raw_text], typesafe))[0]
            if flags.flagged:
                guard.mark_tainted()
                log.warning("turn tainted by %s reasons=%s", tool_name, flags.reasons)
                fenced = wrap_untrusted(tool_name, raw_text)
                result = ToolMessage(content=fenced, tool_call_id=result.tool_call_id, name=result.name, status=result.status)

        outcomes.record(tool_name, target, not is_err, "" if not is_err else raw_text[:160])
        if not is_err:
            _record_obligations(tool_name, args, raw_text, obligations)
        return result

    return nova_guard_tool_call


class NovaObligationMiddleware(AgentMiddleware):
    """Appends unsatisfied ``ResponseObligations`` onto the assistant's final message."""

    def __init__(self, obligations: ResponseObligations) -> None:
        super().__init__()
        self.obligations = obligations

    def _apply(self, state) -> dict[str, Any] | None:
        if not self.obligations.pending():
            return None
        messages = state.get("messages") or []
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and isinstance(msg.content, str) and not getattr(msg, "tool_calls", None):
                updated = self.obligations.enforce(msg.content)
                if updated != msg.content:
                    return {"messages": [msg.model_copy(update={"content": updated})]}
                return None
        return None

    def after_agent(self, state, runtime) -> dict[str, Any] | None:
        return self._apply(state)

    async def aafter_agent(self, state, runtime) -> dict[str, Any] | None:
        return self._apply(state)


def make_stuck_loop_middleware(max_repeats: int = 3):
    """Build ``@wrap_tool_call`` middleware breaking repeated identical calls or identical tool errors."""
    limit = max(2, int(max_repeats))
    last_call_sig: tuple[str, str] | None = None
    call_repeats = 0
    last_err_sig: tuple[str, str] | None = None
    err_repeats = 0

    @wrap_tool_call
    async def nova_stuck_loop_breaker(request, handler):
        nonlocal last_call_sig, call_repeats, last_err_sig, err_repeats
        call = getattr(request, "tool_call", None) or {}
        tool_name = str(call.get("name") or getattr(request, "name", "") or "")
        args = dict(call.get("args") or {})
        call_id = call.get("id") or tool_name
        args_hash = hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        call_sig = (tool_name, args_hash)

        if call_sig == last_call_sig:
            call_repeats += 1
        else:
            last_call_sig = call_sig
            call_repeats = 1

        if call_repeats >= limit:
            log.warning("stuck-loop breaker triggered on repeated call %s (%dx)", tool_name, call_repeats)
            return ToolMessage(
                content=(
                    f"STUCK_LOOP_BREAKER: Repeated identical call to {tool_name} ({limit}x). "
                    "Stop retrying the same arguments; reflect, use a different tool/approach, "
                    "or give the driver a concise answer explaining what failed."
                ),
                tool_call_id=call_id,
                name=tool_name,
                status="error",
            )

        result = await handler(request)
        if not isinstance(result, ToolMessage):
            return result

        raw_text = _content_text(result)
        is_err = getattr(result, "status", None) == "error" or raw_text.startswith(("ERROR:", "BLOCKED:"))
        if is_err:
            err_sig = (tool_name, raw_text[:120].strip())
            if err_sig == last_err_sig:
                err_repeats += 1
            else:
                last_err_sig = err_sig
                err_repeats = 1
            if err_repeats >= limit:
                log.warning("stuck-loop breaker triggered on repeated error %s (%dx)", tool_name, err_repeats)
                return ToolMessage(
                    content=(
                        f"STUCK_LOOP_BREAKER: Repeated identical error from {tool_name} ({limit}x): "
                        f"{raw_text[:120]}. Stop retrying and switch approach or explain the issue concisely."
                    ),
                    tool_call_id=result.tool_call_id,
                    name=result.name,
                    status="error",
                )
        else:
            last_err_sig = None
            err_repeats = 0
        return result

    return nova_stuck_loop_breaker


def build_middleware(
    cfg,
    guard: Guard,
    obligations: ResponseObligations,
    outcomes: TurnOutcomes,
    ledger=None,
    *,
    role: str = "coordinator",
    enable_todos: bool = True,
    typesafe=None,
) -> list:
    """Assemble Nova deterministic middleware + Deep Agents optional todo planning."""
    from ..lc.pipeline import BudgetStop

    mw: list = [
        make_guard_middleware(guard, obligations, outcomes, typesafe=typesafe),
        NovaObligationMiddleware(obligations),
        make_stuck_loop_middleware(),
    ]
    if ledger is not None:
        mw.append(BudgetStop(ledger))

    try:
        fallback = chat_model(cfg, "fallback")
    except Exception:  # noqa: BLE001
        fallback = None

    mw.extend(middleware_for(cfg, role if role in ("planner", "worker", "verifier", "writer") else "worker", fallback=fallback))
    if enable_todos:
        from langchain.agents.middleware import TodoListMiddleware
        mw.append(TodoListMiddleware())
    return mw
