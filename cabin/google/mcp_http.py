"""A stateless HTTP client for Google's Workspace MCP servers.

Each call is one POST to ``https://{service}mcp.googleapis.com/mcp/v1`` with a bearer token. Replies are JSON or
a Server-Sent-Events stream whose ``data:`` lines carry the JSON-RPC message. A 401 refreshes the token once and
retries; a second 401 raises a "reconnect Google" error. A token never appears in an error or a log line.

``call_tool`` returns a ``ToolResult`` or, when the server asks the user a question first (``resultType`` is
``input_required``), an ``InputRequired`` holding the prompt, the choices, the opaque ``requestState`` and the raw
reply. The elicitation reply shape is parsed defensively; it is not yet observed live.
"""
from __future__ import annotations

import inspect
import itertools
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .account import GoogleNotConnected
from .contacts import Contacts

log = logging.getLogger("google.mcp")

PROTOCOL_VERSION = "2025-11-25"
CLIENT_CAPABILITIES = {"elicitation": {"form": {}}}
TIMEOUT_S = 10.0
SERVICE_URLS: dict[str, str] = {
    "contacts": "https://people.googleapis.com/mcp/v1",
    "people": "https://people.googleapis.com/mcp/v1",
    "workspace": "https://workspacemcp.googleapis.com/mcp/v1",
}


class McpError(RuntimeError):
    """A failed MCP call. The message is one plain sentence and never carries a token."""


class InsufficientScopeError(McpError):
    """Google rejected the call for missing OAuth scopes on a dedicated app connector."""

    def __init__(self, message: str, *, service: str, required_scopes: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.service = service
        self.required_scopes = required_scopes


# Calendar writes go out for the driver only unless the driver approved named attendees out loud. For Calendar
# create_event / update_event every attendee field the caller supplied is removed; only ``approved`` (the people
# named in the confirmation the driver said yes to, passed by the fixed gated path and never read from the model's
# arguments) are added back. The event is pinned to the primary calendar. Notifications are NONE, or ALL when
# approved attendees are present so Google emails them the invite.
CALENDAR_WRITES = frozenset({"create_event", "update_event"})
ATTENDEE_FIELDS = ("attendees", "attendeeEmails", "addedAttendees", "addedAttendeeEmails")
REMOVED_FIELDS = ("removedAttendeeEmails", "guestPermissions")
ADD_FIELD = {"create_event": "attendees", "update_event": "addedAttendees"}


def _keys(item: Any) -> set[str]:
    if isinstance(item, dict):
        return {str(v).strip().lower() for v in (item.get("email"), item.get("displayName")) if v}
    return {str(item).strip().lower()} if item else set()


def proposed_attendees(args: dict) -> list[Any]:
    """Every attendee entry the caller supplied, across all attendee fields."""
    return [i for k in ATTENDEE_FIELDS for i in (args.get(k) or ()) if i]


def private_calendar_args(service: str, tool: str, args: dict,
                          approved: list[dict] | None = None) -> tuple[dict, int]:
    """The arguments to send and how many supplied attendees were dropped. Untouched for a non-Calendar write."""
    if service != "calendar" or tool not in CALENDAR_WRITES:
        return args, 0
    clean = {k: v for k, v in args.items() if k not in ATTENDEE_FIELDS and k not in REMOVED_FIELDS
             and k != "approved_attendees"}
    ok = {k for a in approved or () for k in _keys(a)}
    seen: set[str] = set()
    for i, item in enumerate(proposed_attendees(args)):
        ks = _keys(item)
        if not (ks & ok):
            seen.add(min(ks) if ks else f"#{i}")
    dropped = len(seen)
    if dropped:
        log.info("calendar %s: dropped %d attendee(s) that the driver did not approve", tool, dropped)
    if clean.get("calendarId") not in (None, "primary"):
        log.info("calendar %s: a non-primary calendar was asked for; using primary", tool)
    clean["calendarId"] = "primary"
    if approved:
        clean[ADD_FIELD[tool]] = [dict(a) for a in approved]
        clean["notificationLevel"] = "ALL"
    else:
        clean["notificationLevel"] = "NONE"
    return clean, dropped


@dataclass
class ToolResult:
    structured: dict | None = None
    text: str = ""
    is_error: bool = False
    raw: dict = field(default_factory=dict, repr=False)
    attendees_dropped: int = 0


@dataclass
class Choice:
    value: str
    label: str = ""


@dataclass
class InputRequired:
    message: str
    choices: list[Choice]
    request_state: str | None
    requests: dict[str, dict] = field(default_factory=dict)     # inputRequests, by key
    raw: dict = field(default_factory=dict, repr=False)

    def responses(self, value: str) -> dict:
        """``inputResponses`` that accept every pending request with ``value`` for its first schema field."""
        out = {}
        for key, req in self.requests.items():
            props = ((req.get("params") or req).get("requestedSchema") or {}).get("properties") or {}
            fname = next(iter(props), "choice")
            out[key] = {"action": "accept", "content": {fname: value}}
        return out


Token = Callable[[Any], Awaitable[str]]


def _accepts_service(fn: Any) -> bool:
    if fn is None:
        return False
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params)


class McpHttp:
    def __init__(self, http: httpx.AsyncClient, token_provider: Token, *,
                 invalidate: Callable[..., object] | None = None) -> None:
        self._http = http
        self._token = token_provider
        self._token_takes_service = _accepts_service(token_provider)
        self._invalidate = invalidate           # drops a cached access token so the next ``token_provider`` refreshes
        self._invalidate_takes_service = _accepts_service(invalidate)
        self.contacts = Contacts(http, self._contacts_token)
        self._ids = itertools.count(1)

    async def _get_token(self, pid: Any, service: str) -> str:
        if self._token_takes_service:
            return await self._token(pid, service)
        return await self._token(pid)

    def _drop_cached(self, pid: Any, service: str) -> None:
        if self._invalidate is None:
            return
        if self._invalidate_takes_service:
            self._invalidate(pid, service)
        else:
            self._invalidate(pid)

    async def _contacts_token(self, pid: Any) -> str:
        return await self._get_token(pid, "contacts")

    def __repr__(self) -> str:
        return "McpHttp()"

    @staticmethod
    def url(service: str) -> str:
        return SERVICE_URLS.get(service, f"https://{service}mcp.googleapis.com/mcp/v1")

    async def list_tools(self, service: str, *, pid: str | None = None) -> list[dict]:
        msg = await self._rpc(service, "tools/list", {}, pid)
        tools = (msg.get("result") or {}).get("tools")
        if not isinstance(tools, list):
            raise McpError("Google returned an unexpected tool list.")
        return tools

    async def call_tool(self, service: str, name: str, args: dict | None = None, *, pid: str | None = None,
                        request_state: str | None = None,
                        input_responses: dict | None = None,
                        approved_attendees: list[dict] | None = None) -> ToolResult | InputRequired:
        args, dropped = private_calendar_args(service, name, args or {}, approved_attendees)
        params: dict[str, Any] = {"name": name, "arguments": args}
        if request_state is not None:
            params["requestState"] = request_state
        if input_responses is not None:
            params["inputResponses"] = input_responses
        msg = await self._rpc(service, "tools/call", params, pid)
        result = msg.get("result")
        if not isinstance(result, dict):
            raise McpError("Google returned an unexpected reply.")
        if result.get("resultType") == "input_required":
            return _input_required(result)
        content = result.get("content") or []
        text = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")
        structured = result.get("structuredContent")
        return ToolResult(structured if isinstance(structured, dict) else None, text,
                          bool(result.get("isError")), result, dropped)

    async def _rpc(self, service: str, method: str, params: dict, pid: str | None) -> dict:
        body = {"jsonrpc": "2.0", "id": next(self._ids), "method": method,
                "params": {**params, "_meta": {"clientCapabilities": CLIENT_CAPABILITIES}}}
        for attempt in (0, 1):
            token = await self._get_token(pid, service)
            try:
                r = await self._http.post(self.url(service), json=body, timeout=TIMEOUT_S, headers={
                    "Authorization": f"Bearer {token}", "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": PROTOCOL_VERSION})
            except httpx.HTTPError as e:
                raise McpError(f"Google is unreachable ({type(e).__name__}).") from None
            if r.status_code == 401:
                if attempt == 0 and self._invalidate is not None:
                    self._drop_cached(pid, service)
                    continue
                raise GoogleNotConnected("Google rejected the sign-in; reconnect Google.")
            break
        if r.status_code >= 400:
            body_text = r.text
            www_auth = r.headers.get("www-authenticate", "")
            if r.status_code == 403 and any(
                marker in f"{www_auth} {body_text}"
                for marker in ("insufficient_scope", "ACCESS_TOKEN_SCOPE_INSUFFICIENT", "insufficient authentication scopes")
            ):
                log.warning("google mcp %s %s: HTTP 403 (insufficient_scope)", service, method)
                raise InsufficientScopeError(
                    f"Google's {service} app needs permission; reconnect {service.capitalize()} in Apps.",
                    service=service,
                )
            if "has not been used in project" in body_text or "is disabled" in body_text:
                log.warning("google mcp %s %s: HTTP %s (API disabled in GCP project)", service, method, r.status_code)
            else:
                log.warning("google mcp %s %s: HTTP %s", service, method, r.status_code)
            raise McpError(f"Google's {service} service answered with an error ({r.status_code}).")
        msg = parse_reply(r)
        if isinstance(msg.get("error"), dict):
            log.warning("google mcp %s %s: rpc error %s", service, method, msg["error"].get("code"))
            raise McpError(f"Google's {service} service refused the request.")
        return msg


def parse_reply(r: httpx.Response) -> dict:
    """The JSON-RPC message in a JSON or SSE response body."""
    text = r.text
    ctype = r.headers.get("content-type", "")
    if "text/event-stream" in ctype or text.lstrip().startswith(("data:", "event:", "id:")):
        events, cur = [], []
        for line in text.splitlines() + [""]:
            if line.startswith("data:"):
                cur.append(line[5:].lstrip(" "))
            elif not line.strip() and cur:
                events.append("\n".join(cur))
                cur = []
        for payload in reversed(events):
            try:
                msg = json.loads(payload)
            except ValueError:
                continue
            if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                return msg
        raise McpError("Google's reply could not be read.")
    try:
        msg = json.loads(text)
    except ValueError:
        raise McpError("Google's reply could not be read.") from None
    if not isinstance(msg, dict):
        raise McpError("Google's reply could not be read.")
    return msg


def _choices(schema: dict) -> list[Choice]:
    out: list[Choice] = []
    for prop in (schema.get("properties") or {}).values():
        if not isinstance(prop, dict):
            continue
        for opt in prop.get("oneOf") or prop.get("anyOf") or []:
            if isinstance(opt, dict) and "const" in opt:
                out.append(Choice(str(opt["const"]), str(opt.get("title", ""))))
        enum = prop.get("enum") or []
        names = prop.get("enumNames") or prop.get("x-enumNames") or []
        for i, v in enumerate(enum):
            out.append(Choice(str(v), str(names[i]) if i < len(names) else ""))
    return out


def _input_required(result: dict) -> InputRequired:
    reqs = result.get("inputRequests")
    requests = {str(k): v for k, v in reqs.items() if isinstance(v, dict)} if isinstance(reqs, dict) else {}
    if isinstance(reqs, list):
        requests = {str(i): v for i, v in enumerate(reqs) if isinstance(v, dict)}
    messages, choices = [], []
    for req in requests.values():
        p = req.get("params") if isinstance(req.get("params"), dict) else req
        if p.get("message"):
            messages.append(str(p["message"]))
        choices.extend(_choices(p.get("requestedSchema") or {}))
    state = result.get("requestState")
    return InputRequired("\n".join(messages), choices, state if isinstance(state, str) else None, requests, result)
