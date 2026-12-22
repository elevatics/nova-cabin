"""Foreground (Layer 1) Google Workspace read tools & A2A query adapter."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import time
import re
from typing import Any

from ..guard.firewall import FLAG_AT, scan_local, wrap_untrusted
from ..orchestration.context import resolve_active_pid
from .account import GoogleError
from .contacts import ContactsError
from .mcp_http import InputRequired, InsufficientScopeError, McpError
from .workspace import (
    Declined, Unresolved, Workspace, clean_name, gated_call, mailbox, payload, resolve_recipients,
)

log = logging.getLogger("google.fg")

_CARD_LIMIT = 4000


def _active_pid(engine) -> str:
    orch = getattr(engine, "orchestrator", None)
    if orch is not None and hasattr(orch, "resolve_pid"):
        return str(orch.resolve_pid() or "driver")
    return str(resolve_active_pid(engine) or "driver")


def _fence_text(engine, service: str, raw: str) -> tuple[str, bool]:
    text = str(raw or "")[:_CARD_LIMIT]
    guard = getattr(engine, "guard", None)
    flags = scan_local(text)
    flagged = max(flags.injection, flags.phishing) >= FLAG_AT
    if flagged and guard is not None and hasattr(guard, "mark_tainted"):
        guard.mark_tainted()
        log.warning("workspace read %s flagged (%s)", service, ",".join(flags.reasons))
    return wrap_untrusted(service, text), flagged


def _pick_tool(specs: list[dict], preferred_names: tuple[str, ...]) -> dict | None:
    by_name = {str(s.get("name") or ""): s for s in specs if isinstance(s, dict)}
    for name in preferred_names:
        if name in by_name:
            return by_name[name]
    for name in preferred_names:
        low = name.lower()
        for spec_name, spec in by_name.items():
            if low in spec_name.lower():
                return spec
    return None


def _fit_args(spec: dict, candidates: dict[str, Any]) -> dict[str, Any]:
    props = ((spec.get("inputSchema") or {}).get("properties") or {})
    if not isinstance(props, dict) or not props:
        return {k: v for k, v in candidates.items() if v is not None and v != ""}
    out: dict[str, Any] = {}
    for k, v in candidates.items():
        if v is None or v == "":
            continue
        if k in props:
            out[k] = v
    return out


async def _call_service_read(
    engine,
    service: str,
    preferred_tools: tuple[str, ...],
    arg_candidates: dict[str, Any],
) -> tuple[dict[str, Any], dict | None]:
    google = getattr(engine, "google", None)
    mcp = getattr(engine, "google_mcp", None)
    if google is None or mcp is None:
        return {"connected": False, "service": service, "error": "Google Workspace is not initialized."}, None
    pid = _active_pid(engine)
    if not pid or not google.service_enabled(pid, service):
        label = service.title()
        return {
            "connected": False,
            "service": service,
            "hint": f"Connect {label} in Driver -> Apps first.",
        }, {
            "title": f"Connect {label}",
            "body": f"{label} is not connected yet. Open Driver -> Apps to authorize it.",
        }
    try:
        specs = await mcp.list_tools(service, pid=pid)
    except (GoogleError, McpError) as exc:
        return {"connected": True, "service": service, "error": str(exc)}, None

    spec = _pick_tool(specs, preferred_tools)
    if spec is None:
        return {
            "connected": True,
            "service": service,
            "error": f"No matching read tool advertised by {service} MCP.",
            "available_tools": [s.get("name") for s in specs if isinstance(s, dict)],
        }, None

    tname = str(spec.get("name") or "")
    args = _fit_args(spec, arg_candidates)
    try:
        res = await mcp.call_tool(service, tname, args, pid=pid)
    except (GoogleError, McpError) as exc:
        return {"connected": True, "service": service, "tool": tname, "error": str(exc)}, None

    if isinstance(res, InputRequired):
        return {"connected": True, "service": service, "tool": tname, "error": "Unexpected prompt on read call."}, None
    raw = res.text or (json.dumps(res.structured, ensure_ascii=False) if res.structured is not None else "")
    fenced, flagged = _fence_text(engine, service, raw)
    out = {
        "connected": True,
        "service": service,
        "tool": tname,
        "is_error": bool(res.is_error),
        "flagged": flagged,
        "content": fenced,
    }
    if res.structured is not None:
        out["structured"] = res.structured
    elif service == "gmail" and not flagged:
        out["structured"] = payload(res)
    return out, None


async def workspace_connectors_status(engine, _args=None) -> tuple[dict, dict | None, None]:
    orch = getattr(engine, "orchestrator", None)
    if orch is not None:
        st = orch.workspace_status()
    else:
        pid = _active_pid(engine)
        google = getattr(engine, "google", None)
        svcs = google.services(pid) if google is not None else {}
        connected = [s for s, info in svcs.items() if isinstance(info, dict) and info.get("granted") and info.get("enabled")]
        st = {"pid": pid, "available": google is not None, "connected_apps": connected, "services": svcs}
    return st, None, None


def _mail_ref(engine, pid, kind=None, ident=None):
    """Keep only short-lived identifiers, scoped to this driver and selection."""
    if kind:
        engine._mail_selection = (pid, kind, ident, time.monotonic())
    owner, selected, key, stamp = getattr(engine, "_mail_selection", ("", "", "", 0))
    if not pid or owner != pid or time.monotonic() - stamp > 300:
        return "", ""
    return selected, key


def _mail_intent(engine):
    for msg in reversed(getattr(engine, "messages", ())):
        if msg.get("role") == "user":
            return str(msg.get("content", "")).casefold()
    return ""


def mail_body_request(engine, text):
    match = re.fullmatch(
        r"(?:please )?read (?:me )?(?:(?:the |my |that )?(draft|email|message|mail)(?: body)?|(?:the )?body|it back)(?: to me)?(?: please)?[.?!]*",
        text.strip().casefold())
    if not match:
        return None
    pid = _active_pid(engine)
    kind, key = _mail_ref(engine, pid)
    target = match.group(1)
    if not key or (target and (target == "draft") != (kind == "draft")):
        return None
    return pid, kind, key


async def read_selected_body(engine, selection):
    pid, kind, key = selection
    failure = "I couldn't verify that body. Please open it again."
    if _active_pid(engine) != pid or _mail_ref(engine, pid) != (kind, key):
        return failure
    name, field = ("gmail_draft_read", "draft_id") if kind == "draft" else ("gmail_inbox_read", "message_id")
    result, _, _ = await engine._timed_tool(name, {field: key})
    data = result.get("structured") or {}
    if (result.get("error") or result.get("is_error") or result.get("flagged")
            or not isinstance(data, dict) or data.get("id") != key or _active_pid(engine) != pid):
        return failure
    body = data.get("plaintextBody")
    if not isinstance(body, str) or not body.strip() or re.search(r"[<>{}]", body[:400]):
        return failure
    return body.strip()[:400] + ("… That's the first part." if len(body.strip()) > 400 else "")


async def gmail_draft_read(engine, args=None):
    a = args or {}
    pid = _active_pid(engine)
    kind, current = _mail_ref(engine, pid)
    key = a.get("draft_id") or (current if kind == "draft" and not a.get("query") else "")
    if key:
        _mail_ref(engine, pid, "list", "")
        return await _call_draft_read(engine, pid, key)
    result, card = await _call_service_read(engine, "gmail", ("list_drafts",),
                                            {"query": a.get("query"), "pageSize": 5})
    _mail_ref(engine, pid, "list", "")
    return result, card, None


async def _call_draft_read(engine, pid, key):
    result, card = await _call_service_read(engine, "gmail", ("get_draft",),
                                            {"draftId": key, "messageFormat": "PLAIN_TEXT"})
    if ((result.get("structured") or {}).get("id") == key and _active_pid(engine) == pid
            and not result.get("is_error") and not result.get("flagged")):
        _mail_ref(engine, pid, "draft", key)
    return result, card, None


async def gmail_draft_update(engine, args=None):
    a = args or {}
    pid = _active_pid(engine)
    kind, key = _mail_ref(engine, pid)
    if kind != "draft" or not key or (a.get("draft_id") and a["draft_id"] != key):
        return {"error": "Open the specific draft before editing it."}, None, None
    changes = {k: a[k] for k in ("subject", "body") if isinstance(a.get(k), str) and a[k].strip()}
    if not changes:
        return {"error": "What should I change in the draft?"}, None, None
    google = getattr(engine, "google", None)
    if not google or not google.service_enabled(pid, "gmail"):
        return {"error": "Reconnect Gmail to edit the draft."}, None, None
    mcp = engine.google_mcp
    try:
        current = await mcp.call_tool("gmail", "get_draft", {"draftId": key, "messageFormat": "PLAIN_TEXT"}, pid=pid)
        if isinstance(current, InputRequired) or current.is_error or payload(current).get("id") != key:
            return {"error": "I couldn't verify the selected draft."}, None, None
        old = payload(current)
        card = {"action": "update_draft", "target": "Gmail", "title": str(old.get("subject") or "Untitled")[:100],
                "details": " · ".join(f"{k}: {v}" for k, v in changes.items())[:500]}
        if _active_pid(engine) != pid or _mail_ref(engine, pid) != ("draft", key):
            return {"error": "Draft selection changed. Please open it again."}, None, None
        saved = payload(await gated_call(mcp, engine.google_gate, pid, "gmail", "update_draft",
                                         {"draftId": key, **changes}, card))
    except Declined:
        return {"status": "cancelled"}, None, None
    except (GoogleError, McpError):
        return {"error": "I couldn't verify the edit. Check Gmail before retrying."}, None, None
    if saved.get("id") != key:
        return {"error": "I couldn't confirm the draft update."}, None, None
    _mail_ref(engine, pid, "draft", key)
    return {"status": "draft_updated", "id": key}, None, None


async def gmail_inbox_read(engine, args: dict | None = None) -> tuple[dict, dict | None, None]:
    a = args or {}
    pid = _active_pid(engine)
    _mail_ref(engine, pid, "list", "")
    engine._reply_thread = None
    thread_id = str(a.get("thread_id") or "").strip()
    msg_id = str(a.get("message_id") or "").strip()
    query = str(a.get("query") or "in:inbox").strip()
    limit = max(1, min(15, int(a.get("max_results") or 5)))
    if thread_id:
        res, err_card = await _call_service_read(
            engine, "gmail",
            ("get_thread", "gmail_get_thread"),
            {"threadId": thread_id, "id": thread_id, "messageFormat": "PLAIN_TEXT"},
        )
    elif msg_id:
        res, err_card = await _call_service_read(
            engine, "gmail",
            ("get_message", "gmail_get_message", "read_message"),
            {"messageId": msg_id, "threadId": msg_id, "id": msg_id, "message_id": msg_id, "messageFormat": "PLAIN_TEXT"},
        )
    else:
        res, err_card = await _call_service_read(
            engine, "gmail",
            ("search_threads", "gmail_list_messages", "list_messages", "search_messages", "list_threads"),
            {
                "query": query,
                "q": query,
                "pageSize": limit,
                "maxResults": limit,
                "max_results": limit,
                "limit": limit,
                "view": "THREAD_VIEW_SUMMARY",
            },
        )
    if err_card is not None:
        return res, err_card, None
    if not res.get("is_error") and not res.get("error") and not res.get("flagged"):
        data = res.get("structured") or {}
        if not isinstance(data, dict) or _active_pid(engine) != pid:
            return {"error": "Select the message again."}, None, None
        if msg_id and data.get("id") != msg_id:
            msg_id = ""
        if thread_id:
            messages = data.get("messages") or []
            msg_id = messages[0].get("id", "") if len(messages) == 1 and isinstance(messages[0], dict) else ""
        engine._reply_thread = thread_id or data.get("threadId")
        _mail_ref(engine, pid, "message" if msg_id else "list", msg_id)
    label = f"ID: {thread_id or msg_id}" if (thread_id or msg_id) else f"Query: {query}"
    card = None if res.get("error") or res.get("is_error") else {
        "title": "Gmail Thread" if (thread_id or msg_id) else "Gmail Inbox",
        "subtitle": label,
        "body": "Loaded inbox details safely via Gmail MCP.",
    }
    return res, card, None


async def calendar_agenda_read(engine, args: dict | None = None) -> tuple[dict, dict | None, None]:
    a = args or {}
    days = max(1, min(30, int(a.get("days_ahead") or 2)))
    query = str(a.get("query") or "").strip()
    locale = getattr(engine, "locale", None)
    if locale is not None and hasattr(locale, "now"):
        now_local = locale.now()
        tz_name = str(getattr(locale, "tz", "UTC"))
    else:
        now_local = dt.datetime.now(dt.timezone.utc)
        tz_name = "UTC"
    end_local = now_local + dt.timedelta(days=days)
    preferred = ("list_events", "calendar_list_events", "search_events", "get_events") if not query else (
        "search_events", "list_events", "calendar_list_events", "get_events"
    )
    res, err_card = await _call_service_read(
        engine, "calendar",
        preferred,
        {
            "calendarId": "primary",
            "startTime": now_local.replace(tzinfo=None).isoformat(timespec="seconds"),
            "endTime": end_local.replace(tzinfo=None).isoformat(timespec="seconds"),
            "timeZone": tz_name,
            "orderBy": "startTime",
            "pageSize": 10,
            "fullText": query,
            "timeMin": now_local.isoformat(),
            "timeMax": end_local.isoformat(),
            "q": query,
            "query": query,
            "singleEvents": True,
            "maxResults": 10,
        },
    )
    if err_card is not None:
        return res, err_card, None
    card = None if res.get("error") or res.get("is_error") else {
        "title": "Calendar Agenda",
        "subtitle": f"Next {days} day{'s' if days != 1 else ''}",
        "body": "Loaded upcoming calendar events.",
    }
    return res, card, None


async def drive_files_read(engine, args: dict | None = None) -> tuple[dict, dict | None, None]:
    a = args or {}
    doc_id = str(a.get("document_id") or "").strip()
    query = str(a.get("query") or "").strip()
    limit = max(1, min(15, int(a.get("max_results") or 5)))
    if doc_id:
        res, err_card = await _call_service_read(
            engine, "docs",
            ("read_doc", "docs_get_document", "get_document", "get_doc", "read_document"),
            {"documentId": doc_id, "document_id": doc_id, "fileId": doc_id, "commentsIncluded": False},
        )
        if res.get("connected") is False or res.get("error"):
            res, err_card = await _call_service_read(
                engine, "drive",
                ("read_file_content", "get_file_metadata", "get_file", "read_file", "export_file"),
                {"fileId": doc_id, "file_id": doc_id, "documentId": doc_id, "includeComments": False},
            )
    elif not query:
        res, err_card = await _call_service_read(
            engine, "drive",
            ("list_recent_files", "search_files", "list_files"),
            {"pageSize": limit, "orderBy": "modifiedTime desc", "maxResults": limit, "limit": limit},
        )
    else:
        has_op = any(op in query for op in (" contains ", " = ", " != ", " < ", " > "))
        safe_q = query.replace("'", "\\'")
        dq = query if has_op else f"title contains '{safe_q}' or fullText contains '{safe_q}'"
        res, err_card = await _call_service_read(
            engine, "drive",
            ("search_files", "drive_search_files", "list_recent_files", "list_files"),
            {"query": dq, "q": query, "pageSize": limit, "maxResults": limit, "limit": limit},
        )
    if err_card is not None:
        return res, err_card, None
    card = None if res.get("error") or res.get("is_error") else {
        "title": "Google Doc" if doc_id else "Google Drive",
        "subtitle": query or doc_id or "Recent files",
        "body": "Loaded Drive/Docs results.",
    }
    return res, card, None


async def tasks_list_read(engine, args: dict | None = None) -> tuple[dict, dict | None, None]:
    a = args or {}
    limit = max(1, min(25, int(a.get("max_results") or 10)))
    res, err_card = await _call_service_read(
        engine, "tasks",
        ("list_tasks", "tasks_list_tasks", "get_tasks"),
        {
            "filter": {"state": "UNCOMPLETED"},
            "pageSize": limit,
            "tasklist": "@default",
            "maxResults": limit,
            "limit": limit,
            "showCompleted": False,
        },
    )
    if err_card is not None:
        return res, err_card, None
    card = None if res.get("error") or res.get("is_error") else {
        "title": "Google Tasks",
        "subtitle": "Open items",
        "body": "Loaded Google Tasks list.",
    }
    return res, card, None


async def contacts_read(engine, args: dict | None = None) -> tuple[dict, dict | None, None]:
    google = getattr(engine, "google", None)
    mcp = getattr(engine, "google_mcp", None)
    if google is None or mcp is None:
        return {"connected": False, "service": "contacts", "error": "Google Contacts is not initialized."}, None, None
    pid = _active_pid(engine)
    if not pid or not google.service_enabled(pid, "contacts"):
        return {
            "connected": False,
            "service": "contacts",
            "hint": "Connect Contacts in Driver -> Apps first.",
        }, {
            "title": "Connect Contacts",
            "body": "Google Contacts is not connected yet. Open Driver -> Apps to authorize it.",
        }, None
    a = args or {}
    query = str(a.get("query") or "").strip()
    limit = max(1, min(50, int(a.get("max_results") or 15)))
    try:
        people = await mcp.contacts.list_people(pid, query=query, limit=limit)
    except (ContactsError, GoogleError, McpError) as exc:
        return {"connected": True, "service": "contacts", "error": str(exc)}, None, None
    fenced, flagged = _fence_text(engine, "contacts", json.dumps(people, ensure_ascii=False))
    card = {
        "kind": "contacts",
        "rows": [{"icon": "user", "label": str(person.get("name") or "Contact"),
                  "value": str((person.get("phones") or person.get("emails") or [""])[0])}
                 for person in people],
        "title": "Google Contacts",
        "subtitle": f"Query: {query}" if query else f"{len(people)} contact(s)",
        "body": f"Loaded {len(people)} contact(s).",
    }
    return {
        "connected": True,
        "service": "contacts",
        "count": len(people),
        "contacts": people,
        "flagged": flagged,
        "content": fenced,
    }, card, None


async def gmail_draft_create(engine, args: dict | None = None) -> tuple[dict, dict | None, None]:
    google = getattr(engine, "google", None)
    mcp = getattr(engine, "google_mcp", None)
    if google is None or mcp is None:
        return {"connected": False, "service": "gmail", "error": "Google Workspace is not initialized."}, None, None
    pid = _active_pid(engine)
    if not pid or not google.service_enabled(pid, "gmail"):
        return {
            "connected": False,
            "service": "gmail",
            "hint": "Connect Gmail in Driver -> Apps first.",
        }, {
            "title": "Connect Gmail",
            "body": "Gmail is not connected yet. Open Driver -> Apps to authorize it.",
        }, None
    a = args or {}
    to = a.get("to") or ""
    cc = a.get("cc")
    bcc = a.get("bcc")
    subject = str(a.get("subject") or "").strip() or "(No subject)"
    body = str(a.get("body") or "")
    reply_to = str(a.get("reply_to_message_id") or "").strip() or None
    intent = _mail_intent(engine)
    kind, selected = _mail_ref(engine, pid)
    if re.search(r"\b(edit|revise|update|change|rewrite)\b", intent) and kind == "draft":
        return {"error": "Use gmail_draft_update on the selected draft. Do not create a copy."}, None, None
    if reply_to or re.match(r"(?i)^re\s*:", subject) or re.search(r"\b(reply|respond|response|that email|that mail)\b", intent):
        if kind != "message" or not selected or (reply_to and selected != reply_to):
            return {"error": "Open the original message first. No standalone draft was created."}, None, None
        reply_to = selected
    ws = getattr(engine, "workspace", None)
    if ws is None:
        gate = getattr(engine, "google_gate", None)
        if gate is None:
            return {"connected": True, "service": "gmail", "error": "Confirmation gate unavailable."}, None, None
        ws = Workspace(mcp, gate)
    try:
        to_list = await resolve_recipients(mcp, pid, to, field_name="to")
        if not to_list:
            return {"status": "error", "error": "I need at least one recipient for the draft."}, None, None
        cc_list = await resolve_recipients(mcp, pid, cc, field_name="cc")
        bcc_list = await resolve_recipients(mcp, pid, bcc, field_name="bcc")
        saved = await ws.draft_email(
            pid,
            to=to_list,
            subject=subject,
            body=body,
            cc=cc_list or None,
            bcc=bcc_list or None,
            reply_to_message_id=reply_to,
        )
    except Declined as exc:
        return {"status": "cancelled", "reason": str(exc)}, None, None
    except (Unresolved, GoogleError, McpError) as exc:
        return {"status": "error", "error": str(exc)}, None, None
    if reply_to and getattr(engine, "_reply_thread", None) and saved.get("thread_id") != engine._reply_thread:
        return {"error": "Gmail did not confirm the original thread. Check Drafts before retrying."}, None, None
    if not saved.get("id"):
        return {"error": "No draft ID returned. Check Gmail before retrying."}, None, None
    _mail_ref(engine, pid, "draft", saved["id"])
    card = {
        "title": "Gmail Draft Saved",
        "subtitle": f"To: {', '.join(to_list)}",
        "body": f"Subject: {subject} (saved as a draft, not sent)",
    }
    return {
        "status": "draft_saved",
        **saved,
        "to": to_list,
        "cc": cc_list,
        "bcc": bcc_list,
        "subject": subject,
        "note": "Saved as a Gmail draft, not sent.",
    }, card, None


async def execute_workspace_query(engine, prompt: str, metadata: dict | None = None) -> dict[str, Any]:
    """Dispatch an A2A ``google-workspace`` query to the right foreground helper."""
    low = f"{prompt} {(metadata or {}).get('service', '')}".lower()
    if any(w in low for w in ("contact", "contacts", "phone", "address book")):
        res, _, _ = await contacts_read(engine, metadata)
        return {"domain": "contacts", "summary": res.get("hint") or res.get("error") or f"Loaded {res.get('count', 0)} contacts.", **res}
    if any(w in low for w in ("calendar", "agenda", "meeting", "schedule", "event")):
        res, _, _ = await calendar_agenda_read(engine, metadata)
        return {"domain": "calendar", "summary": res.get("hint") or res.get("error") or "Calendar checked.", **res}
    if any(w in low for w in ("drive", "doc", "file", "brief", "folder")):
        res, _, _ = await drive_files_read(engine, metadata)
        return {"domain": "drive", "summary": res.get("hint") or res.get("error") or "Drive checked.", **res}
    if any(w in low for w in ("task", "todo", "reminder")):
        res, _, _ = await tasks_list_read(engine, metadata)
        return {"domain": "tasks", "summary": res.get("hint") or res.get("error") or "Tasks checked.", **res}
    res, _, _ = await gmail_inbox_read(engine, metadata)
    return {"domain": "gmail", "summary": res.get("hint") or res.get("error") or "Gmail checked.", **res}


SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "workspace_connectors_status",
            "description": "Check which Google Workspace MCP apps (Gmail, Calendar, Drive, Docs, Tasks) are connected and enabled.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gmail_inbox_read",
            "description": "Read or search the driver's live Gmail inbox (threads, senders, subjects, or specific thread_id/message_id). Read-only and security-fenced.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Gmail search query, e.g. 'in:inbox' or 'is:unread'"},
                    "max_results": {"type": "integer", "description": "Max threads/messages to list (default 5)"},
                    "thread_id": {"type": "string", "description": "Optional Gmail thread ID to read"},
                    "message_id": {"type": "string", "description": "Optional specific Gmail message ID to read"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_agenda_read",
            "description": "Read upcoming events from the driver's Google Calendar agenda.",
            "parameters": {
                "type": "object",
                "properties": {
                    "days_ahead": {"type": "integer", "description": "How many days ahead to look (default 2)"},
                    "query": {"type": "string", "description": "Optional event search query"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drive_files_read",
            "description": "Search Google Drive files or read the content of a specific Google Doc by document_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "File name or keyword query"},
                    "document_id": {"type": "string", "description": "Optional Google Doc or Drive file ID to read"},
                    "max_results": {"type": "integer", "description": "Max files to list (default 5)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tasks_list_read",
            "description": "Read open items from the driver's Google Tasks list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_results": {"type": "integer", "description": "Max tasks to list (default 10)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contacts_read",
            "description": "List saved Google Contacts or search contacts by name/email.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional contact name or email search; omit to list recent/saved contacts"},
                    "max_results": {"type": "integer", "description": "Max contacts to return (default 15)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gmail_draft_create",
            "description": "Create a Gmail draft (HITL spoken/tap confirmation required, never sent automatically). Supports To, CC, and BCC by email address or Google Contact name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email(s) or contact name(s), comma-separated"},
                    "subject": {"type": "string", "description": "Email subject line"},
                    "body": {"type": "string", "description": "Plain-text email body"},
                    "cc": {"type": "string", "description": "Optional CC email(s) or contact name(s), comma-separated"},
                    "bcc": {"type": "string", "description": "Optional BCC email(s) or contact name(s), comma-separated"},
                    "reply_to_message_id": {"type": "string", "description": "Optional Gmail message ID being replied to"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]


# ---- Workspace writes: each one asks the driver to confirm out loud (T2) before Google is called ----

WRITE_TOOLS = ("calendar_event_create", "calendar_event_update", "calendar_event_delete",
               "tasks_create", "tasks_complete", "gmail_send", "gmail_reply", "gmail_draft_update")
_WRITE_SERVICE = {"calendar": "calendar", "tasks": "tasks", "gmail": "gmail"}
_PARK_TTL_S = 900.0
_parked: dict[str, asyncio.Task] = {}


def resolve_when(value: str, now: dt.datetime) -> dt.datetime | None:
    """ISO 8601, or "today"/"tomorrow" with a clock time such as "10am" or "17:30"."""
    text = str(value or "").strip()
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        pass
    m = re.search(r"(today|tomorrow)?\D*?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text.lower())
    if not m or not (m.group(1) or m.group(4) or m.group(3)):
        return None
    hour, minute, ap = int(m.group(2)), int(m.group(3) or 0), m.group(4)
    if ap == "pm" and hour < 12:
        hour += 12
    if ap == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    day = now.date() + dt.timedelta(days=1 if m.group(1) == "tomorrow" else 0)
    return dt.datetime.combine(day, dt.time(hour, minute))


def _tz_name(engine) -> str:
    loc = getattr(engine, "locale", None)
    return getattr(getattr(loc, "tz", None), "key", None) or "Asia/Kolkata"


def _now(engine) -> dt.datetime:
    loc = getattr(engine, "locale", None)
    return loc.now().replace(tzinfo=None) if loc is not None else dt.datetime.now()


async def _find_contacts(mcp, pid: str, names: list) -> tuple[list[str], dict | None]:
    """Addresses for each attendee. A name with no match, or several, stops the call with the choices to read out."""
    out: list[str] = []
    for item in names or []:
        item = str(item).strip()
        if not item:
            continue
        addr = mailbox(item)
        if addr:
            out.append(addr)
            continue
        who = clean_name(item) or item
        found = [a for a in await mcp.contacts.find(pid, who) if mailbox(a)]
        if not found:
            return [], {"status": "not_found", "name": who,
                        "note": f"No contact named {who}. Ask for the email address, or offer to create the event without an invite."}
        if len(found) > 1:
            return [], {"status": "ambiguous", "name": who, "candidates": found[:3],
                        "note": f"{who} matches several contacts. Read the options and ask which one."}
        out.append(found[0])
    return out, None


def _pick_spec(specs: list[dict], names: tuple[str, ...]) -> dict | None:
    return _pick_tool(specs, names)


async def _write_call(engine, service: str, preferred: tuple[str, ...], candidates: dict[str, Any],
                      card: dict, *, args_hook=None, park_key: str = "") -> dict:
    """Confirm out loud, then call the first advertised tool in ``preferred``. A missing connector parks the call."""
    google, mcp = getattr(engine, "google", None), getattr(engine, "google_mcp", None)
    gate = getattr(engine, "google_gate", None)
    if google is None or mcp is None or gate is None:
        return {"status": "error", "error": "Google Workspace is not initialized."}
    pid = _active_pid(engine)
    if not pid or not google.service_enabled(pid, service):
        return _park(engine, pid, service, preferred, candidates, card, args_hook, park_key)
    try:
        specs = await mcp.list_tools(service, pid=pid)
        spec = _pick_spec(specs, preferred)
        if spec is None:
            return {"status": "error", "error": f"{service} does not offer that action.",
                    "available_tools": [s.get("name") for s in specs if isinstance(s, dict)]}
        args = _fit_args(spec, candidates)
        if service == "gmail" and card.get("action") == "reply_email":
            if not any(args.get(k) for k in ("replyToMessageId", "replyThreadId", "messageId", "threadId")):
                return {"status": "error", "error": "Gmail cannot attach the reply to this conversation."}
        if args_hook:
            args = args_hook(spec, args)
        res = await gated_call(mcp, gate, pid, service, str(spec["name"]), args, card,
                               broker=getattr(getattr(engine, "orchestrator", None), "broker", None))
    except Declined as exc:
        return {"status": "cancelled", "reason": str(exc)}
    except InsufficientScopeError:
        return _park(engine, pid, service, preferred, candidates, card, args_hook, park_key)
    except (GoogleError, McpError) as exc:
        return {"status": "error", "error": str(exc)}
    out = payload(res)
    return {"status": "done", "service": service, **({"id": out["id"]} if out.get("id") else {}),
            **({"url": out.get("htmlLink") or out.get("viewUrl")} if out.get("htmlLink") or out.get("viewUrl") else {})}


def _park(engine, pid, service, preferred, candidates, card, args_hook, park_key) -> dict:
    """Return at once so the turn's other tools keep running; ask to connect in the background and replay on success."""
    key = f"{pid}:{service}:{park_key or card.get('action')}"
    if key in _parked and not _parked[key].done():
        return {"status": "waiting_auth", "service": service, "note": "Already asking the driver to connect it."}
    broker = getattr(getattr(engine, "orchestrator", None), "broker", None)

    async def _wait() -> None:
        if broker is None:
            return
        ok = await asyncio.wait_for(broker.elicit_connect_app(
            pid, service, reason=f"Connect Google {service.title()} to do that? Say yes, or scan the code on the home screen."),
            _PARK_TTL_S)
        if ok:
            out = await _write_call(engine, service, preferred, candidates, card, args_hook=args_hook, park_key=park_key)
            say = getattr(getattr(engine, "google_gate", None), "say", None)
            if say and out.get("status") == "done":
                await say(f"Done: {card.get('title') or card.get('action')}.")

    task = asyncio.ensure_future(_wait())
    _parked[key] = task
    task.add_done_callback(lambda t, k=key: (_parked.pop(k, None), t.cancelled() or t.exception()))
    engine_emit = getattr(engine, "emit", None)
    if engine_emit:
        engine_emit("ui_card", {"title": f"Connect {service.title()}", "body": "Open Driver -> Apps, or scan the code."})
    return {"status": "waiting_auth", "service": service,
            "note": f"{service.title()} is not connected. Tell the driver to connect it from Apps or the code on the home screen; the action finishes once connected."}


async def calendar_event_create(engine, a: dict | None = None):
    a = a or {}
    summary = str(a.get("summary") or "").strip() or "Meeting"
    now = _now(engine)
    start = resolve_when(a.get("start"), now)
    if start is None:
        return {"status": "error", "error": "I need a start time like 'tomorrow 10am'."}, None, None
    end = resolve_when(a.get("end"), now) if a.get("end") else start + dt.timedelta(minutes=int(a.get("duration_min") or 60))
    if end is None or end <= start:
        return {"status": "error", "error": "The end time must be after the start."}, None, None
    mcp, pid = getattr(engine, "google_mcp", None), _active_pid(engine)
    people: list[str] = []
    if a.get("attendees") and mcp is not None and pid:
        try:
            people, problem = await _find_contacts(mcp, pid, list(a["attendees"]))
        except (GoogleError, McpError, ContactsError) as exc:
            return {"status": "error", "error": str(exc)}, None, None
        if problem:
            return problem, None, None
    cand = {"summary": summary, "startTime": start.isoformat(), "endTime": end.isoformat(),
            "timeZone": _tz_name(engine), "attendees": [{"email": e} for e in people],
            "addGoogleMeetUrl": bool(a.get("meet")),
            "addGoogleMeet": bool(a.get("meet")), "createMeetLink": bool(a.get("meet")),
            "reminderMinutes": a.get("reminder_min"), "reminders": (
                {"useDefault": False, "overrides": [{"method": "popup", "minutes": int(a["reminder_min"])}]}
                if a.get("reminder_min") is not None else None)}
    cand = {k: v for k, v in cand.items() if v not in (None, [], False)}
    card = {"action": "create_event", "target": f"{start:%a %d %b %H:%M} to {end:%H:%M}", "title": summary,
            "details": ("With " + ", ".join(people)) if people else "Only you"}
    return await _write_call(engine, "calendar", ("create_event", "calendar_create_event"), cand, card,
                             park_key=summary), None, None


async def calendar_event_update(engine, a: dict | None = None):
    a = a or {}
    now, cand = _now(engine), {"eventId": a.get("event_id"), "summary": a.get("summary"), "timeZone": _tz_name(engine)}
    for key, name in (("start", "startTime"), ("end", "endTime")):
        if a.get(key):
            when = resolve_when(a[key], now)
            if when is None:
                return {"status": "error", "error": f"I couldn't read the {key} time."}, None, None
            cand[name] = when.isoformat()
    if not cand["eventId"]:
        return {"status": "error", "error": "I need the event id; look it up with calendar_agenda_read."}, None, None
    card = {"action": "update_event", "target": str(a.get("summary") or a["event_id"]), "title": "Change event"}
    return await _write_call(engine, "calendar", ("update_event", "calendar_update_event"),
                             {k: v for k, v in cand.items() if v}, card, park_key=str(a["event_id"])), None, None


async def calendar_event_delete(engine, a: dict | None = None):
    a = a or {}
    if not a.get("event_id"):
        return {"status": "error", "error": "I need the event id; look it up with calendar_agenda_read."}, None, None
    card = {"action": "delete_event", "target": str(a.get("summary") or a["event_id"]), "title": "Delete event"}
    return await _write_call(engine, "calendar", ("delete_event", "calendar_delete_event"),
                             {"eventId": a["event_id"]}, card, park_key=str(a["event_id"])), None, None


async def tasks_create(engine, a: dict | None = None):
    a = a or {}
    title = str(a.get("title") or "").strip()
    if not title:
        return {"status": "error", "error": "What should the task say?"}, None, None
    cand: dict[str, Any] = {"title": title}
    when = resolve_when(a.get("due"), _now(engine)) if a.get("due") else None
    if when is not None:
        cand.update(scheduledDate=when.date().isoformat(), scheduledTime=when.strftime("%H:%M:%S"),
                    timeZone=_tz_name(engine))
    card = {"action": "create_task", "target": "Tasks", "title": title, "details": f"{when:%a %d %b %H:%M}" if when else ""}
    return await _write_call(engine, "tasks", ("create_task", "tasks_create_task"), cand, card,
                             park_key=title), None, None


async def tasks_complete(engine, a: dict | None = None):
    a = a or {}
    if not a.get("task_id"):
        return {"status": "error", "error": "I need the task id; look it up with tasks_list_read."}, None, None
    card = {"action": "complete_task", "target": "Tasks", "title": str(a.get("title") or "Complete task")}
    return await _write_call(engine, "tasks", ("complete_task", "update_task"),
                             {"taskId": a["task_id"], "status": "completed"}, card,
                             park_key=str(a["task_id"])), None, None


async def _send_selected_draft(engine, pid, key):
    """Foreground only. Never park or reconstruct a send from model-supplied fields."""
    mcp = engine.google_mcp
    gate = getattr(engine, "google_gate", None)
    if (not key or not gate or _mail_ref(engine, pid) != ("draft", key)
            or not engine.google.service_enabled(pid, "gmail")):
        return {"error": "Open the specific draft before sending."}

    async def snapshot():
        res = await mcp.call_tool("gmail", "get_draft", {"draftId": key, "messageFormat": "PLAIN_TEXT"}, pid=pid)
        if isinstance(res, InputRequired) or res.is_error:
            return None
        data = payload(res)
        if data.get("id") == key and data.get("toRecipients") and _active_pid(engine) == pid:
            return data

    try:
        specs = await mcp.list_tools("gmail", pid=pid)
        field = next(((s["name"], k) for s in specs if s.get("name") in ("send_message", "send_draft")
                      for k in ("draftId", "id") if (k == "draftId" or s["name"] == "send_draft")
                      and k in s.get("inputSchema", {}).get("properties", {})), None)
        draft = await snapshot() if field else None
        if not draft:
            return {"error": "I couldn't verify the saved draft or sending capability."}
        targets = []
        for group in ("toRecipients", "ccRecipients", "bccRecipients"):
            for item in draft.get(group) or []:
                address = mailbox(item)
                if not address:
                    return {"error": "Check the recipients in Gmail before sending."}
                targets.append(address)
        card = {"action": "send_email", "service": "gmail", "tool": field[0],
                "target": ", ".join(targets), "title": draft.get("subject") or "Untitled",
                "details": (draft.get("plaintextBody") or "")[:160]}
        if not targets or not await gate.confirm(card):
            gate.audit("send_email", "gmail", pid, False)
            return {"status": "cancelled"}
        if (await snapshot() != draft or _mail_ref(engine, pid) != ("draft", key)
                or not engine.google.service_enabled(pid, "gmail")):
            gate.audit("send_email", "gmail", pid, False)
            return {"error": "The draft or selection changed. Please review it again."}
        _mail_ref(engine, pid, "list", "")
        sent = await gated_call(mcp, gate, pid, "gmail", field[0], {field[1]: key}, card, pre_approved=True)
        result = payload(sent)
        if result.get("id") or result.get("messageId"):
            return {"status": "done", "service": "gmail", "id": result.get("id") or result["messageId"]}
    except (GoogleError, McpError, TimeoutError, Declined):
        pass
    return {"error": "I couldn't confirm delivery. Check Sent before retrying."}


async def _mail(engine, a: dict, *, reply: bool):
    mcp, pid = getattr(engine, "google_mcp", None), _active_pid(engine)
    if mcp is None or not pid:
        return {"status": "error", "error": "Google Workspace is not initialized."}, None, None
    if re.search(r"\bdrafts?\b", _mail_intent(engine)) and not re.search(r"^(?:please )?send\b", _mail_intent(engine)):
        return {"error": "Draft only. Use the draft tools. Nothing was sent."}, None, None
    cand: dict[str, Any] = {"subject": str(a.get("subject") or "").strip(), "body": str(a.get("body") or "")}
    intent = _mail_intent(engine).strip()
    if (a.get("draft_id") or re.search(r"\bdrafts?\b", intent)
            or (_mail_ref(engine, pid)[0] == "draft" and re.fullmatch(r"(?:please )?send it(?: now)?[.!?]*", intent))):
        if reply or not re.fullmatch(r"(?:please )?send (?:it|(?:the |my |this |that )?(?:saved )?draft)(?: now)?[.!?]*", intent):
            return {"error": "To send the selected draft, say send the draft."}, None, None
        key = a.get("draft_id") or _mail_ref(engine, pid)[1]
        return await _send_selected_draft(engine, pid, key), None, None
    else:
        try:
            to = await resolve_recipients(mcp, pid, a.get("to"), field_name="to") if a.get("to") else []
            cand["cc"] = await resolve_recipients(mcp, pid, a.get("cc"), field_name="cc")
            cand["bcc"] = await resolve_recipients(mcp, pid, a.get("bcc"), field_name="bcc")
        except Unresolved as exc:
            return {"status": "ambiguous" if "multiple" in str(exc) else "not_found", "error": str(exc)}, None, None
        except (GoogleError, McpError) as exc:
            return {"status": "error", "error": str(exc)}, None, None
        if reply:
            if not a.get("message_id") and not a.get("thread_id"):
                return {"status": "error", "error": "I need the message to reply to."}, None, None
            cand.update(messageId=a.get("message_id"), threadId=a.get("thread_id"),
                        replyToMessageId=a.get("message_id"),
                        replyThreadId=None if a.get("message_id") else a.get("thread_id"))
        elif not to:
            return {"status": "error", "error": "I need at least one recipient."}, None, None
        cand["to"] = to
        target, title = ", ".join(to) or "the thread", cand["subject"] or "(No subject)"
    cand = {k: v for k, v in cand.items() if v not in (None, "", [])}
    card = {"action": "reply_email" if reply else "send_email", "target": target, "title": title,
            "details": (str(cand.get("body") or "")[:80] + "…") if cand.get("body") else "Will be sent now"}
    names = ("reply", "reply_to_message", "send_message", "send_email") if reply else (
        "send_message", "send_email", "send_gmail_message")
    return await _write_call(engine, "gmail", names, cand, card, park_key=title), None, None


async def gmail_send(engine, a: dict | None = None):
    return await _mail(engine, a or {}, reply=False)


async def gmail_reply(engine, a: dict | None = None):
    return await _mail(engine, a or {}, reply=True)


def _fn(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, **({"required": required} if required else {})}}}


_S, _I = {"type": "string"}, {"type": "integer"}
SCHEMAS.append(_fn("gmail_draft_read", "Read selected Gmail draft body, or list drafts by query.",
                   {"draft_id": _S, "query": _S}))
WRITE_SCHEMAS = [
    _fn("gmail_draft_update", "Edit selected draft in place after confirmation. Only changed fields. Never sends.",
        {"draft_id": _S, "subject": _S, "body": _S}),
    _fn("calendar_event_create", "Create a Google Calendar event after the driver says yes out loud. start is ISO 8601 or "
        "'tomorrow 10am'. Attendees are names or emails; a name matching several contacts returns choices to read out.",
        {"summary": _S, "start": _S, "duration_min": _I, "end": _S,
         "attendees": {"type": "array", "items": _S}, "meet": {"type": "boolean"}, "reminder_min": _I},
        ["summary", "start"]),
    _fn("calendar_event_update", "Change an event's title or time (get event_id from calendar_agenda_read). Confirmed aloud.",
        {"event_id": _S, "summary": _S, "start": _S, "end": _S}, ["event_id"]),
    _fn("calendar_event_delete", "Delete a calendar event (get event_id from calendar_agenda_read). Confirmed aloud.",
        {"event_id": _S, "summary": _S}, ["event_id"]),
    _fn("tasks_create", "Create a Google Task or reminder; due is ISO or 'today 5pm'. Confirmed aloud.",
        {"title": _S, "due": _S}, ["title"]),
    _fn("tasks_complete", "Mark a Google Task done (task_id from tasks_list_read). Confirmed aloud.",
        {"task_id": _S, "title": _S}, ["task_id"]),
    _fn("gmail_send", "Send an email after the driver hears the recipients, subject and gist and says yes. "
        "Give to/cc/bcc (emails or contact names), subject and body, or a draft_id to send a saved draft.",
        {"to": {"type": "array", "items": _S}, "cc": {"type": "array", "items": _S},
         "bcc": {"type": "array", "items": _S}, "subject": _S, "body": _S, "draft_id": _S}),
    _fn("gmail_reply", "Reply to an email thread after the driver says yes out loud (message_id from gmail_inbox_read).",
        {"message_id": _S, "thread_id": _S, "body": _S, "to": {"type": "array", "items": _S}}, ["body"]),
]
WRITE_CAPTIONS = {"calendar_event_create": "Creating calendar event", "calendar_event_update": "Updating calendar event",
                  "calendar_event_delete": "Deleting calendar event", "tasks_create": "Creating task",
                  "tasks_complete": "Completing task", "gmail_send": "Preparing email", "gmail_reply": "Preparing reply"}


def install(engine) -> bool:
    """Register all Layer 1 Google Workspace & Contacts tools idempotently onto ``engine.tools``."""
    tools = getattr(engine, "tools", None)
    if tools is None:
        return False

    async def _ws_status(**kw):
        return await workspace_connectors_status(engine, kw)

    async def _gmail(**kw):
        return await gmail_inbox_read(engine, kw)

    async def _cal(**kw):
        return await calendar_agenda_read(engine, kw)

    async def _drive(**kw):
        return await drive_files_read(engine, kw)

    async def _tasks(**kw):
        return await tasks_list_read(engine, kw)

    async def _contacts(**kw):
        return await contacts_read(engine, kw)

    async def _draft(**kw):
        return await gmail_draft_create(engine, kw)

    methods = {
        "workspace_connectors_status": _ws_status,
        "gmail_inbox_read": _gmail,
        "calendar_agenda_read": _cal,
        "drive_files_read": _drive,
        "tasks_list_read": _tasks,
        "contacts_read": _contacts,
        "gmail_draft_create": _draft,
        "gmail_draft_read": lambda **kw: gmail_draft_read(engine, kw),
        **{n: (lambda fn: (lambda **kw: fn(engine, kw)))(globals()[n]) for n in WRITE_TOOLS},
    }

    engine.mail_body_request = lambda text: mail_body_request(engine, text)
    if hasattr(tools, "extend"):
        existing = {
            ((s.get("function") or {}).get("name") if isinstance(s, dict) else None)
            for s in (getattr(tools, "schemas", None) or ())
        }
        if set(methods).issubset(existing):
            return True
        missing_schemas = [s for s in [*SCHEMAS, *WRITE_SCHEMAS] if (s.get("function") or {}).get("name") not in existing]
        missing_methods = {k: v for k, v in methods.items() if k not in existing}
        all_captions = {
            "workspace_connectors_status": "Checking Google apps",
            "gmail_inbox_read": "Checking Gmail inbox",
            "calendar_agenda_read": "Checking Google Calendar",
            "drive_files_read": "Searching Google Drive",
            "tasks_list_read": "Checking Google Tasks",
            "contacts_read": "Checking Google Contacts",
            "gmail_draft_create": "Creating Gmail draft",
            "gmail_draft_read": "Reading draft",
            "gmail_draft_update": "Editing draft",
            **WRITE_CAPTIONS,
        }
        tools.extend(
            missing_schemas,
            missing_methods,
            {k: v for k, v in all_captions.items() if k in missing_methods},
        )
    elif hasattr(tools, "register"):
        for schema in [*SCHEMAS, *WRITE_SCHEMAS]:
            fn = schema.get("function") or {}
            name = str(fn.get("name") or "")
            if name in methods:
                tools.register(name, str(fn.get("description") or name), fn.get("parameters") or {}, methods[name])
    else:
        return False

    extra = getattr(engine, "system_extra", None)
    hint = ("For Gmail inbox, Calendar agenda, Drive files/Docs, Tasks, or Contacts, call gmail_inbox_read, "
            "calendar_agenda_read, drive_files_read, tasks_list_read, or contacts_read (or workspace_connectors_status). "
            "For reply drafts first open the exact original via gmail_inbox_read(message_id), then gmail_draft_create with reply_to_message_id. Never send a draft request. Read back via gmail_draft_read and edit via gmail_draft_update. Never claim you cannot read inbox or contacts. To create, change or delete calendar events, make reminders or tasks, or send or reply to email, call calendar_event_create/update/delete, tasks_create/complete, gmail_send or gmail_reply; each asks the driver to confirm out loud.")
    if isinstance(extra, list) and hint not in extra:
        extra.append(hint)
    return True


__all__ = [
    "WRITE_SCHEMAS",
    "WRITE_TOOLS",
    "calendar_event_create",
    "gmail_send",
    "SCHEMAS",
    "calendar_agenda_read",
    "contacts_read",
    "drive_files_read",
    "execute_workspace_query",
    "gmail_draft_create",
    "gmail_inbox_read",
    "install",
    "tasks_list_read",
    "workspace_connectors_status",
]
