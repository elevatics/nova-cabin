"""Fixed-code Workspace actions: no model inside. Each one goes through the spoken-yes gate before it calls Google.

``save_doc`` (Drive ``create_file``), ``draft_email`` (Gmail ``create_draft``; sending is never offered),
``create_event`` (Calendar ``create_event``) and ``create_task`` (Tasks ``create_task``). The Tasks tool schema has
not been read from the live server, so its arguments follow the other services' naming and go through the same
generic call.
"""
from __future__ import annotations

import json
import logging
import re
from email.utils import parseaddr

from .account import GoogleError
from .gate import Gate
from .mcp_http import (
    CALENDAR_WRITES,
    InputRequired,
    McpError,
    McpHttp,
    ToolResult,
    proposed_attendees,
)

log = logging.getLogger("google.workspace")

MAX_ELICITATIONS = 2

NO_INVITES_NOTE = "Some people were not confirmed with the driver, so they were not added and no invite was sent to them."
NO_INVITES_SPOKEN = "I left off anyone you didn't confirm, so no invite went to them."


class Unresolved(GoogleError):
    """An attendee given by name has no single address in Contacts. Nothing was asked or sent."""


class Declined(GoogleError):
    """The driver said no, or did not answer in time. Nothing was sent to Google."""


_MAILBOX = re.compile(r"^[^@\s,;<>\"()\[\]\\]+@[^@\s,;<>\"()\[\]\\]+\.[^@\s,;<>\"()\[\]\\]+$")


def mailbox(value) -> str | None:
    """The lowercased address when ``value`` is exactly one plain mailbox, else None."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    if parseaddr(v) != ("", v) or not _MAILBOX.match(v):
        return None
    return v.lower()


def clean_name(value) -> str | None:
    v = str(value).strip() if value else ""
    return v if v and "@" not in v and "," not in v else None


async def resolve_recipients(mcp: McpHttp, pid: str, raw: str | list[str] | None, *, field_name: str = "to") -> list[str]:
    """Resolve email addresses or contact names via Google Contacts into validated mailboxes."""
    if not raw:
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in re.split(r"[,;]", raw) if part.strip()]
    else:
        items = [str(part).strip() for part in raw if str(part).strip()]
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        addr = mailbox(item)
        if addr is not None:
            if addr not in seen:
                seen.add(addr)
                out.append(addr)
            continue
        if "@" in item:
            raise Unresolved(f"'{item}' is not a valid email address for {field_name}.")
        who = clean_name(item)
        if not who:
            raise Unresolved(f"I couldn't tell who to put in {field_name}.")
        found = [a for a in await mcp.contacts.find(pid, who) if mailbox(a)]
        if not found:
            raise Unresolved(f"I couldn't find {who}'s email in your Contacts.")
        if len(found) > 1:
            raise Unresolved(
                f"{who} has multiple email addresses in Contacts ({', '.join(found[:3])}). Please say which one to use."
            )
        if found[0] not in seen:
            seen.add(found[0])
            out.append(found[0])
    return out


async def resolve_attendees(mcp: McpHttp, pid: str, proposed: list) -> list[dict]:
    """Every proposed attendee as ``{"email", "label"?, "displayName"?}``, one valid address each. A bare name is
    looked up in Contacts and must give exactly one address; an address the model supplied is used alone (its
    display name is ignored, so the spoken card always shows the address). Never guesses."""
    out: dict[str, dict] = {}
    for item in proposed:
        email = name = None
        if isinstance(item, dict):
            email, name = item.get("email"), item.get("displayName")
        elif isinstance(item, str):
            email, name = (item, None) if "@" in item else (None, item)
        if email:
            addr = mailbox(email)
            if addr is None:
                raise Unresolved("One of the email addresses wasn't valid, so I didn't create the event.")
            out.setdefault(addr, {"email": addr, "label": addr})
            continue
        who = clean_name(name)
        if not who:
            raise Unresolved("I couldn't tell who to invite.")
        found = [a for a in await mcp.contacts.find(pid, who) if mailbox(a)]
        if len(found) != 1:
            raise Unresolved(f"I couldn't find {who}'s email." if not found else
                             f"{who} has more than one email address, so I didn't invite them.")
        out.setdefault(found[0], {"email": found[0], "displayName": who, "label": f"{who}, {found[0]}"})
    return list(out.values())


def payload(res: ToolResult) -> dict:
    """The result object: ``structuredContent``, else the JSON in the text block, else empty."""
    if res.structured is not None:
        return res.structured
    try:
        obj = json.loads(res.text)
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


async def _has_guests(mcp: McpHttp, pid: str, args: dict, approved: list[dict]) -> bool:
    """True when the event being updated already has guests besides the driver and the approved ones. Unknown
    counts as yes, so the card warns."""
    try:
        res = await mcp.call_tool("calendar", "get_event", {"eventId": args.get("eventId"), "calendarId": "primary"},
                                  pid=pid)
    except (GoogleError, McpError):
        return True
    if isinstance(res, InputRequired):
        return True
    body = payload(res)
    if not isinstance(body.get("attendees"), list):
        return not body
    mine = {a["email"] for a in approved}
    return any(isinstance(g, dict) and not g.get("self") and str(g.get("email", "")).lower() not in mine
               for g in body["attendees"])


async def gated_call(
    mcp: McpHttp,
    gate: Gate,
    pid: str,
    service: str,
    tool: str,
    args: dict,
    card: dict,
    *,
    pre_approved: bool = False,
    broker=None,
) -> ToolResult:
    """Ask the driver, call the tool, answer Google's own question once more if it asks, and audit the outcome."""
    action = str(card.get("action") or tool)
    card = {"service": service, "tool": tool, **card}
    approved: list[dict] | None = None
    if service == "calendar" and tool in CALENDAR_WRITES:
        approved = await resolve_attendees(mcp, pid, proposed_attendees(args)) or None
        if approved:
            card = {**card, "attendees": [a["label"] for a in approved],
                    "details": "Google will email them an invite"}
            if tool == "update_event" and await _has_guests(mcp, pid, args, approved):
                card["notifies_guests"] = True
            approved = [{k: v for k, v in a.items() if k != "label"} for a in approved]
    extra = {"approved_attendees": approved} if service == "calendar" and tool in CALENDAR_WRITES else {}
    if not pre_approved and not await gate.confirm(card):
        gate.audit(action, service, pid, False)
        raise Declined("Okay, cancelled.")
    state: str | None = None
    responses: dict | None = None
    try:
        for _ in range(MAX_ELICITATIONS + 1):
            res = await mcp.call_tool(service, tool, args, pid=pid, request_state=state, input_responses=responses,
                                      **extra)
            if isinstance(res, InputRequired):
                if broker is not None:
                    from ..orchestration.elicitation import ElicitationRequest

                    if broker.safe_once_choice(res) is None:
                        responses = None
                    elif gate.same_action(card, res):
                        responses = res.responses(broker.safe_once_choice(res))
                    else:
                        ok, choice = await broker.elicit_one_time(
                            ElicitationRequest(
                                id=f"mcp-{service}-{tool}",
                                source="mcp_server",
                                service=service,
                                tool=f"{service}_{tool}",
                                title=str(card.get("title") or f"Allow {service}"),
                                message=res.message or gate.question(card),
                                choices=list(res.choices),
                                request_state=res.request_state,
                            ),
                            speak=True,
                        )
                        responses = res.responses(choice) if ok and choice else None
                else:
                    responses = await gate.elicit(card, res)
                if responses is None:
                    gate.audit(action, service, pid, False)
                    raise Declined("Okay, cancelled.")
                state = res.request_state
                continue
            break
        else:
            raise McpError("Google kept asking for confirmation.")
    except Declined:
        raise
    except Exception:
        gate.audit(action, service, pid, False)
        raise
    out = payload(res)
    gate.audit(action, service, pid, not res.is_error, {"id": out.get("id", "")} if out.get("id") else None)
    if res.is_error:
        raise McpError(f"Google's {service} service could not do that.")
    return res


class Workspace:
    def __init__(self, mcp: McpHttp, gate: Gate) -> None:
        self.mcp = mcp
        self.gate = gate

    async def save_doc(self, pid: str, title: str, text: str, html: str | None = None, *,
                       pre_approved: bool = False, broker=None) -> dict:
        args = {"title": title, "textContent": html if html is not None else text,
                "contentMimeType": "text/html" if html is not None else "text/plain"}
        card = {"action": "save_doc", "target": "Drive", "title": title, "details": f"{len(text.split())} words"}
        out = payload(await gated_call(
            self.mcp, self.gate, pid, "drive", "create_file", args, card,
            pre_approved=pre_approved, broker=broker,
        ))
        return {"id": out.get("id", ""), "url": out.get("viewUrl", "")}

    async def draft_email(
        self,
        pid: str,
        to: str | list[str],
        subject: str,
        body: str,
        *,
        cc: str | list[str] | None = None,
        bcc: str | list[str] | None = None,
        reply_to_message_id: str | None = None,
        broker=None,
    ) -> dict:
        recipients = await resolve_recipients(self.mcp, pid, to, field_name="to")
        if not recipients:
            raise Unresolved("I need at least one recipient for the draft.")
        cc_list = await resolve_recipients(self.mcp, pid, cc, field_name="cc")
        bcc_list = await resolve_recipients(self.mcp, pid, bcc, field_name="bcc")
        args: dict = {"to": recipients, "subject": subject, "body": body}
        if cc_list:
            args["cc"] = cc_list
        if bcc_list:
            args["bcc"] = bcc_list
        if reply_to_message_id:
            args["replyToMessageId"] = str(reply_to_message_id).strip()
        detail_parts = ["Gmail reply draft (not sent)" if reply_to_message_id else "Gmail draft (not sent)"]
        if cc_list:
            detail_parts.append(f"CC: {', '.join(cc_list)}")
        if bcc_list:
            detail_parts.append(f"BCC: {', '.join(bcc_list)}")
        card = {"action": "draft_email", "reply": bool(reply_to_message_id), "target": ", ".join(recipients), "title": subject, "details": " · ".join(detail_parts)}
        out = payload(await gated_call(self.mcp, self.gate, pid, "gmail", "create_draft", args, card, broker=broker))
        return {"id": out.get("id", ""), "url": out.get("viewUrl", ""),
                **({"thread_id": out.get("threadId")} if reply_to_message_id else {})}

    async def create_event(self, pid: str, summary: str, start: str, end: str, tz: str = "Asia/Kolkata",
                           attendees: list[str] | None = None, description: str | None = None) -> dict:
        args: dict = {"summary": summary, "startTime": start, "endTime": end, "timeZone": tz}
        if attendees:
            args["attendees"] = [{"email": a} if "@" in a else {"displayName": a} for a in attendees]
        if description:
            args["description"] = description
        card = {"action": "create_event", "target": f"{start} to {end}", "title": summary, "details": "Only you"}
        res = await gated_call(self.mcp, self.gate, pid, "calendar", "create_event", args, card)
        out = payload(res)
        result = {"id": out.get("id", ""), "url": out.get("htmlLink") or out.get("viewUrl", "")}
        if res.attendees_dropped:
            result["attendees_dropped"] = res.attendees_dropped
            result["note"] = NO_INVITES_SPOKEN
        return result

    async def create_task(self, pid: str, title: str, *, date: str | None = None, time: str | None = None,
                          description: str | None = None, deadline: str | None = None,
                          tz: str | None = None) -> dict:
        """Tasks ``create_task``. ``date`` is when to do it (YYYY-MM-DD), ``time`` HH:MM:SS on that date;
        ``deadline`` (YYYY-MM-DD) only when the driver said "due" or "deadline"."""
        args: dict = {"title": title}
        if date:
            args["scheduledDate"] = date
            locale = getattr(getattr(self.gate, "engine", None), "locale", None)
            args["timeZone"] = tz or (locale.tz.key if locale is not None else "Asia/Kolkata")
            if time:
                args["scheduledTime"] = time
        if deadline:
            args["deadlineDate"] = deadline
        if description:
            args["description"] = description
        when = " ".join(x for x in (date, time[:5] if time else None) if x) or (f"due {deadline}" if deadline else "")
        card = {"action": "create_task", "target": "Tasks", "title": title, "details": when}
        out = payload(await gated_call(self.mcp, self.gate, pid, "tasks", "create_task", args, card))
        return {"id": out.get("id", "")}
