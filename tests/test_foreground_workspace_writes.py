"""Foreground Workspace writes: spoken confirm, contact choices, and parking when a service is not connected."""
from __future__ import annotations

import asyncio
import datetime as dt
from types import SimpleNamespace

from cabin.google import foreground_tools as ft
from cabin.google.mcp_http import ToolResult


class _Gate:
    def __init__(self, yes=True):
        self.yes, self.cards, self.audits = yes, [], []

    async def confirm(self, card):
        self.cards.append(card)
        return self.yes

    def audit(self, *a, **k):
        self.audits.append(a)

    async def say(self, text):
        self.spoken = text


class _Contacts:
    def __init__(self, book):
        self.book = book

    async def find(self, pid, name):
        return self.book.get(name.lower(), [])


class _Mcp:
    meet_field = "addGoogleMeet"

    def __init__(self, book=None):
        self.calls = []
        self.contacts = _Contacts(book or {})

    async def list_tools(self, service, pid=""):
        names = {"calendar": ["create_event", "update_event", "delete_event"], "tasks": ["create_task", "complete_task"],
                 "gmail": ["send_message", "reply"]}[service]
        props = {k: {} for k in ("summary", "startTime", "endTime", "timeZone", "attendees", "title", "scheduledDate",
                                 "scheduledTime", "to", "subject", "body", "eventId", self.meet_field, "reminders")}
        return [{"name": n, "inputSchema": {"properties": props}} for n in names]

    async def call_tool(self, service, tool, args, pid="", **kw):
        self.calls.append((service, tool, args, kw))
        return ToolResult(structured={"id": "ev1"})


class _Broker:
    def __init__(self):
        self.connected = []

    async def elicit_connect_app(self, pid, service, reason=""):
        self.connected.append(service)
        return True


def _engine(connected=("calendar", "tasks", "gmail"), book=None, yes=True):
    mcp, gate = _Mcp(book), _Gate(yes)
    enabled = set(connected)
    eng = SimpleNamespace(
        google=SimpleNamespace(service_enabled=lambda pid, s: s in enabled), google_mcp=mcp, google_gate=gate,
        orchestrator=SimpleNamespace(resolve_pid=lambda: "p1", broker=_Broker()),
        locale=SimpleNamespace(now=lambda: dt.datetime(2026, 12, 22, 9, 0), tz=SimpleNamespace(key="Asia/Kolkata")),
        emit=lambda *a: None)
    eng._enabled = enabled
    return eng


def test_one_hour_meet_tomorrow_ten_with_contact():
    eng = _engine(book={"john doe": ["john.doe@example.com"]})
    res, _, _ = asyncio.run(ft.calendar_event_create(
        eng, {"summary": "Sync", "start": "tomorrow 10am", "duration_min": 60, "attendees": ["John Doe"], "meet": True}))
    assert res["status"] == "done"
    service, tool, args, _ = eng.google_mcp.calls[0]
    assert (service, tool) == ("calendar", "create_event")
    assert args["startTime"] == "2026-12-23T10:00:00" and args["endTime"] == "2026-12-23T11:00:00"
    assert args["attendees"] == [{"email": "john.doe@example.com"}] and args["addGoogleMeet"] is True
    assert eng.google_gate.cards[0]["action"] == "create_event"       # the driver was asked first


def test_meet_uses_advertised_field_only_when_requested():
    fields = {"addGoogleMeetUrl", "addGoogleMeet", "createMeetLink"}
    for field in fields:
        for requested in (True, False):
            eng = _engine()
            eng.google_mcp.meet_field = field
            asyncio.run(ft.calendar_event_create(
                eng, {"summary": "Sync", "start": "tomorrow 10am", "meet": requested}))
            args = eng.google_mcp.calls[0][2]
            assert {k: args[k] for k in fields & args.keys()} == ({field: True} if requested else {})


def test_spoken_no_calls_nothing():
    eng = _engine(yes=False)
    res, _, _ = asyncio.run(ft.tasks_create(eng, {"title": "Call back", "due": "today 5pm"}))
    assert res["status"] == "cancelled" and eng.google_mcp.calls == []


def test_several_contacts_return_choices_without_a_call():
    eng = _engine(book={"john": ["john.a@example.com", "john.b@example.com", "john.c@example.com", "john.d@example.com"]})
    res, _, _ = asyncio.run(ft.calendar_event_create(eng, {"summary": "Sync", "start": "tomorrow 10am", "attendees": ["John"]}))
    assert res["status"] == "ambiguous" and len(res["candidates"]) == 3 and eng.google_mcp.calls == []


def test_unknown_contact_asks_for_an_address():
    res, _, _ = asyncio.run(ft.calendar_event_create(_engine(), {"summary": "Sync", "start": "tomorrow 10am", "attendees": ["Nobody"]}))
    assert res["status"] == "not_found"


def test_gmail_send_reads_back_then_sends():
    eng = _engine(book={"john doe": ["john.doe@example.com"]})
    res, _, _ = asyncio.run(ft.gmail_send(eng, {"to": ["John Doe"], "subject": "Hi", "body": "See you at ten"}))
    assert res["status"] == "done"
    assert eng.google_gate.cards[0]["action"] == "send_email" and eng.google_gate.cards[0]["target"] == "john.doe@example.com"
    assert eng.google_mcp.calls[0][1] == "send_message" and eng.google_mcp.calls[0][2]["to"] == ["john.doe@example.com"]


def test_missing_connector_parks_without_blocking_then_runs_once_connected():
    async def run():
        eng = _engine(connected=())
        res, _, _ = await ft.tasks_create(eng, {"title": "Pick up parcel"})
        assert res["status"] == "waiting_auth" and eng.google_mcp.calls == []   # returned at once
        eng._enabled.add("tasks")                                             # driver finishes the sign-in
        await asyncio.sleep(0.05)
        return eng
    eng = asyncio.run(run())
    assert eng.orchestrator.broker.connected == ["tasks"]
    assert eng.google_mcp.calls[0][1] == "create_task"


def test_write_tools_are_registered_and_classed_t2():
    from cabin.guard.classes import tool_class
    assert {s["function"]["name"] for s in ft.WRITE_SCHEMAS} == set(ft.WRITE_TOOLS)
    assert all(tool_class(n) == "T2" for n in ft.WRITE_TOOLS)


def test_threaded_draft_read_and_confirmed_edit():
    eng = _engine()
    mcp = eng.google_mcp

    async def specs(service, pid=""):
        return [{"name": name, "inputSchema": {"properties": {key: {}, "messageFormat": {}}}}
                for name, key in [("get_message", "messageId"), ("get_draft", "draftId")]]

    async def call(service, tool, args, **kwargs):
        mcp.calls.append((tool, args))
        return ToolResult(structured={"id": "m1" if tool == "get_message" else "d1",
                                      "threadId": "t1", "plaintextBody": "First version."})

    mcp.list_tools, mcp.call_tool = specs, call
    eng._timed_tool = lambda name, args: getattr(ft, name)(eng, args)
    args = {"to": "recipient@example.invalid", "subject": "Re: Review", "body": "First version."}

    async def scenario():
        assert "error" in (await ft.gmail_draft_create(eng, args))[0]
        await ft.gmail_inbox_read(eng, {"message_id": "m1"})
        assert mcp.calls[-1][1]["messageFormat"] == "PLAIN_TEXT"
        await ft.gmail_draft_create(eng, args)
        assert mcp.calls[-1][1]["replyToMessageId"] == "m1"
        assert eng.google_gate.cards[-1]["reply"]
        selection = ft.mail_body_request(eng, "Read me the body.")
        assert await ft.read_selected_body(eng, selection) == "First version."
        assert not ft.mail_body_request(eng, "Read me the body and send it.")
        assert "error" in (await ft.gmail_draft_update(eng, {"draft_id": "other", "body": "New"}))[0]
        await ft.gmail_draft_update(eng, {"body": "New"})
        assert mcp.calls[-1] == ("update_draft", {"draftId": "d1", "body": "New"})
        eng.google_gate.yes = False
        await ft.gmail_draft_update(eng, {"body": "Rejected"})
        assert [name for name, _ in mcp.calls] == ["get_message", "create_draft", "get_draft",
                                                  "get_draft", "update_draft", "get_draft"]
        eng.orchestrator.resolve_pid = lambda: "other"
        assert not ft.mail_body_request(eng, "Read it back.")
        assert "error" in (await ft.gmail_draft_update(eng, {"body": "Other"}))[0]

    asyncio.run(scenario())


def test_send_selected_draft_checks_consent_and_content():
    async def scenario(yes, change):
        eng = _engine(yes=yes)
        eng.messages = [{"role": "user", "content": "Send the draft."}]
        ft._mail_ref(eng, "p1", "draft", "d1")
        calls = []

        async def specs(service, pid):
            return [{"name": "send_message", "inputSchema": {"properties": {"draftId": {}}}}]

        async def call(service, tool, args, **kw):
            calls.append((tool, args))
            if tool == "get_draft":
                return ToolResult(structured={"id": "d1", "toRecipients": ["user@example.invalid"],
                                              "plaintextBody": "Changed" if change and len(calls) > 1 else "Text"})
            return ToolResult(structured={"id": "sent"})

        eng.google_mcp.list_tools, eng.google_mcp.call_tool = specs, call
        assert "error" in (await ft.gmail_send(eng, {"draft_id": "wrong"}))[0]
        res, _, _ = await ft.gmail_send(eng, {})
        assert eng.google_gate.cards[0]["target"] == "user@example.invalid"
        sends = [pair for pair in calls if pair[0] != "get_draft"]
        if yes and not change:
            assert sends == [("send_message", {"draftId": "d1"})]
            assert res["status"] == "done"
        else:
            assert not sends

    for yes, change in [(True, False), (False, False), (True, True)]:
        asyncio.run(scenario(yes, change))


def test_thread_reply_must_retain_thread_reference():
    eng = _engine()
    args = {"thread_id": "t1", "body": "Thanks."}
    assert "error" in asyncio.run(ft.gmail_reply(eng, args))[0]
    assert not eng.google_mcp.calls

    async def specs(service, pid):
        return [{"name": "send_message", "inputSchema": {"properties": {"replyThreadId": {}, "body": {}}}}]

    eng.google_mcp.list_tools = specs
    asyncio.run(ft.gmail_reply(eng, args))
    assert eng.google_mcp.calls[0][2] == {"replyThreadId": "t1", "body": "Thanks."}
