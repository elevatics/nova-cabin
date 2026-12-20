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
    def __init__(self, book=None):
        self.calls = []
        self.contacts = _Contacts(book or {})

    async def list_tools(self, service, pid=""):
        names = {"calendar": ["create_event", "update_event", "delete_event"], "tasks": ["create_task", "complete_task"],
                 "gmail": ["send_message", "reply"]}[service]
        props = {k: {} for k in ("summary", "startTime", "endTime", "timeZone", "attendees", "title", "scheduledDate",
                                 "scheduledTime", "to", "subject", "body", "eventId", "addGoogleMeet", "reminders")}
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
