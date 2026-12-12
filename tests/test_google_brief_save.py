"""Brief to Drive and email: button, job, gate, save_doc arguments, sheet state. No network."""
import asyncio
import time
from types import SimpleNamespace

from aio_helper import aio
from test_agent_jobs import _Engine
from test_google_gate import FakeMcp

from cabin.agents.jobs import AgentJobs, Job
from cabin.agents.registry import AgentRegistry
from cabin.google import briefsave
from cabin.google.gate import Gate
from cabin.google.mcp_http import ToolResult
from cabin.google.workspace import Workspace

BRIEF = {
    "title": "Small tractors in Tamil Nadu",
    "overview": "Subsidies exist for small farmers.",
    "sections": [{"heading": "Prices", "claims": [
        {"text": "Mini tractors cost 3 to 7 lakh rupees.", "status": "confirmed",
         "sources": [{"url": "https://www.tn.gov.in/agri"}]},
        {"text": "One page says 50 percent.", "status": "conflicting", "sources": []},
    ]}],
    "questions_to_ask": ["What papers does the office need?"],
    "sources": [{"url": "https://www.tn.gov.in/agri", "title": "TN agriculture"}, {"url": "https://example.com/b"}],
}


class FakeGoogle:
    def __init__(self, connected=True, email="asha@example.com"):
        self.connected, self.email, self.opened = connected, email, []

    def status(self, pid):
        return {"connected": self.connected, "email": self.email}

    def open_url(self, url):
        self.opened.append(url)
        return True


def make(tmp_path, *, connected=True, email="asha@example.com", profiles=None, script=None, timeout=2.0):
    eng = _Engine()
    eng.google = FakeGoogle(connected, email)
    rows = [{"id": "asha", "role": "driver"}, {"id": "ravi", "role": "passenger"}] if profiles is None else profiles
    eng.driver_sheet = SimpleNamespace(profiles=SimpleNamespace(all=lambda: rows))

    async def say(text):
        eng.spoken.append(text)

    gate = Gate(eng, say=say, timeout=timeout, audit_path=tmp_path / "audit.jsonl")
    mcp = FakeMcp(script)
    eng.google_gate, eng.workspace = gate, Workspace(mcp, gate)
    eng.agents = AgentRegistry(eng)
    jobs = eng.agent_jobs = AgentJobs(eng)
    bw = briefsave.install(eng, jobs, eng.agents)
    jobs.remember_brief(Job("b1", "research", "q", {}, "t", brief=BRIEF))
    return eng, gate, mcp, jobs, bw


async def until(pred, limit=8.0):
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < limit, "condition not met in time"
        await asyncio.sleep(0.02)


def states(eng):
    return [v["workspace"] for k, v in eng.events if k == "brief_state"]


def last(eng, part):
    return states(eng)[-1][part]


def confirm_up(eng):
    return any(k == "card" and v and v.get("kind") == "confirm" for k, v in eng.events)


@aio
async def test_button_runs_a_job_and_the_gate_then_saves_with_title_and_sources(tmp_path):
    eng, gate, mcp, jobs, _ = make(tmp_path, script=[ToolResult({"id": "D1", "viewUrl": "https://docs.google.com/d/D1"}, "")])
    await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
    assert last(eng, "drive")["state"] == "saving"
    await until(lambda: confirm_up(eng))
    assert mcp.calls == []
    await gate.action({"answer": "yes"})
    await until(lambda: last(eng, "drive")["state"] == "saved")
    assert len(mcp.calls) == 1
    service, tool, args = mcp.calls[0][:3]
    assert (service, tool) == ("drive", "create_file")
    assert args["title"] == "Small tractors in Tamil Nadu"
    text = args["textContent"]
    assert "[Confirmed] Mini tractors cost 3 to 7 lakh rupees. (tn.gov.in)" in text
    assert "[Disagree] One page says 50 percent." in text
    assert "https://www.tn.gov.in/agri" in text and "https://example.com/b" in text
    assert "What papers does the office need?" in text
    job = next(iter(j for j in jobs.jobs.values() if j.agent == "workspace"))
    assert job.context["op"] == "save_drive"
    await jobs.close()


@aio
async def test_no_yes_means_no_call_and_the_button_is_idle_again(tmp_path):
    eng, gate, mcp, jobs, _ = make(tmp_path)
    await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
    await until(lambda: confirm_up(eng))
    await gate.action({"answer": "no"})
    await until(lambda: last(eng, "drive")["state"] == "idle")
    assert mcp.calls == []
    assert last(eng, "drive")["error"] == ""
    await jobs.close()


@aio
async def test_success_flips_the_sheet_to_open_in_drive_and_opens_the_url(tmp_path):
    url = "https://docs.google.com/document/d/D1/edit"
    eng, gate, _mcp, jobs, bw = make(tmp_path, script=[ToolResult({"id": "D1", "viewUrl": url}, "")])
    await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
    await until(lambda: confirm_up(eng))
    await gate.action({"answer": "yes"})
    await until(lambda: last(eng, "drive")["state"] == "saved")
    assert last(eng, "drive")["url"] == url
    assert jobs.open_brief("b1")
    opened = [v for k, v in eng.events if k == "brief"][-1]
    assert opened["workspace"]["drive"] == {"state": "saved", "url": url, "error": ""}
    await eng.action_handlers["brief_open_drive"]({"job_id": "b1"})
    assert eng.google.opened == [url]
    done = [c for c in eng.cards() if c.get("status") == "done"][-1]
    assert done["rows"][0]["value"] == "Saved to Drive."
    assert [a["key"] for a in done["actions"]] == ["brief_open_drive"] and done["actions"][0]["text"] == "Open in Drive"
    assert "Saved to Drive." in eng.spoken
    await jobs.close()
    assert bw is eng.brief_workspace


@aio
async def test_failure_shows_one_sentence(tmp_path):
    eng, gate, _mcp, jobs, _ = make(tmp_path, script=[ToolResult(None, "boom secret", True)])
    await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
    await until(lambda: confirm_up(eng))
    await gate.action({"answer": "yes"})
    await until(lambda: last(eng, "drive")["state"] == "failed")
    err = last(eng, "drive")["error"]
    assert err == "Google's drive service could not do that."
    assert "secret" not in err
    await jobs.close()


@aio
async def test_not_connected_or_no_driver_says_connect_first_and_calls_nothing(tmp_path):
    for kwargs in ({"connected": False}, {"profiles": [{"id": "ravi", "role": "passenger"}]}):
        eng, _gate, mcp, jobs, _ = make(tmp_path, **kwargs)
        await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
        assert last(eng, "drive") == {"state": "failed", "url": "", "error": "Connect Google in your profile first."}
        assert mcp.calls == [] and not [j for j in jobs.jobs.values() if j.agent == "workspace"]
        await jobs.close()


@aio
async def test_email_me_drafts_to_the_connected_account(tmp_path):
    eng, gate, mcp, jobs, _ = make(tmp_path, script=[ToolResult({"id": "M1"}, "")])
    await eng.action_handlers["brief_email_me"]({"job_id": "b1"})
    await until(lambda: confirm_up(eng))
    await gate.action({"answer": "yes"})
    await until(lambda: last(eng, "email")["state"] == "saved")
    service, tool, args = mcp.calls[0][:3]
    assert (service, tool) == ("gmail", "create_draft")
    assert args["to"] == ["asha@example.com"] and args["subject"] == BRIEF["title"]
    assert "https://example.com/b" in args["body"]
    await jobs.close()


@aio
async def test_email_without_a_known_address_asks_to_reconnect(tmp_path):
    eng, _gate, mcp, jobs, _ = make(tmp_path, email="")
    await eng.action_handlers["brief_email_me"]({"job_id": "b1"})
    assert last(eng, "email")["error"] == "Reconnect Google to enable email."
    assert mcp.calls == []
    await jobs.close()


@aio
async def test_second_tap_while_saving_is_ignored(tmp_path):
    eng, gate, mcp, jobs, _ = make(tmp_path)
    await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
    await eng.action_handlers["brief_save_drive"]({"job_id": "b1"})
    assert len([j for j in jobs.jobs.values() if j.agent == "workspace"]) == 1
    await until(lambda: confirm_up(eng))
    await gate.action({"answer": "no"})
    await until(lambda: last(eng, "drive")["state"] == "idle")
    assert mcp.calls == []
    await jobs.close()


def test_render_brief_is_plain_text_with_tags_and_sources():
    text = briefsave.render_brief(BRIEF)
    assert text.startswith("Small tractors in Tamil Nadu\n")
    assert "<" not in text
    assert text.index("Prices") < text.index("[Confirmed]") < text.index("Sources")
    assert "- TN agriculture: https://www.tn.gov.in/agri" in text


# ── profile Google row backend ──
class SlowGoogle(FakeGoogle):
    def __init__(self, fail=None):
        super().__init__(connected=False, email="")
        self.fail, self.gone = fail, asyncio.Event()

    async def connect(self, pid, via="screen"):
        if self.fail:
            raise self.fail
        await self.gone.wait()
        self.connected, self.email = True, "asha@example.com"
        return self.status(pid)

    async def disconnect(self, pid):
        self.connected, self.email = False, ""


@aio
async def test_google_row_connect_cancel_and_disconnect():
    from cabin.driver.google_tab import GoogleRow
    changes = []
    eng = SimpleNamespace(google=SlowGoogle())
    row = GoogleRow(eng, lambda: changes.append(1))
    assert row.state("asha") == {
        "available": True,
        "connected": False,
        "email": "",
        "busy": False,
        "error": "",
        "services": {},
        "qr_url": "",
        "qr_image": "",
        "app_label": "",
    }
    await row.connect({"id": "asha"})
    assert row.state("asha")["busy"] is True
    await row.connect({"id": "ravi"})                        # one sign-in at a time
    await row.cancel()
    assert row.state("asha")["busy"] is False
    await row.connect({"id": "asha"})
    eng.google.gone.set()
    await until(lambda: row.state("asha")["connected"])
    assert row.state("asha")["email"] == "a…@example.com" and row.state("asha")["busy"] is False
    await row.disconnect({"id": "asha"})
    assert row.state("asha")["connected"] is False and len(changes) >= 4


@aio
async def test_google_row_failure_is_one_sentence_and_absent_service_hides_row():
    from cabin.driver.google_tab import GoogleRow
    from cabin.google.account import GoogleError
    eng = SimpleNamespace(google=SlowGoogle(fail=GoogleError("Google sign-in timed out.")))
    row = GoogleRow(eng, lambda: None)
    await row.connect({"id": "asha"})
    await until(lambda: row.state("asha")["error"])
    assert row.state("asha")["error"] == "Google sign-in timed out." and not row.state("asha")["busy"]
    assert GoogleRow(SimpleNamespace(), lambda: None).state("asha")["available"] is False
    assert set(row.handlers()) == {"driver_google_connect", "driver_google_disconnect", "driver_google_cancel",
                                   "driver_google_disable", "driver_google_enable"}


def test_controller_merges_brief_state_without_opening_the_sheet():
    from cabin.controller import AssistantController
    ctl = AssistantController()
    ctl.apply("brief", {**BRIEF, "job_id": "b1"})
    ctl.closeBrief()
    ctl.apply("brief_state", {"job_id": "other", "workspace": {"drive": {"state": "saved"}}})
    assert "workspace" not in ctl._brief
    ctl.apply("brief_state", {"job_id": "b1", "workspace": {"drive": {"state": "saved"}}})
    assert ctl._brief["workspace"]["drive"]["state"] == "saved" and ctl._brief_open is False
    sent = []
    ctl.actionTriggered.connect(lambda k, p: sent.append((k, dict(p))))
    ctl.triggerAction("brief_save_drive")
    assert sent == [("brief_save_drive", {"job_id": "b1"})]


def test_render_brief_html_formats_gemini_sections_and_escapes_html():
    from cabin.google.briefsave import render_brief_html

    doc = render_brief_html({
        **BRIEF,
        "overview": "<script>alert(1)</script> Subsidies exist.",
    })
    assert doc.startswith("<!DOCTYPE html>")
    assert "<h1>Small tractors in Tamil Nadu</h1>" in doc
    assert "<h2>Executive Summary</h2>" in doc
    assert "<h2>Key Findings Summary</h2>" in doc
    assert "<table" in doc and "<h2>Sources</h2>" in doc and "<a href='https://www.tn.gov.in/agri'>" in doc
    assert "<script>" not in doc and "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
    assert doc.count("Mini tractors cost 3 to 7 lakh rupees.") == 1


@aio
async def test_workspace_agent_infers_op_pid_and_job_id_from_llm_call(tmp_path):
    url = "https://docs.google.com/document/d/D9/edit"
    eng, gate, mcp, jobs, _ = make(tmp_path, script=[ToolResult({"id": "D9", "viewUrl": url}, "")])
    call = asyncio.ensure_future(eng.tools.run(
        "agent_workspace",
        {"request": "Save the research brief to my Google Drive", "context": {"job_id": "b1", "destination": "google_drive"}},
    ))
    await until(lambda: confirm_up(eng))
    await gate.action({"answer": "yes"})
    res, _card, _nav = await call
    assert res["ok"] is True
    assert mcp.calls[0][:2] == ("drive", "create_file")
    assert mcp.calls[0][2]["contentMimeType"] == "text/html"
    assert "<h2>Executive Summary</h2>" in mcp.calls[0][2]["textContent"]
    assert last(eng, "drive")["state"] == "saved"
    assert briefsave.SAVE_RE.fullmatch("okay can you save this research into my drive")
    await jobs.close()
