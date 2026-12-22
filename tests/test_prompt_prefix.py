"""A prompt prefix that stays byte-identical across turns, so the daemon can reuse its KV cache."""
import copy
import datetime as dt
import json

import pytest
from respond_rig import Rig, ScriptedLLM, make_rig, run, text

from cabin import tools as cabin_tools
from cabin.config import Settings
from cabin.pipeline.llm_service import CabinLLMMixin
from cabin.prompt_prefix import (
    LIVE_CLOSE,
    LIVE_OPEN,
    attach_live_context,
    stable_tool_order,
    static_prefix_enabled,
)

BLOCK = "\n\n" + LIVE_OPEN + "\nLIVE\n" + LIVE_CLOSE


def test_attach_appends_to_last_user_only_and_copies():
    history = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "ok"},
               {"role": "user", "content": "B"}]
    before = copy.deepcopy(history)
    out = attach_live_context(history, "LIVE")
    assert out is not history
    assert out[2]["content"] == "B" + BLOCK
    assert out[0] == before[0] and out[1] == before[1]
    assert history == before


def test_attach_after_tool_round_targets_last_user():
    history = [{"role": "user", "content": "A"},
               {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function",
                                                                     "function": {"name": "f", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "1", "content": "{}"}]
    before = copy.deepcopy(history)
    out = attach_live_context(history, "LIVE")
    assert out[0]["content"] == "A" + BLOCK
    assert out[1:] == before[1:]
    assert history == before


def test_attach_list_content_and_no_user():
    history = [{"role": "user", "content": [{"type": "text", "text": "A"}]}]
    before = copy.deepcopy(history)
    out = attach_live_context(history, "LIVE")
    assert out[0]["content"] == [{"type": "text", "text": "A"}, {"type": "text", "text": BLOCK}]
    assert history == before
    bare = [{"role": "assistant", "content": "hi"}]
    out = attach_live_context(bare, "LIVE")
    assert out == [{"role": "assistant", "content": "hi"}, {"role": "user", "content": LIVE_OPEN + "\nLIVE\n" + LIVE_CLOSE}]
    assert bare == [{"role": "assistant", "content": "hi"}]
    assert attach_live_context(bare, "") == bare and attach_live_context(bare, "") is not bare


def test_stable_tool_order_sorted_and_deduped():
    def fn(name, tag=""):
        return {"type": "function", "function": {"name": name, "description": tag}}
    out = stable_tool_order([fn("zeta"), fn("alpha", "first"), fn("mid"), fn("alpha", "second")])
    assert [s["function"]["name"] for s in out] == ["alpha", "mid", "zeta"]
    assert out[0]["function"]["description"] == "first"


def test_static_prefix_flag():
    def cfg(**kw):
        return Settings(dict(kw))
    assert static_prefix_enabled(cfg(LLM_PROVIDER="trt_edgellm")) is True
    assert static_prefix_enabled(cfg(LLM_PROVIDER="ollama")) is False
    assert static_prefix_enabled(cfg()) is False
    assert static_prefix_enabled(cfg(LLM_PROVIDER="ollama", PROMPT_STATIC_PREFIX="true")) is True
    assert static_prefix_enabled(cfg(LLM_PROVIDER="trt_edgellm", PROMPT_STATIC_PREFIX="false")) is False
    assert static_prefix_enabled(cfg(LLM_PROVIDER="trt_edgellm", PROMPT_STATIC_PREFIX="auto")) is True


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}


def test_system_prefix_is_byte_identical_across_minutes_and_gps(monkeypatch):
    rig = Rig(llm=None, schemas=[_tool("b_tool"), _tool("a_tool")], LLM_PROVIDER="trt_edgellm")
    eng = rig.eng
    snaps = []
    for minute, lat, lon, pct in ((5, 49.1951, 16.6068, 80.0), (47, 50.0755, 14.4378, 41.0)):
        eng.messages[:] = [{"role": "user", "content": "find a shop"}]
        monkeypatch.setattr(cabin_tools, "local_now", lambda v, m=minute: dt.datetime(2026, 1, 2, 9, m))
        eng.vehicle.fix_state, eng.vehicle.lat, eng.vehicle.lon, eng.vehicle.battery_pct = "fix", lat, lon, pct
        eng.system_extra = [f"Shop order open, total {minute} EUR."]
        msgs = eng._request_messages("")
        snaps.append((json.dumps(msgs[0]), json.dumps(stable_tool_order(eng.tools.schemas)), msgs))
    assert snaps[0][0] == snaps[1][0]
    assert snaps[0][1] == snaps[1][1]
    for _sys, _tools, msgs in snaps:
        last = msgs[-1]["content"]
        assert last.startswith("find a shop") and LIVE_OPEN in last and last.rstrip().endswith(LIVE_CLOSE)
        assert "Now:" in last and ("GPS" in last or "Car location" in last)
        assert "Battery" in last and "Shop order open" in last
        assert "Now:" not in msgs[0]["content"] and "Battery" not in msgs[0]["content"]
    assert "Battery 80%" in snaps[0][2][-1]["content"] and "Battery 41%" in snaps[1][2][-1]["content"]
    assert eng.messages[-1]["content"] == snaps[1][2][-1]["content"]


def test_legacy_prompt_unchanged_when_off():
    rig = Rig(llm=None, LLM_PROVIDER="ollama")
    s = rig.eng._system("x")["content"]
    assert "Now:" in s and s.endswith("\nx")
    rig.eng.messages.append({"role": "user", "content": "hi"})
    assert rig.eng._request_messages("x") == [rig.eng._system("x")] + rig.eng.messages


def test_mixin_attaches_live_context_without_touching_context():
    class Base:
        def __init__(self, *a, **k):
            pass

        def build_chat_completion_params(self, params_from_context):
            return {"messages": params_from_context["messages"]}

    class Svc(CabinLLMMixin, Base):
        _settings = None

    svc = Svc(system=lambda: {"role": "system", "content": "SYS"}, live=lambda: "LIVE", bypass_pii=True)
    ctx = [{"role": "system", "content": "old"}, {"role": "user", "content": "hi"}]
    before = copy.deepcopy(ctx)
    params = svc.build_chat_completion_params({"messages": ctx})
    assert params["messages"][0] == {"role": "system", "content": "SYS"}
    assert params["messages"][1]["content"] == "hi" + BLOCK
    assert ctx == before


class StubOrchestrator:
    """Narrows to a different subset on every call and records that it was asked."""

    def __init__(self):
        self.calls = 0

    def select_tools(self, schemas, user_text=""):
        self.calls += 1
        return schemas[: self.calls]


def test_respond_sends_identical_system_and_tools_on_two_turns(monkeypatch):
    llm = ScriptedLLM([text("Ok.")])
    rig = Rig(llm=llm, schemas=[_tool("c"), _tool("a"), _tool("b"), _tool("a")], LLM_PROVIDER="trt_edgellm")
    eng = rig.eng
    eng.orchestrator = StubOrchestrator()
    for minute, lat, pct in ((5, 49.1951, 80.0), (47, 50.0755, 41.0)):
        monkeypatch.setattr(cabin_tools, "local_now", lambda v, m=minute: dt.datetime(2026, 1, 2, 9, m))
        eng.vehicle.fix_state, eng.vehicle.lat, eng.vehicle.battery_pct = "fix", lat, pct
        run(rig.turn(f"question at {minute}", entry="respond"))
    assert len(llm.seen) == 2
    assert llm.seen[0][0] == llm.seen[1][0]
    assert json.dumps(llm.tools_seen[0]) == json.dumps(llm.tools_seen[1])
    assert [t["function"]["name"] for t in llm.tools_seen[0]] == ["a", "b", "c"]
    assert eng.orchestrator.calls == 0
    for seen, minute in zip(llm.seen, (5, 47)):
        newest_user = [m for m in seen if m["role"] == "user"][-1]["content"]
        assert f"question at {minute}" in newest_user and LIVE_OPEN in newest_user and "Now:" in newest_user
    users = [m["content"] for m in eng.messages if m["role"] == "user"]
    assert len(users) == 2 and all(u.count(LIVE_OPEN) == 1 for u in users)
    assert eng.messages[-1:] == [{"role": "assistant", "content": "Ok."}]


def test_respond_keeps_routing_and_legacy_system_when_off():
    llm = ScriptedLLM([text("Ok.")])
    rig = Rig(llm=llm, schemas=[_tool("c"), _tool("a")], LLM_PROVIDER="ollama")
    rig.eng.orchestrator = StubOrchestrator()
    run(rig.turn("hello", entry="respond"))
    assert rig.eng.orchestrator.calls == 1
    assert "Now:" in llm.seen[0][0]["content"] and LIVE_OPEN not in json.dumps(llm.seen[0])


def _pipecat_rig(provider, schemas):
    return make_rig("pipecat", llm=ScriptedLLM([text("Ok.")]), schemas=schemas, LLM_PROVIDER=provider)


def _bound_names(rig):
    return [t.name for t in rig.turn_loop.context.tools.standard_tools]


@pytest.mark.parametrize("provider, expected", [("trt_edgellm", ["a", "b", "c"]), ("ollama", ["c", "a", "b", "a"])])
def test_bind_tools_sorts_and_dedupes_only_in_static_mode(provider, expected):
    rig = _pipecat_rig(provider, [_tool("c"), _tool("a"), _tool("b"), _tool("a")])
    rig.turn_loop.bind_tools()
    assert _bound_names(rig) == expected


def test_sync_tools_does_not_narrow_per_turn_in_static_mode():
    rig = _pipecat_rig("trt_edgellm", [_tool("c"), _tool("a"), _tool("b")])
    rig.eng.orchestrator = StubOrchestrator()
    rig.turn_loop.bind_tools()
    rig.turn_loop.sync_tools("anything")
    assert rig.eng.orchestrator.calls == 0 and _bound_names(rig) == ["a", "b", "c"]
    off = _pipecat_rig("ollama", [_tool("c"), _tool("a"), _tool("b")])
    off.eng.orchestrator = StubOrchestrator()
    off.turn_loop.bind_tools()
    off.turn_loop.sync_tools("anything")
    assert off.eng.orchestrator.calls == 1 and _bound_names(off) == ["c"]


@pytest.mark.parametrize("provider, wired", [("trt_edgellm", True), ("ollama", False)])
def test_make_brain_passes_live_only_in_static_mode(monkeypatch, provider, wired):
    from cabin.pipeline import brain as brain_mod
    seen = {}

    def fake(cfg, **kw):
        seen.update(kw)
        raise NotImplementedError("stop")

    monkeypatch.setattr(brain_mod, "make_llm_service", fake)
    rig = Rig(llm=None, LLM_PROVIDER=provider)
    assert brain_mod.make_brain(rig.eng) is None
    assert (seen["live"] is not None) is wired


_LEGACY_RULES = (
    'Rules:\n'
    '- Your words are spoken aloud. Reply in 1–2 short sentences (max ~35 words). No lists, markdown, URLs or emoji. Say numbers the way a person would.\n'
    "- The screen shows rich cards from tools, so don't read every detail aloud; give the headline and the one thing that matters.\n"
    '- Use tools for anything about places, routes, charging, weather, current events or facts that may have changed. Never invent places, prices, hours or scores.\n'
    "- For anything about 'here', 'near me', 'my area' or local news, call web_search with local=true (news=true for news); to say where the car is, call get_current_location; for the date or time, call get_datetime.\n"
    "- For trips use plan_trip; for 'take me to'/'navigate' use navigate_to; for nearby things use find_places; for general questions use web_search.\n"
    '- Keep the driver safe: no long readouts, no video, no texting while driving.\n'
    "- The driver's words come from speech recognition and can be misheard. Ignore a garbled greeting at the start (the wake phrase, e.g. 'Hey, in homa' or 'Hello Swan'). When a name doesn't match anything but sounds like an item, place or option you just showed (e.g. 'Somersault' or 'SummerShock' for samosa), ask 'Did you mean samosa?' instead of saying it isn't there."
)


def _legacy_system(monkeypatch, extra, hint, **cfg):
    import datetime as dt

    monkeypatch.setattr(cabin_tools, "local_now", lambda v: dt.datetime(2030, 1, 2, 15, 4, tzinfo=dt.UTC))
    rig = Rig(llm=None, extra=extra, PROMPT_STATIC_PREFIX="false", VEHICLE_POWERTRAIN="ev", **cfg)
    return rig.eng._system(hint)["content"]


def test_legacy_prompt_is_unchanged_when_static_prefix_is_off(monkeypatch):
    state = ("Now: Wednesday January 2 2030, 3:04 PM. Car location: unknown, no GPS position yet "
             "(call get_current_location; never assume a city). Battery 82% (~254 mi range). Cabin 72°F.")
    assert _legacy_system(monkeypatch, [], "", metric=True, ASSISTANT_NAME="Zed", DRIVER_NAME="Sam") == (
        "You are Zed, the voice assistant built into a battery electric car. You are talking to the driver (Sam) while they "
        "drive.\n" + state + " Units: metric (km, °C).\n" + _LEGACY_RULES)
    assert _legacy_system(monkeypatch, ["EXTRA ONE", "EXTRA TWO"], "HINT", metric=False) == (
        "You are Aria, the voice assistant built into a battery electric car. You are talking to the driver (Driver) while "
        "they drive.\n" + state + " Units: imperial (miles, °F).\n" + _LEGACY_RULES
        + "\nEXTRA ONE\nEXTRA TWO\nHINT")


def test_snapshot_budget_keeps_dialogue_tools_and_current_context():
    from cabin.prompt_prefix import compact_snapshots, seal_live_context
    rows = [{"role": "user", "content": "first"}]
    seal_live_context(rows, "old")
    rows.extend([{"role": "tool", "content": "ok"}, {"role": "user", "content": "next"}])
    seal_live_context(rows, "current")
    before = list(rows)
    assert compact_snapshots(rows) == 0
    assert compact_snapshots(rows, 1) > 0
    assert rows[0]["content"] == "first" and "old" in before[0]["content"]
    assert rows[1:] == before[1:]


def test_contacts_serialized_once_inside_fence():
    import json
    from cabin.tools import tool_result_json
    from cabin.guard.firewall import wrap_untrusted
    people = [{"name": "Pilot"}]
    data = {"service": "contacts", "contacts": people, "content": wrap_untrusted("contacts", json.dumps(people))}
    out = tool_result_json(data)
    assert out.count("Pilot") == 1 and json.loads(out)["content"] == data["content"]
    assert data["contacts"] == people
