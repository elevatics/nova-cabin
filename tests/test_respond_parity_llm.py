"""Characterization of the LLM client and prompt: ChatClient tool-call assembly, per-round system prompt,
usage/cost records (items 12, 13 and 15 of the plan's no-test list)."""
import asyncio
import json

import httpx
from respond_rig import Rig, ScriptedLLM, Telemetry, call, engine_only, needs_increment, run, text

from cabin.brain.compound import COMPOUND_HINT
from cabin.llm import ChatClient


# ── 12. ChatClient tool-call assembly ────────────────────────────
def sse(*chunks):
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def delta(**d):
    return {"choices": [{"delta": d}]}


def tc(**kw):
    return delta(tool_calls=[kw])


def chat(body):
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=body)))
    return ChatClient(http, {"provider": "openai", "label": "X", "base_url": "http://x", "api_key": "k",
                             "model": "m"})


def events(body):
    async def go():
        return [ev async for ev in chat(body).stream([{"role": "user", "content": "hi"}], [])]
    return asyncio.run(go())


def calls_of(evs):
    return next(v for k, v in evs if k == "tool_calls")


def test_chunks_without_index_are_matched_by_id_and_continuations_join_the_last_call():
    evs = events(sse(
        tc(id="a", function={"name": "f", "arguments": '{"x"'}),
        tc(function={"arguments": ": 1}"}),
        tc(id="b", function={"name": "g", "arguments": "{}"}),
        tc(id="a", function={"arguments": " "})))
    assert calls_of(evs) == [{"id": "a", "name": "f", "arguments": '{"x": 1} '},
                             {"id": "b", "name": "g", "arguments": "{}"}]
    assert evs[-1] == ("done", "tool_calls")


def test_missing_ids_get_positional_fallbacks_and_calls_are_sorted_by_index():
    evs = events(sse(
        tc(index=1, function={"name": "g", "arguments": "{"}),
        tc(index=0, function={"name": "f", "arguments": "{}"}),
        tc(index=1, function={"arguments": "}"})))
    assert calls_of(evs) == [{"id": "call_0", "name": "f", "arguments": "{}"},
                             {"id": "call_1", "name": "g", "arguments": "{}"}]


def test_indexed_multiple_calls_with_split_names_and_arguments():
    evs = events(sse(
        tc(index=0, id="a", function={"name": "get_", "arguments": ""}),
        tc(index=1, id="b", function={"name": "two", "arguments": '{"q":'}),
        tc(index=0, function={"name": "one", "arguments": "{}"}),
        tc(index=1, function={"arguments": '"z"}'}),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}))
    assert calls_of(evs) == [{"id": "a", "name": "get_one", "arguments": "{}"},
                             {"id": "b", "name": "two", "arguments": '{"q":"z"}'}]


def test_text_streams_first_then_calls_then_usage_then_done():
    evs = events(sse(delta(content="Hi "), tc(index=0, id="a", function={"name": "f", "arguments": "{}"}),
                     {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
                     {"choices": [{"delta": {}, "finish_reason": "stop"}]}))
    assert [k for k, _ in evs] == ["text", "tool_calls", "usage", "done"]
    assert evs[-1] == ("done", "stop")                 # explicit finish_reason wins over the inferred one


def test_malformed_lines_and_non_data_lines_are_skipped_and_plain_text_ends_with_stop():
    body = b": ping\n\ndata: {not json\n\n" + sse(delta(content="ok"))
    assert events(body) == [("text", "ok"), ("done", "stop")]


# ── 13. per-round system prompt ──────────────────────────────────
def system_for(**vehicle):
    rig = Rig(llm=None)
    for k, v in vehicle.items():
        setattr(rig.eng.vehicle, k, v)
    return rig.eng, rig.eng._system


def location_line(system):
    s = system["content"]
    start = s.index("Car location: ")
    end = s.index(" Battery", start)
    fuel = s.find(" Fuel ", start, end)
    return s[start:fuel if fuel >= 0 else end]


def test_system_location_branches():
    _eng, system = system_for(fix_state="fix", place_resolved=True, place="Brno", lat=49.1951, lon=16.6068)
    assert location_line(system()) == "Car location: Brno (49.1951,16.6068), from the GPS."
    _eng, system = system_for(fix_state="last", place_resolved=False, lat=49.1951, lon=16.6068)
    assert "GPS 49.1951,16.6068, city not looked up yet (call get_current_location)." in location_line(system())
    _eng, system = system_for(fix_state="sim")
    assert "unknown, no GPS position yet (call get_current_location; never assume a city)." in location_line(system())


def test_system_has_identity_units_and_vehicle_state():
    rig = Rig(llm=None, metric=False, ASSISTANT_NAME="Zed", DRIVER_NAME="Sam")
    s = rig.eng._system()
    assert s["role"] == "system"
    assert s["content"].startswith("You are Zed, the voice assistant built into a ")
    assert "(Sam)" in s["content"] and "Units: imperial (miles, °F)." in s["content"]
    assert "Units: metric" in Rig(llm=None, metric=True).eng._system()["content"]
    assert "Rules:\n- Your words are spoken aloud." in s["content"]


def test_system_extra_lines_follow_the_rules_in_order_and_the_hint_is_last():
    rig = Rig(llm=None, extra=["EXTRA ONE", "EXTRA TWO"])
    s = rig.eng._system("HINT")["content"]
    assert s.index("Keep the driver safe") < s.index("\nEXTRA ONE") < s.index("\nEXTRA TWO") < s.index("\nHINT")
    assert s.endswith("\nEXTRA TWO\nHINT")
    assert rig.eng._system()["content"].endswith("\nEXTRA TWO")


@needs_increment(3)
def test_system_is_rebuilt_every_round_with_extra_and_compound_hint(brain):
    rig = brain(llm=ScriptedLLM([call("get_datetime", {"n": 1})], [text("Done now.")]), planner=True,
                extra=["EXTRA ONE"])
    run(rig.turn("set it to 20 degrees and find shopping centres"))
    for system in rig.llm.systems:
        assert system.index("EXTRA ONE") < system.index(COMPOUND_HINT)
        assert "Already done this turn, do not call again: set_climate" in system
    assert len(rig.llm.seen) == 2 and rig.llm.seen[0][0]["role"] == "system"
    assert all(m["role"] != "system" for m in rig.messages)


# ── 15. usage / cost record per round ────────────────────────────
@needs_increment(2)
def test_one_llm_record_per_round_with_usage_cost_and_timing(brain):
    rig = brain(llm=ScriptedLLM(
        [call("get_datetime"), ("usage", {"prompt_tokens": 100, "completion_tokens": 5, "cost": 0.002})],
        [text("Done now.")]))
    tel = rig.eng.telemetry = Telemetry()
    run(rig.turn("tell me something"))
    assert len(tel.llms) == 2
    model, provider, pt, ct, cost, first_s, total_s = tel.llms[0]
    assert (model, provider, pt, ct, cost) == ("fake-model", "fake", 100, 5, 0.002)
    assert 0 <= first_s <= total_s
    assert tel.llms[1][2:5] == (0, 0, 0.0)                 # no usage reported -> zeros


def test_llm_record_is_written_even_when_the_stream_raises(brain):
    rig = brain(llm=ScriptedLLM(RuntimeError("down")))
    tel = rig.eng.telemetry = Telemetry()
    run(rig.turn("hello there"))
    assert len(tel.llms) == 1 and tel.llms[0][5] is None


@engine_only
def test_anthropic_client_sends_no_stream_options_and_records_zero_usage(brain):
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, content=sse(delta(content="Fine."), {"choices": [{"delta": {}, "finish_reason": "stop"}]}))
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = ChatClient(http, {"provider": "anthropic", "label": "A", "base_url": "http://x", "api_key": "k",
                               "model": "claude-x"})
    rig = brain(llm=client)
    tel = rig.eng.telemetry = Telemetry()
    run(rig.turn("hello there"))
    assert client.usage_ok is False and "stream_options" not in bodies[0]
    assert len(tel.llms) == 1
    model, provider, pt, ct, cost, first_s, _total_s = tel.llms[0]
    assert (model, provider, pt, ct, cost) == ("claude-x", "anthropic", 0, 0, 0.0) and first_s is not None
