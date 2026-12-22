"""``LLM_PIPELINE=pipecat``: tools through Pipecat function calling (schemas, handlers, rounds, barge-in)."""
import asyncio
import json
import re
import time

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.observers.base_observer import BaseObserver, FramePushed
from respond_rig import ScriptedLLM, Telemetry, call, calls, make_rig, run, said, text, tool_msgs

from cabin.pipeline.tool_handlers import normalise_history, protected, tool_names, tools_schema
from cabin.telemetry.spans import TurnSpans
from cabin.tools import SCHEMAS

PLACES = {"type": "function", "function": {
    "name": "find_places", "description": "Find places.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "What"}},
                   "required": ["query"]}}}
CLOCK = {"type": "function", "function": {"name": "get_datetime", "description": "Now.", "parameters": {"type": "object", "properties": {}}}}
CLIMATE = {"type": "function", "function": {"name": "set_climate", "description": "Climate.", "parameters": {
    "type": "object", "properties": {"temperature_f": {"type": "number"}}}}}
AGENT = {"type": "function", "function": {"name": "agent_research", "description": "Ask the research agent.",
                                          "parameters": {"type": "object", "properties": {"request": {"type": "string"}}}}}
ASK = "tell me something"                                           # no planner rule, no forced call: Pipecat takes it


def _strip_time(messages):
    return json.loads(re.sub(r'\\"as_of\\": \\"[^\\"]*\\"', '\\"as_of\\": \\"T\\"', json.dumps(messages)))


# ── schemas ──────────────────────────────────────────────────────
def test_tool_schemas_convert_to_the_pipecat_tools_schema_and_back_to_the_provider_format():
    tools = tools_schema(SCHEMAS)
    assert [t.name for t in tools.standard_tools] == list(tool_names(SCHEMAS))
    sent = {t["function"]["name"]: t["function"] for t in OpenAILLMAdapter().to_provider_tools_format(tools)}
    for fn in (s["function"] for s in SCHEMAS):
        assert sent[fn["name"]]["description"] == fn["description"]
        assert sent[fn["name"]]["parameters"]["properties"] == (fn.get("parameters") or {}).get("properties", {})
        assert sent[fn["name"]]["parameters"]["required"] == (fn.get("parameters") or {}).get("required", [])


def test_the_model_is_offered_the_toolbox_schemas_on_pipecat_turns():
    rig = make_rig("pipecat", llm=ScriptedLLM([text("Fine.")]), schemas=[PLACES, CLOCK])
    run(rig.turn(ASK))
    names = [t["function"]["name"] for t in rig.llm.tools_seen[0]]
    assert names == ["find_places", "get_datetime"]
    assert rig.llm.tools_seen[0][0]["function"]["parameters"]["required"] == ["query"]


def test_tools_registered_after_the_pipeline_was_built_are_picked_up_at_the_next_turn():
    rig = make_rig("pipecat", llm=ScriptedLLM([text("One.")], [text("Two.")]), schemas=[PLACES])

    async def go():
        await rig.turn(ASK)
        rig.eng.tools.schemas.append(CLOCK)                         # what a plugin or an agent registration does
        await rig.turn("and another thing")
    run(go())
    assert [len(t) for t in rig.llm.tools_seen] == [1, 2]


def test_payment_and_job_tools_are_the_protected_ones():
    assert protected("pay_list_cards") and protected("agent_research") and protected("shop_request_checkout")
    assert not protected("find_places") and not protected("shop_find_places") and not protected("set_climate")


# ── a tool round, same messages as the engine loop ──────────────
def test_single_tool_call_stores_the_engine_loops_messages():
    out = {}
    for kind in ("engine", "pipecat"):
        rig = make_rig(kind, llm=ScriptedLLM([call("get_datetime", id="c1")], [text("It is noon.")]),
                       schemas=[CLOCK])
        run(rig.turn(ASK))
        out[kind] = rig
    engine, pipecat = _strip_time(out["engine"].messages), _strip_time(out["pipecat"].messages)
    assert [m["role"] for m in pipecat] == ["user", "assistant", "tool", "assistant"]
    assert pipecat == engine
    assert pipecat[1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_datetime", "arguments": "{}"}}]}
    assert pipecat[2] == {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true, "as_of": "T"}'}
    assert said(out["pipecat"]) == said(out["engine"]) == ["It is noon."]


def test_pipecat_takes_the_tool_turn(caplog):
    caplog.set_level("INFO", logger="engine")
    rig = make_rig("pipecat", llm=ScriptedLLM([call("get_datetime")], [text("It is noon.")]), schemas=[CLOCK])
    run(rig.turn(ASK))
    assert "brain_path=pipecat reason=chat" in caplog.text and rig.eng.brain is not None


def test_round_text_and_its_calls_are_one_assistant_message():
    for kind in ("engine", "pipecat"):
        rig = make_rig(kind, llm=ScriptedLLM([text("Let me check. "), calls(("find_places", {"query": "x"}), ("get_datetime", {}))],
                                             [text("Done now.")]), schemas=[PLACES, CLOCK])
        run(rig.turn(ASK))
        roles = [m["role"] for m in rig.messages]
        assert roles == ["user", "assistant", "tool", "tool", "assistant"], kind
        first = rig.messages[1]
        assert first["content"].strip() == "Let me check." and [c["id"] for c in first["tool_calls"]] == ["m0", "m1"]
        assert [m["tool_call_id"] for m in tool_msgs(rig)] == ["m0", "m1"]


def test_sequential_rounds_stay_separate_messages():
    rig = make_rig("pipecat", llm=ScriptedLLM([call("get_datetime", id="a")], [call("find_places", {"query": "q"}, id="b")],
                                              [text("Done now.")]), schemas=[CLOCK, PLACES])
    run(rig.turn(ASK))
    assert [m["role"] for m in rig.messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert [m["tool_calls"][0]["id"] for m in rig.messages if m.get("tool_calls")] == ["a", "b"]


def test_normalise_history_leaves_unrelated_messages_alone():
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    normalise_history(msgs, [["missing"]])
    assert msgs == [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]


# ── parallel calls, one re-inference ─────────────────────────────
def test_two_calls_in_one_round_run_in_parallel_and_the_model_is_called_once_more():
    spans = []

    async def slow(name, args):
        t = time.monotonic()
        await asyncio.sleep(0.3)
        spans.append((t, time.monotonic()))
        return {"ok": True}, None, None
    rig = make_rig("pipecat", llm=ScriptedLLM([calls(("find_places", {"query": "a"}), ("get_datetime", {}))],
                                              [text("Both done.")]), schemas=[PLACES, CLOCK], run=slow)
    run(rig.turn(ASK))
    (a0, a1), (b0, b1) = spans
    assert max(a0, b0) < min(a1, b1)                                    # the two calls overlapped
    assert len(rig.llm.seen) == 2 and sorted(n for n, _ in rig.tool_calls) == ["find_places", "get_datetime"]
    assert [m["role"] for m in rig.llm.seen[1][1:]] == ["user", "assistant", "tool", "assistant", "tool"]
    assert said(rig) == ["Both done."]


# ── ledger, freshness, outcomes, events ──────────────────────────
def test_model_repeat_of_an_executed_action_gets_the_already_done_message():
    for kind in ("engine", "pipecat"):
        rig = make_rig(kind, llm=ScriptedLLM([call("set_climate", {"temperature_f": 68}, id="one")],
                                             [call("set_climate", {"temperature_f": 68}, id="dup")],
                                             [text("Done now.")]), schemas=[CLIMATE], planner=True)
        run(rig.turn(ASK))
        assert [c[0] for c in rig.tool_calls] == ["set_climate"], kind
        assert tool_msgs(rig)[1] == {"role": "tool", "tool_call_id": "dup", "content": '{"ok": true, "already_done": true}'}


def test_old_result_is_labelled_stale_and_outcome_and_subject_are_recorded():
    async def old(name, args):
        return {"ok": True, "as_of": "2000-01-01T00:00:00+00:00", "results": [{"name": "Cafe", "distance": "1 km"}]}, None, None
    rig = make_rig("pipecat", llm=ScriptedLLM([call("find_places", {"query": "coffee"})], [text("Done now.")]),
                   schemas=[PLACES], run=old)
    run(rig.turn(ASK))
    body = json.loads(tool_msgs(rig)[0]["content"])
    assert body["stale"] is True and body["as_of"] == "2000-01-01T00:00:00+00:00"
    loop = rig.turn_loop
    assert [o.name for o in loop.outcomes] == ["find_places"] and loop.subjects == {"find_places": "coffee"}


def test_tool_error_result_reaches_the_model_and_the_outcome():
    async def bad(name, args):
        return {"error": "no network"}, None, None
    rig = make_rig("pipecat", llm=ScriptedLLM([call("find_places", {"query": "x"})], [text("Sorry, no network.")]),
                   schemas=[PLACES], run=bad)
    run(rig.turn(ASK))
    assert json.loads(tool_msgs(rig)[0]["content"])["error"] == "no network"
    assert rig.turn_loop.outcomes[0].ok is False and rig.turn_loop.outcomes[0].error == "no network"
    assert said(rig) == ["Sorry, no network."]


def test_a_tool_that_raises_becomes_an_error_result_and_a_toast():
    async def boom(name, args):
        raise RuntimeError("kaput")
    rig = make_rig("pipecat", llm=ScriptedLLM([call("find_places", {"query": "x"})], [text("Sorry about that.")]),
                   schemas=[PLACES], run=boom)
    tel = rig.eng.telemetry = Telemetry()
    run(rig.turn(ASK))
    assert "kaput" in json.loads(tool_msgs(rig)[0]["content"])["error"]
    assert any(k == "toast" and "kaput" in v for k, v in rig.events)
    assert said(rig) == ["Sorry about that."] and rig.messages[-1]["content"] == "Sorry about that."
    assert len(tel.tools) == 1


def test_card_nav_and_vehicle_events_and_state_after_a_tool_round():
    card, nav = {"kind": "places"}, {"route": 1}

    async def tools(name, args):
        return ({"ok": True}, card, nav) if name == "find_places" else ({"ok": True}, None, None)
    rig = make_rig("pipecat", llm=ScriptedLLM([calls(("find_places", {"query": "x"}), ("set_climate", {"temperature_f": 70}))],
                                              [text("Found one nearby.")]), schemas=[PLACES, CLIMATE], run=tools,
                   captions={"find_places": "Searching"})
    rig.eng.last_card = {"kind": "old"}
    run(rig.turn(ASK))
    assert rig.kinds("card") == [("card", None), ("card", card)]
    assert rig.eng.last_card == card and rig.eng.nav_open is True and ("nav", nav) in rig.events
    assert sum(1 for k, v in rig.events if k == "vehicle") == 1
    assert [v for k, v in rig.events if k == "caption"][:3] == ["Thinking", "Searching", "Thinking"]
    assert [v for k, v in rig.kinds("state")] == ["thinking", "thinking", "speaking", "idle"]


def test_one_tools_done_mark_per_tool_round_and_per_tool_telemetry():
    made = []

    class Spans(TurnSpans):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.calls = []

        def mark(self, name, at=None, replace=False):
            self.calls.append(name)
            super().mark(name, at=at, replace=replace)

    class Tel(Telemetry):
        def turn(self):
            made.append(Spans("t", on_done=lambda rec: None))
            return made[0]
    rig = make_rig("pipecat", llm=ScriptedLLM([calls(("find_places", {"query": "a"}), ("get_datetime", {}))],
                                              [call("get_datetime")], [text("Done now.")]), schemas=[PLACES, CLOCK])
    tel = rig.eng.telemetry = Tel()
    run(rig.turn(ASK))
    assert made[0].calls.count("tools_done") == 2 and made[0].calls.count("first_token") == 3
    assert sorted(t[0] for t in tel.tools) == ["find_places", "get_datetime", "get_datetime"]
    assert len(tel.llms) == 3 and all(d[5] is not None for d in tel.llms)


# ── jobs and payment tools ───────────────────────────────────────
def test_job_tool_returns_its_card_immediately_and_is_registered_as_uncancellable():
    card = {"kind": "job"}
    rig = make_rig("pipecat", llm=ScriptedLLM([call("agent_research", {"request": "x"})], [text("Looking into it.")]),
                   schemas=[AGENT, PLACES], run=lambda n, a: _ret({"status": "started", "job_id": "j1"}, card))
    run(rig.turn(ASK))
    reg = rig.turn_loop.llm._functions
    assert reg["agent_research"].cancel_on_interruption is False and reg["find_places"].cancel_on_interruption is True
    assert ("card", card) in rig.events
    assert json.loads(tool_msgs(rig)[0]["content"])["status"] == "started"
    assert said(rig) == ["Looking into it."]


async def _ret(result, card=None, nav=None):
    return result, card, nav


def test_barge_in_cancels_a_slow_tool_turn_and_the_model_does_not_run_again():
    started, ended = asyncio.Event(), []

    async def slow(name, args):
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
    rig = make_rig("pipecat", llm=ScriptedLLM([call("find_places", {"query": "x"})], [text("Never said.")]),
                   schemas=[PLACES], run=slow, planner=True)

    async def go():
        await rig.ready()
        rig.eng.submit_text(ASK)
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.sleep(0.1)
        await rig.eng._cancel_turn()
        await asyncio.sleep(0.3)
    run(go())
    assert ended == ["cancelled"] and len(rig.llm.seen) == 1 and rig.spoken == []
    assert not rig.eng.planner.seen("find_places", {"query": "x"})
    assert [m["role"] for m in rig.messages] == ["user", "assistant", "tool", "assistant"]
    assert tool_msgs(rig)[0]["content"] == "CANCELLED"                  # a settled call, so the next request is valid
    assert rig.messages[-1] == {"role": "assistant", "content": "(interrupted by the driver)"}


def test_barge_in_does_not_cancel_a_payment_or_job_tool():
    started, finished = asyncio.Event(), []

    async def capture(name, args):
        started.set()
        await asyncio.sleep(0.4)
        finished.append(name)
        return {"status": "started", "job_id": "j1"}, {"kind": "job"}, None
    rig = make_rig("pipecat", llm=ScriptedLLM([call("agent_research", {"request": "x"}, id="job1")], [text("Never said.")]),
                   schemas=[AGENT], run=capture, planner=True)

    async def go():
        await rig.ready()
        rig.eng.submit_text(ASK)
        await asyncio.wait_for(started.wait(), 5)
        await rig.eng._cancel_turn()
        await asyncio.sleep(1.0)
    run(go())
    assert finished == ["agent_research"]                               # the call ran to its end
    assert rig.eng.planner.seen("agent_research", {"request": "x"}) and ("card", {"kind": "job"}) in rig.events
    assert len(rig.llm.seen) == 1 and rig.spoken == []                  # and cut-off turn got no spoken answer


# ── round cap ────────────────────────────────────────────────────
def test_rounds_are_capped_at_max_rounds_and_the_last_one_has_no_tools():
    rig = make_rig("pipecat", llm=ScriptedLLM([call("get_datetime")], [call("get_datetime")], [call("get_datetime")],
                                              [call("get_datetime")], [text("Enough tools.")]), schemas=[CLOCK])
    run(rig.turn(ASK))
    assert len(rig.llm.seen) == rig.eng.MAX_ROUNDS == 5
    assert [bool(t) for t in rig.llm.tools_seen] == [True, True, True, True, False]
    assert said(rig) == ["Enough tools."] and len(rig.tool_calls) == 4


def test_a_model_that_ignores_the_cap_runs_the_last_round_s_tools_and_gets_no_further_round():
    rig = make_rig("pipecat", llm=ScriptedLLM([call("get_datetime")]), schemas=[CLOCK])        # tools every round
    run(rig.turn(ASK))
    assert len(rig.llm.seen) == rig.eng.MAX_ROUNDS and rig.llm.tools_seen[-1] == []
    assert len(rig.tool_calls) == rig.eng.MAX_ROUNDS and rig.spoken == [] and rig.eng.state == "idle"
    assert [m["role"] for m in rig.messages].count("tool") == rig.eng.MAX_ROUNDS


# ── frame order ──────────────────────────────────────────────────
class Trace(BaseObserver):
    WANTED = {"LLMFullResponseStartFrame", "LLMFullResponseEndFrame", "FunctionCallsStartedFrame",
              "FunctionCallInProgressFrame", "FunctionCallResultFrame", "SentenceDoneFrame"}

    def __init__(self):
        super().__init__()
        self.seen, self.names = set(), []

    async def on_push_frame(self, data: FramePushed) -> None:
        f = data.frame
        if type(f).__name__ not in self.WANTED:
            return
        call_id = getattr(f, "tool_call_id", None)
        key = (type(f).__name__, call_id) if call_id else f.id          # a broadcast frame is pushed once each way
        if key not in self.seen:
            self.seen.add(key)
            self.names.append(type(f).__name__ + (f":{call_id}" if call_id else ""))


def test_frame_order_started_then_every_result_then_the_next_round():
    rig = make_rig("pipecat", llm=ScriptedLLM([calls(("find_places", {"query": "a"}), ("get_datetime", {}))],
                                              [text("Both done.")]), schemas=[PLACES, CLOCK])
    trace = Trace()

    async def go():
        await rig.ready()
        rig.speaker.worker.add_observer(trace)
        await rig.turn(ASK)
    run(go())
    names = trace.names
    i_started = names.index("FunctionCallsStartedFrame")
    results = [i for i, n in enumerate(names) if n.startswith("FunctionCallResultFrame")]
    starts = [i for i, n in enumerate(names) if n == "LLMFullResponseStartFrame"]
    assert len(starts) == 2 and len(results) == 2
    assert starts[0] < i_started < min(results) and max(results) < starts[1]
    assert names.index("LLMFullResponseEndFrame") < starts[1] and names.count("SentenceDoneFrame") == 1
    assert names.index("SentenceDoneFrame") > starts[1]                 # the turn closes behind the answer round


def test_split_tool_response_never_becomes_a_reply():
    for kind in ("engine", "pipecat"):
        rig = make_rig(kind, llm=ScriptedLLM([text("<to"), text("ol_response>"),
                                               text('{"state":"private"}')]), schemas=[CLOCK])
        run(rig.turn(ASK))
        assert said(rig)
        for value in [said(rig), rig.messages, [v for k, v in rig.events if k == "reply"]]:
            assert "<to" not in str(value) and "private" not in str(value)


def test_empty_engine_response_is_audible():
    rig = make_rig("engine", llm=ScriptedLLM([text("")]), schemas=[CLOCK])
    run(rig.turn(ASK))
    assert said(rig) == ["I didn't get a response. Please try again."]
