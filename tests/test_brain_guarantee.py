"""Tool-call guarantee (nudge, rules path, can't-do rewrite) and freshness stamps."""
import asyncio
import datetime as dt
import json

from respond_rig import run, said

from cabin.brain import NUDGE, label_stale, needs_tool, stamp
from cabin.brain.freshness import PROMPT_LINE
SCHEMAS = [{"type": "function", "function": {"name": n}} for n in
           ("shop_find_places", "find_places", "get_weather", "navigate_to", "shop_view_cart")]


class TextOnly:
    label, model = "fake", "fake"

    def __init__(self, text="Sure, there is one nearby."):
        self.systems, self.text, self.rounds = [], text, 0

    async def stream(self, messages, tools):
        self.systems.append(messages[0]["content"])
        self.rounds += 1
        if any(m.get("role") == "tool" for m in messages):
            yield "text", "Found it."
        else:
            yield "text", self.text


async def found(name, args):
    return {"results": [{"name": "CVS"}]}, None, None


def _rig(brain, llm, schemas=SCHEMAS, run=found, **kw):
    return brain(llm=llm, schemas=schemas, planner=True, run=run, **kw)


def test_no_tool_turn_is_retried_once_then_rules(brain):
    rig = _rig(brain, TextOnly())
    run(rig.turn("find a pharmacy"))
    assert NUDGE not in rig.llm.systems[0] and NUDGE in rig.llm.systems[1]
    assert rig.tool_calls == [("shop_find_places", {"category": "pharmacy"})]
    assert "there is one nearby" not in " ".join(said(rig))


def test_rules_fall_back_to_find_places_without_shop_tool(brain):
    rig = _rig(brain, TextOnly(), [s for s in SCHEMAS if s["function"]["name"] != "shop_find_places"])
    run(rig.turn("find a pharmacy"))
    assert rig.tool_calls == [("find_places", {"query": "pharmacy"})]


def test_cant_do_requires_tool_error(brain):
    rig = _rig(brain, TextOnly("I can't do that. Sorry."))
    run(rig.turn("find a pharmacy"))
    spoken = " ".join(said(rig))
    assert "can't" not in spoken and "Let me try that." in spoken
    assert rig.tool_calls == [("shop_find_places", {"category": "pharmacy"})]


def test_cant_is_allowed_after_a_tool_error(brain):
    class Fails(TextOnly):
        async def stream(self, messages, tools):
            if not any(m.get("role") == "tool" for m in messages):
                yield "tool_calls", [{"id": "a", "name": "find_places", "arguments": json.dumps({"query": "x"})}]
            else:
                yield "text", "I can't reach the places service right now."

    async def broken(name, args):
        return {"error": "places down"}, None, None
    rig = _rig(brain, Fails(), run=broken)
    run(rig.turn("find a pharmacy"))
    assert "can't reach" in " ".join(said(rig))


def test_unmapped_request_asks_one_question(brain):
    rig = _rig(brain, TextOnly("I cannot help with that."))
    run(rig.turn("is there any news about the thing"))
    assert rig.tool_calls == [] and "Which place do you mean?" in " ".join(said(rig))
    assert "cannot" not in " ".join(said(rig))


def test_chat_turn_is_untouched(brain):
    rig = _rig(brain, TextOnly("Glad to hear it."))
    run(rig.turn("thanks"))
    assert len(rig.llm.systems) == 1 and rig.tool_calls == [] and "Glad to hear it." in " ".join(said(rig))


def test_needs_tool_rules_and_judge_seam():
    assert asyncio.run(needs_tool("find a pharmacy"))
    assert asyncio.run(needs_tool("what's the weather"))
    assert asyncio.run(needs_tool("take me to the airport"))
    assert not asyncio.run(needs_tool("thanks"))

    async def yes(_):
        return True

    async def defer(_):
        return None
    assert asyncio.run(needs_tool("thanks", judge=yes))
    assert not asyncio.run(needs_tool("thanks", judge=defer))


def test_stale_results_labelled():
    now = dt.datetime(2026, 11, 12, 12, 0, tzinfo=dt.UTC)
    fresh = stamp({"a": 1}, now)
    assert fresh["as_of"].startswith("2026-11-12T12:00:00") and "stale" not in label_stale(fresh, now)
    old = {"as_of": (now - dt.timedelta(minutes=11)).isoformat()}
    assert label_stale(old, now)["stale"] is True
    assert "stale" not in label_stale({"as_of": (now - dt.timedelta(minutes=9)).isoformat()}, now)
    assert stamp(old, now)["as_of"] == old["as_of"]


def test_engine_stamps_results_and_prompt_line(brain):
    rig = _rig(brain, TextOnly(), extra=[PROMPT_LINE])
    run(rig.turn("find a pharmacy"))
    results = [json.loads(m["content"]) for m in rig.messages if m["role"] == "tool"]
    assert results and "as_of" in results[0]
    assert "as_of" in rig.llm.systems[0]


import pytest


@pytest.mark.parametrize("text", ["my head hurts", "I'm a big fan of jazz", "tell me a joke", "thank you",
                                  "how are you", "what can you do", "what's the date today"])
def test_chat_phrases_do_not_need_a_tool(text):
    assert not asyncio.run(needs_tool(text))


def test_zero_result_then_cant_is_spoken_without_second_tool_call(brain):
    class ZeroThenCant(TextOnly):
        async def stream(self, messages, tools):
            if not any(m.get("role") == "tool" for m in messages):
                yield "tool_calls", [{"id": "a", "name": "shop_find_places",
                                      "arguments": json.dumps({"category": "pharmacy"})}]
            else:
                yield "text", "I can't find any pharmacies nearby."

    async def empty(name, args):
        return {"results": []}, None, None
    rig = _rig(brain, ZeroThenCant(), run=empty)
    run(rig.turn("find a pharmacy"))
    assert len(rig.tool_calls) == 1 and "can't find any pharmacies" in " ".join(said(rig))


def test_cant_with_tool_calls_does_not_silence_next_round(brain):
    class CantAndCall(TextOnly):
        async def stream(self, messages, tools):
            if not any(m.get("role") == "tool" for m in messages):
                yield "text", "I can't do that. "
                yield "tool_calls", [{"id": "a", "name": "find_places", "arguments": json.dumps({"query": "x"})}]
            else:
                yield "text", "Here is what I found nearby."
    rig = _rig(brain, CantAndCall())
    run(rig.turn("find a coffee shop"))
    assert "Here is what I found nearby." in " ".join(said(rig))


class _Recording(TextOnly):
    def __init__(self):
        super().__init__()
        self.reqs = []

    async def stream(self, messages, tools):
        self.reqs.append(json.dumps(messages))
        async for ev in super().stream(messages, tools):
            yield ev


def test_nudge_reaches_the_model_with_the_static_prefix(brain):
    from cabin.prompt_prefix import LIVE_OPEN
    rig = _rig(brain, _Recording(), LLM_PROVIDER="trt_edgellm")
    run(rig.turn("find a pharmacy"))
    reqs = rig.llm.reqs
    assert NUDGE not in reqs[0] and NUDGE in reqs[1]
    assert all(NUDGE not in json.dumps(m) for m in rig.eng.messages)
    users = [m for m in rig.eng.messages if m["role"] == "user"]
    assert len(users) == 1 and users[0]["content"].count(LIVE_OPEN) == 1
    first = json.loads(reqs[0])
    second = json.loads(reqs[1])
    assert [json.dumps(m) for m in second[:len(first)]] == [json.dumps(m) for m in first]
