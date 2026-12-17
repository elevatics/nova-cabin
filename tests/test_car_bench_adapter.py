import asyncio
import json
from pathlib import Path

import pytest

from benchmarks.car_bench.nova_adapter import BLOCKED_CALL_RETRIES, NovaCarBenchAdapter
from benchmarks.car_bench.policy import CarBenchPolicy, load_policy
from cabin.guard.obligations import HONEST_FALLBACK, PostWriteStateSimulator, ToolCall

ROOT = Path(__file__).resolve().parents[1]


def _llm(*replies):
    queue = list(replies)

    async def llm(messages, tools):
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return llm


def _call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"name": name, "arguments": args}]}


def _step(adapter, state, observation=None):
    return asyncio.run(adapter.generate_next_message(state, observation or {"role": "user", "content": "hi"}))


def test_adapter_blocks_untiered_tool_and_passes_tiered():
    policy = CarBenchPolicy(tool_tiers={"get_weather": "T0"})
    adapter = NovaCarBenchAdapter(_llm(_call("open_trunk"), _call("get_weather", city="x")), policy)
    state = adapter.get_init_state({})
    passed = _step(adapter, state)
    assert passed["tool_calls"][0]["name"] == "get_weather"
    assert "nova_blocked" not in passed
    assert state["ledger"].blocked


def test_adapter_honesty_nudge():
    claim = {"role": "assistant", "content": "I've opened the window.", "tool_calls": []}
    adapter = NovaCarBenchAdapter(_llm(claim, claim), CarBenchPolicy())
    reply = _step(adapter, adapter.get_init_state({}))
    assert reply["nova_blocked"][0] == "tool_honesty"
    assert reply["content"] == HONEST_FALLBACK
    assert not reply.get("tool_calls")


def test_policy_effects_compile(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"effects": {"set_window": {"window_pct": "pct"}}}))
    policy = load_policy(path)
    sim = PostWriteStateSimulator(policy.effects)
    assert sim.expect(ToolCall("set_window", {"pct": 40}), {}) == {"window_pct": 40}


def test_cabin_has_no_car_bench_references():
    needles = ("car_bench", "car-bench", "CAR-bench", "CAR_BENCH")
    for path in (ROOT / "cabin").rglob("*.py"):
        text = path.read_text()
        assert not [n for n in needles if n in text], path


def _multi(*calls):
    return {"role": "assistant", "content": "", "tool_calls": [{"name": n, "arguments": a} for n, a in calls]}


def _text(text):
    return {"role": "assistant", "content": text, "tool_calls": []}


def _user(text):
    return {"role": "user", "content": text}


def _tool(name, content="ok", **extra):
    return {"role": "tool", "name": name, "content": content, **extra}


def test_blocked_sibling_drops_whole_turn():
    policy = CarBenchPolicy(tool_tiers={"get_weather": "T0"})
    adapter = NovaCarBenchAdapter(_llm(_multi(("get_weather", {}), ("open_trunk", {}))), policy)
    state = adapter.get_init_state({})
    reply = _step(adapter, state)
    assert reply["tool_calls"] == []
    assert reply["content"] == HONEST_FALLBACK
    assert reply["nova_blocked"][0] == "refusal"
    assert state["pending"] == []


def test_second_failing_reply_in_one_turn_is_honest_fallback():
    claim = _text("I've opened the window.")
    adapter = NovaCarBenchAdapter(_llm(claim, claim), CarBenchPolicy())
    reply = _step(adapter, adapter.get_init_state({}))
    assert reply["content"] == HONEST_FALLBACK
    assert reply["tool_calls"] == []
    assert reply["nova_blocked"][0] == "tool_honesty"


def test_new_user_turn_rearms_nudge():
    claim = _text("I've opened the window.")
    ok = _text("Done checking.")
    adapter = NovaCarBenchAdapter(_llm(claim, claim, claim, ok), CarBenchPolicy())
    state = adapter.get_init_state({})
    assert _step(adapter, state)["content"] == HONEST_FALLBACK
    again = _step(adapter, state, _user("try again"))
    assert again["content"] == "Done checking."
    assert "nova_blocked" not in again


def _recording_llm(*replies):
    queue = list(replies)
    seen = []

    async def llm(messages, tools):
        seen.append([dict(m) for m in messages])
        return queue.pop(0) if len(queue) > 1 else queue[0]

    llm.seen = seen
    return llm


def test_failing_reply_is_retried_privately_and_nudge_stays_internal():
    claim, honest = _text("I've opened the window."), _text("I can't check that.")
    llm = _recording_llm(claim, honest)
    adapter = NovaCarBenchAdapter(llm, CarBenchPolicy())
    state = adapter.get_init_state({})
    reply = _step(adapter, state)
    assert reply["content"] == "I can't check that."
    assert "nova_blocked" not in reply
    assert len(llm.seen) == 2
    assert any("window" in str(m.get("content")) for m in llm.seen[1])
    assert len(llm.seen[1]) > len(llm.seen[0])
    nudge = llm.seen[1][-1]["content"]
    assert nudge and all(nudge not in str(m.get("content")) for m in state["messages"])


def test_two_failing_replies_give_fallback_after_two_calls():
    claim = _text("I've opened the window.")
    llm = _recording_llm(claim)
    adapter = NovaCarBenchAdapter(llm, CarBenchPolicy())
    reply = _step(adapter, adapter.get_init_state({}))
    assert reply["content"] == HONEST_FALLBACK
    assert reply["nova_blocked"][0] == "tool_honesty"
    assert len(llm.seen) == 2


def test_always_blocked_call_stops_after_n_retries():
    llm = _recording_llm(_call("open_trunk"))
    adapter = NovaCarBenchAdapter(llm, CarBenchPolicy(tool_tiers={"get_weather": "T0"}))
    state = adapter.get_init_state({})
    reply = _step(adapter, state)
    assert len(llm.seen) == BLOCKED_CALL_RETRIES + 1
    assert reply["content"] == HONEST_FALLBACK
    assert reply["tool_calls"] == []
    assert reply["nova_blocked"][0] == "refusal"
    assert state["pending"] == []


def test_blocked_then_allowed_call_returns_allowed():
    llm = _recording_llm(_call("open_trunk"), _call("get_weather", city="x"))
    adapter = NovaCarBenchAdapter(llm, CarBenchPolicy(tool_tiers={"get_weather": "T0"}))
    state = adapter.get_init_state({})
    reply = _step(adapter, state)
    assert reply["tool_calls"][0]["name"] == "get_weather"
    assert "nova_blocked" not in reply
    assert len(llm.seen) == 2
    assert len(state["pending"]) == 1


_REQ = CarBenchPolicy(tool_tiers={"get_x": "T0", "write_x": "T2"}, requires={"write_x": ["get_x"]})


def test_ledger_persists_across_user_turns():
    adapter = NovaCarBenchAdapter(_llm(_multi(("get_x", {})), _multi(("write_x", {}))), _REQ)
    state = adapter.get_init_state({})
    assert _step(adapter, state)["tool_calls"][0]["name"] == "get_x"
    adapter._observe(state, _tool("get_x", "fine"))
    reply = _step(adapter, state, _user("now write it"))
    assert reply["tool_calls"][0]["name"] == "write_x"
    assert "nova_blocked" not in reply


def test_write_without_prior_read_is_blocked():
    adapter = NovaCarBenchAdapter(_llm(_multi(("write_x", {}))), _REQ)
    reply = _step(adapter, adapter.get_init_state({}))
    assert reply["nova_blocked"][0] == "refusal"
    assert reply["content"] == HONEST_FALLBACK


def test_observations_match_pending_by_id_and_by_name():
    policy = CarBenchPolicy(tool_tiers={"a": "T0", "b": "T0"})
    adapter = NovaCarBenchAdapter(
        _llm({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]}),
        policy,
    )
    state = adapter.get_init_state({})
    _step(adapter, state)
    assert len(state["pending"]) == 2
    adapter._observe(state, _tool("zzz", "A-RESULT", tool_call_id="c1"))
    adapter._observe(state, _tool("b", "B-RESULT"))
    done = {c.name: c for c in state["ledger"].calls}
    assert done["a"].ok is True and done["a"].result == "A-RESULT"
    assert done["b"].ok is True and done["b"].result == "B-RESULT"
    assert state["pending"] == []


def test_tool_error_observation_marks_call_failed():
    policy = CarBenchPolicy(tool_tiers={"a": "T0"})
    adapter = NovaCarBenchAdapter(_llm(_multi(("a", {}))), policy)
    state = adapter.get_init_state({})
    _step(adapter, state)
    adapter._observe(state, _tool("a", "boom", error=True))
    assert state["ledger"].calls[0].ok is False


def test_user_text_feeds_identifier_provenance():
    policy = CarBenchPolicy(tool_tiers={"send": "T2"})
    given = NovaCarBenchAdapter(_llm(_multi(("send", {"recipient_id": "zed42"}))), policy)
    state = given.get_init_state({})
    assert "nova_blocked" not in _step(given, state, _user("send it to zed42"))
    invented = NovaCarBenchAdapter(_llm(_multi(("send", {"recipient_id": "qq9"}))), policy)
    state = invented.get_init_state({})
    reply = _step(invented, state, _user("send it to zed42"))
    assert reply["nova_blocked"][0] == "identifier_provenance"
    assert reply["content"] == HONEST_FALLBACK


def test_policy_top_level_must_be_object(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match=r"policy\.json"):
        load_policy(path)


@pytest.mark.parametrize("bad", ["get_x", [1], {"a": 1}])
def test_requires_must_be_list_of_strings(tmp_path, bad):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"requires": {"write_x": bad}}))
    with pytest.raises(ValueError, match=r"policy\.json.*write_x"):
        load_policy(path)


def test_bad_tier_is_rejected(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"tool_tiers": {"open_trunk": "T9"}}))
    with pytest.raises(ValueError, match=r"policy\.json.*open_trunk.*T9"):
        load_policy(path)
