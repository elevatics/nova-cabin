"""Old tool results are clipped once, at the start of a later turn; the request prefix is only broken there."""
import itertools
import json

import pytest
from respond_rig import ScriptedLLM, call, make_rig, run, text

from cabin.memory.compaction import TOOL_CLIP_MARKER, clip_tool_results


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}


def _dump(messages):
    return [json.dumps(m) for m in messages]


def _extends(before, after):
    return len(after) > len(before) and _dump(after[:len(before)]) == _dump(before)


def _history(result):
    return [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": result},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "second"},
    ]


def test_long_string_result_becomes_head_plus_marker():
    msgs = _history("x" * 3000)
    assert clip_tool_results(msgs, 1200) == 1
    tool = msgs[2]
    assert tool["content"] == "x" * 1200 + "\n[…1800 chars trimmed]"
    assert tool["tool_call_id"] == "c1" and len(msgs) == 5


def test_short_result_is_untouched():
    msgs = _history("y" * 1200)
    assert clip_tool_results(msgs, 1200) == 0
    assert msgs[2]["content"] == "y" * 1200


def test_text_parts_are_clipped_individually():
    msgs = _history([{"type": "text", "text": "a" * 2000}, {"type": "text", "text": "short"}])
    assert clip_tool_results(msgs, 1200) == 1
    parts = msgs[2]["content"]
    assert parts[0]["text"] == "a" * 1200 + "\n[…800 chars trimmed]"
    assert parts[1]["text"] == "short"


def test_a_clipped_result_is_not_clipped_again():
    msgs = _history("z" * 5000)
    clip_tool_results(msgs, 1200)
    snapshot = _dump(msgs)
    assert clip_tool_results(msgs, 1200) == 0
    assert _dump(msgs) == snapshot
    assert TOOL_CLIP_MARKER in msgs[2]["content"]


def test_results_after_the_last_user_message_are_never_clipped():
    msgs = _history("a" * 3000)
    msgs.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}]})
    msgs.append({"role": "tool", "tool_call_id": "c2", "content": "b" * 3000})
    clip_tool_results(msgs, 1200)
    assert msgs[-1]["content"] == "b" * 3000
    assert msgs[2]["content"].endswith("trimmed]")


def test_non_positive_limit_disables_clipping():
    msgs = _history("x" * 3000)
    assert clip_tool_results(msgs, 0) == 0
    assert msgs[2]["content"] == "x" * 3000


def _drive(kind, size, provider):
    rig = make_rig(kind, llm=ScriptedLLM([call("get_x")], [text("One.")], [text("Two.")], [text("Three.")]),
                   schemas=[_tool("get_x")], LLM_PROVIDER=provider,
                   run=_result("r" * size))
    if kind == "pipecat":
        rig.turn_loop.llm._live_factory = rig.turn_loop.live

    async def go():
        for said in ("one", "two", "three"):
            await rig.turn(said, entry="respond" if kind == "engine" else "submit_text")
    run(go())
    return rig


def _result(body):
    async def go(name, args):
        return body, None, None
    return go


def _tool_texts(request):
    return [m["content"] for m in request if m["role"] == "tool"]


@pytest.mark.parametrize("provider", ["trt_edgellm", "ollama"])
@pytest.mark.parametrize("kind", ["engine", "pipecat"])
def test_short_results_never_break_the_extension(kind, provider):
    rig = _drive(kind, 200, provider)
    seen = rig.llm.seen
    assert len(seen) == 4
    if provider == "trt_edgellm":
        for before, after in itertools.pairwise(seen):
            assert _extends(before, after)
    assert all("trimmed]" not in str(t) for t in _tool_texts(seen[-1]))


@pytest.mark.parametrize("kind", ["engine", "pipecat"])
def test_a_long_result_breaks_the_extension_once(kind):
    rig = _drive(kind, 5000, "trt_edgellm")
    seen = rig.llm.seen
    assert len(seen) == 4
    assert _extends(seen[0], seen[1])
    assert "trimmed]" not in str(_tool_texts(seen[1]))
    assert not _extends(seen[1], seen[2])
    assert "trimmed]" in str(_tool_texts(seen[2]))
    assert _extends(seen[2], seen[3])


@pytest.mark.parametrize("kind", ["engine", "pipecat"])
def test_long_result_is_clipped_for_every_provider(kind):
    rig = _drive(kind, 5000, "ollama")
    assert "trimmed]" in str(_tool_texts(rig.llm.seen[-1]))
    assert len(str(_tool_texts(rig.llm.seen[-1])[0])) < 2000


def test_json_history_preserves_late_safety_decision():
    rows = _history(json.dumps({"payload": "x" * 3000, "blocked": True, "ok": False}))
    assert clip_tool_results(rows, 1200) == 1
    result = json.loads(rows[2]["content"])
    assert result["blocked"] and not result["ok"] and result["truncated"]
    assert clip_tool_results(rows, 1200) == 0
