import json
from types import SimpleNamespace

import pytest

from cabin.prompt_prefix import prepare_trt_request, seal_live_context
from cabin.telemetry.spans import TurnSpans


def test_stable_wire_prefix_and_only_one_snapshot():
    messages = [{"role": "system", "content": "Rules"}, {"role": "user", "content": "One"}]
    tools = [{"type": "function", "function": {"name": k, "parameters": {"type": "object"}}}
             for k in ("z", "b")]
    seal_live_context(messages, "old state")
    first = prepare_trt_request(dict(messages=messages, tools=tools))
    messages.extend([{"role": "assistant", "content": "OK"}, {"role": "user", "content": "Two"}])
    seal_live_context(messages, "new state")
    second = prepare_trt_request(dict(messages=messages, tools=tools[::-1]))
    assert json.dumps(first).split("One")[0] == json.dumps(second).split("One")[0]
    assert "old state" not in str(second) and "new state" in str(second)
    assert "old state" in str(messages) and len(second["tools"]) == 2


def test_stage_intervals_and_fast_path():
    s = TurnSpans("test")
    for k, t in zip(("speech_end", "stt_done", "first_token", "tools_done", "tts_first_chunk", "first_audio"),
                    (0, .1, .2, .3, .4, .5), strict=True):
        s.mark(k, at=t)
    assert s.record()["llm_first_to_tts_byte_ms"] == pytest.approx(200)
    assert s.record()["speech_end_to_audio_ms"] == 500
    fast = TurnSpans("fast")
    fast.mark("speech_end", at=0)
    fast.mark("first_audio", at=.1)
    assert fast.record()["stt_final_to_llm_first_ms"] is None


def test_clause_keeps_tail():
    from cabin.brain.sentences import split_sentences
    text = "The route is ready, and the next turn is left"
    parts, tail = split_sentences(text)
    assert parts == ["The route is ready, "] and "".join(parts) + tail == text


@pytest.mark.parametrize("tail", [b"", b"aa"])
def test_stream_final_reuses_only_exact_audio(tail):
    from fastapi.testclient import TestClient
    from scripts.stt_cuda_server import create_app
    calls = []
    def decode(audio):
        calls.append(audio)
        return "fold both mirrors"
    app = create_app(backend_factory=lambda _: SimpleNamespace(transcribe_sync=decode))
    chunk = bytes(16000)
    with TestClient(app).websocket_connect("/ws/stt") as ws:
        ws.send_bytes(chunk)
        if tail:
            ws.send_bytes(tail)
        ws.send_json({"type": "finish"})
        result = ws.receive_json()
        while result["type"] == "partial":
            result = ws.receive_json()
        assert result["text"] == "fold both mirrors"
        assert result["full_decode_reused"] == (not tail)
        assert calls[-1] == chunk + tail
        if not tail:
            assert len(calls) == 1


def test_transcript_precedes_slow_close():
    import asyncio
    from cabin.providers.stt_cuda import _CudaLiveSession, _closing_sessions

    async def check():
        gate = asyncio.Event()
        closed = asyncio.Event()

        async def close():
            await gate.wait()
            closed.set()

        turn = object.__new__(_CudaLiveSession)
        turn._fallback = bytes(16000)
        turn._connect = asyncio.create_task(asyncio.sleep(0))
        turn._ws = None
        turn._final_text = "fold both mirrors"
        turn._close = close
        assert await asyncio.wait_for(turn.finish(), 1) == "fold both mirrors"
        assert not closed.is_set()
        gate.set()
        await asyncio.wait_for(closed.wait(), 1)
        await asyncio.sleep(0)
        assert not _closing_sessions

    asyncio.run(check())


def test_confirmation_requires_completed_write():
    from cabin.brain.confirm import confirmation
    for name, service in (("tasks_create", "tasks"), ("calendar_event_create", "calendar")):
        result = dict(status="done", id="item", service=service)
        assert confirmation(name, {}, result)
        for key in (dict(status="waiting_auth"), dict(stale=True), dict(id=None), dict(error="failed")):
            assert not confirmation(name, {}, result | key)
        assert not confirmation(name, {}, result, "create and read back")
    assert confirmation("vehicle_status", {}, {"battery_pct": 50}, "Battery level?")
