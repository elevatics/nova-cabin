import asyncio
import json
import os
import socket
import stat
import struct

import openai
import pytest
from aio_helper import aio

from cabin.config import Settings
from cabin.thor_hw import HwSample
from cabin.trt_broker import daemon as daemon_mod
from cabin.trt_broker.client import TrtClient, TrtError
from cabin.trt_broker.daemon import SocketInUse, SocketPathError, TrtDaemon
from cabin.trt_broker.engines import FakeEngine
from cabin.trt_broker.openai_transport import trt_async_http_client
from cabin.trt_broker.protocol import read_frame, write_frame
from cabin.trt_broker.scheduler import LaneScheduler


class Rig:
    def __init__(self, tmp_path, engines):
        self.sock = str(tmp_path / "d.sock")
        self.sched = LaneScheduler()
        self.engines = engines
        self.daemon = TrtDaemon(engines, self.sched, self.sock)
        self.client = TrtClient(self.sock)


async def started(tmp_path, **engines):
    rig = Rig(tmp_path, engines or {"main": FakeEngine("main", tokens=["Hel", "lo"]), "vlm": FakeEngine("vlm")})
    await rig.daemon.start()
    return rig


async def wait_for(pred, timeout=2.0):
    end = asyncio.get_running_loop().time() + timeout
    while not pred():
        assert asyncio.get_running_loop().time() < end, "condition not reached"
        await asyncio.sleep(0.01)


def body(model="main"):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


@aio
async def test_chat_stream_end_to_end_through_openai_sdk(tmp_path):
    tool = [{"index": 0, "id": "c1", "function": {"name": "set_climate", "arguments": "{\"fan\": 5}"}}]
    rig = await started(tmp_path, main=FakeEngine("main", tokens=["Hel", "lo"], tool_calls=tool))
    try:
        http = trt_async_http_client(rig.sock)
        async with openai.AsyncOpenAI(base_url="http://nova-trt/v1", api_key="x", http_client=http) as oa:
            res = await oa.chat.completions.create(model="main", messages=[{"role": "user", "content": "hi"}])
        msg = res.choices[0].message
        assert msg.content == "Hello"
        assert msg.tool_calls[0].function.name == "set_climate"
        assert json.loads(msg.tool_calls[0].function.arguments) == {"fan": 5}
    finally:
        await rig.daemon.close()


@aio
async def test_lane_maps_to_native_priority(tmp_path):
    rig = await started(tmp_path)
    try:
        [c async for c in rig.client.chat_completions(body(), lane="voice_rt")]
        [c async for c in rig.client.chat_completions(body(), lane="bg_bot")]
        assert rig.engines["main"].priorities == [-1, 1]
        assert rig.sched.snapshot()["active"] == {"voice_rt": 0, "omni_interactive": 0, "bg_bot": 0}
    finally:
        await rig.daemon.close()


@aio
async def test_client_disconnect_cancels_engine_and_releases_ticket(tmp_path):
    eng = FakeEngine("main", tokens=["x"] * 200, delay_s=0.02)
    rig = await started(tmp_path, main=eng)
    try:
        gen = rig.client.chat_completions(body())
        await gen.__anext__()
        assert rig.daemon.active_requests == 1
        await gen.aclose()
        await wait_for(lambda: rig.daemon.active_requests == 0)
        assert eng.cancelled == 1 and rig.sched.snapshot()["active"]["voice_rt"] == 0
    finally:
        await rig.daemon.close()


@aio
async def test_bg_on_engine_without_native_pause_is_preempted(tmp_path):
    bg_eng = FakeEngine("vlm", tokens=["x"] * 500, delay_s=0.005)
    rig = await started(tmp_path, vlm=bg_eng, main=FakeEngine("main", tokens=["ok"] * 40, delay_s=0.01))
    try:
        async def run_bg():
            return [c async for c in rig.client.chat_completions(body("vlm"), lane="bg_bot")]

        task = asyncio.create_task(run_bg())
        await wait_for(lambda: bg_eng.started == 1)
        await asyncio.sleep(0.05)
        voice = await _collect(rig.client.chat_completions(body("main"), lane="voice_rt"))
        assert voice
        with pytest.raises(TrtError) as ei:
            await asyncio.wait_for(task, 3)
        assert ei.value.code == "preempted"
        await wait_for(lambda: rig.daemon.active_requests == 0)
        assert bg_eng.cancelled == 1
    finally:
        await rig.daemon.close()


@aio
async def test_bg_on_native_pause_engine_is_not_preempted(tmp_path):
    eng = FakeEngine("main", tokens=["x"] * 40, delay_s=0.001, native_pause=True)
    rig = await started(tmp_path, main=eng)
    try:
        v = await rig.sched.admit(__import__("cabin.trt_broker.scheduler", fromlist=["Lane"]).Lane.VOICE_RT, "other")
        task = asyncio.create_task(_collect(rig.client.chat_completions(body(), lane="bg_bot")))
        await asyncio.sleep(0.05)
        assert not task.done() and eng.started == 0
        rig.sched.release(v)
        out = await asyncio.wait_for(task, 3)
        assert len(out) > 40
    finally:
        await rig.daemon.close()


async def _collect(gen):
    return [c async for c in gen]


@aio
async def test_unknown_model_and_not_ready(tmp_path):
    rig = await started(tmp_path)
    try:
        with pytest.raises(TrtError) as ei:
            await _collect(rig.client.chat_completions(body("nope")))
        assert ei.value.code == "unknown_model"
        rig.engines["vlm"].ready = False
        with pytest.raises(TrtError) as ei:
            await _collect(rig.client.chat_completions(body("vlm")))
        assert ei.value.code == "not_ready"
        assert rig.daemon.active_requests == 0
    finally:
        await rig.daemon.close()


@aio
async def test_engine_errors_become_error_frames(tmp_path):
    class Boom(FakeEngine):
        async def stream_chat(self, body, *, priority):
            raise RuntimeError("secret internals")
            yield {}

    rig = await started(tmp_path, main=Boom("main"))
    try:
        with pytest.raises(TrtError) as ei:
            await _collect(rig.client.chat_completions(body()))
        assert ei.value.code == "engine_error" and "secret" not in ei.value.message
        assert rig.sched.snapshot()["active"]["voice_rt"] == 0
    finally:
        await rig.daemon.close()


@aio
async def test_bad_frame_closes_only_that_connection(tmp_path):
    rig = await started(tmp_path)
    try:
        reader, writer = await asyncio.open_unix_connection(rig.sock)
        junk = b"not json"
        writer.write(struct.pack(">I", len(junk)) + junk)
        await writer.drain()
        reply = await read_frame(reader)
        assert reply["type"] == "error" and reply["code"] == "bad_request"
        assert await read_frame(reader) is None
        writer.close()
        await writer.wait_closed()
        health = await rig.client.health()
        assert health["ok"] is True and set(health["engines"]) == {"main", "vlm"}
    finally:
        await rig.daemon.close()


@aio
async def test_oversize_frame_gets_frame_too_large(tmp_path):
    rig = await started(tmp_path)
    try:
        reader, writer = await asyncio.open_unix_connection(rig.sock)
        writer.write(struct.pack(">I", 0xFFFFFFFF))
        await writer.drain()
        reply = await read_frame(reader)
        assert reply["code"] == "frame_too_large" and await read_frame(reader) is None
        writer.close()
        await writer.wait_closed()
    finally:
        await rig.daemon.close()


@aio
async def test_unknown_op_keeps_connection(tmp_path):
    rig = await started(tmp_path)
    try:
        reader, writer = await asyncio.open_unix_connection(rig.sock)
        await write_frame(writer, {"id": "1", "op": "dance"})
        assert (await read_frame(reader))["code"] == "unknown_op"
        await write_frame(writer, {"id": "2", "op": "health"})
        reply = await read_frame(reader)
        assert reply["id"] == "2" and reply["type"] == "result"
        writer.close()
        await writer.wait_closed()
    finally:
        await rig.daemon.close()


@aio
async def test_embed_media_unsupported_and_voice_hint(tmp_path):
    rig = await started(tmp_path)
    try:
        reader, writer = await asyncio.open_unix_connection(rig.sock)
        await write_frame(writer, {"id": "1", "op": "embed_media"})
        assert (await read_frame(reader))["code"] == "unsupported"
        writer.close()
        await writer.wait_closed()
        await rig.client.voice_hint(True)
        assert rig.sched.snapshot()["voice_hint"] is True
        await rig.client.voice_hint(False)
        stats = await rig.client.stats()
        assert stats["scheduler"]["voice_hint"] is False and set(stats["engines"]) == {"main", "vlm"}
    finally:
        await rig.daemon.close()


@aio
async def test_cancel_op_cancels_one_request(tmp_path):
    eng = FakeEngine("main", tokens=["x"] * 200, delay_s=0.02)
    rig = await started(tmp_path, main=eng)
    try:
        reader, writer = await asyncio.open_unix_connection(rig.sock)
        await write_frame(writer, {"id": "a", "op": "chat_completions", "body": body()})
        assert (await read_frame(reader))["type"] == "chunk"
        await write_frame(writer, {"id": "c", "op": "cancel", "target": "a"})
        while True:
            reply = await read_frame(reader)
            if reply["id"] == "c":
                break
        assert reply["result"] == {"cancelled": True}
        terminal = None
        while terminal is None:
            frame = await asyncio.wait_for(read_frame(reader), 2)
            if frame["id"] == "a" and frame["type"] != "chunk":
                terminal = frame
        assert terminal["type"] == "end"
        await write_frame(writer, {"id": "d", "op": "cancel", "target": "zzz"})
        while True:
            reply = await read_frame(reader)
            if reply["id"] == "d":
                break
        assert reply["result"] == {"cancelled": False}
        await wait_for(lambda: rig.daemon.active_requests == 0)
        assert eng.cancelled == 1
        writer.close()
        await writer.wait_closed()
    finally:
        await rig.daemon.close()


@aio
async def test_health_reports_loading_and_load_failure(tmp_path):
    class Bad(FakeEngine):
        def load(self):
            self.error = "no engine file"
            raise RuntimeError("no engine file")

    rig = Rig(tmp_path, {"router": Bad("router"), "main": FakeEngine("main")})
    rig.engines["router"].ready = False
    await rig.daemon.start()
    try:
        await wait_for(lambda: rig.daemon.loaded)
        health = await rig.client.health()
        assert health["ok"] is False
        assert health["engines"]["router"]["error"] == "no engine file"
        assert health["engines"]["main"]["ready"] is True
        assert [c async for c in rig.client.chat_completions(body())]
    finally:
        await rig.daemon.close()


@aio
async def test_stale_socket_is_replaced_and_live_socket_refused(tmp_path):
    path = str(tmp_path / "d.sock")
    stale = socket.socket(socket.AF_UNIX)
    stale.bind(path)
    stale.close()
    assert os.path.exists(path)
    first = TrtDaemon({"main": FakeEngine("main")}, LaneScheduler(), path)
    await first.start()
    try:
        second = TrtDaemon({"main": FakeEngine("main")}, LaneScheduler(), path)
        with pytest.raises(SocketInUse):
            await second.start()
        assert (await TrtClient(path).health())["ok"] is True
    finally:
        await first.close()
    assert not os.path.exists(path)


@aio
async def test_socket_mode_0600(tmp_path):
    rig = await started(tmp_path)
    try:
        assert stat.S_IMODE(os.stat(rig.sock).st_mode) == 0o600
    finally:
        await rig.daemon.close()


@aio
async def test_close_with_open_connection_and_running_request(tmp_path):
    eng = FakeEngine("main", tokens=["x"] * 500, delay_s=0.02)
    rig = await started(tmp_path, main=eng)
    gen = rig.client.chat_completions(body())
    await gen.__anext__()
    await rig.daemon.close()
    assert eng.cancelled == 1 and rig.daemon.active_requests == 0
    with pytest.raises(TrtError):
        await gen.__anext__()


def test_cli_trt_daemon_check_without_daemon(tmp_path, capsys, monkeypatch):
    from cabin import cli

    sock = str(tmp_path / "none.sock")
    monkeypatch.setenv("TRT_DAEMON_SOCK", sock)
    assert cli.main(["--env", str(tmp_path / "no.env"), "trt-daemon", "--check"]) == 1
    assert sock in capsys.readouterr().out


@aio
async def test_check_reports_health_of_running_daemon(tmp_path, capsys):
    rig = await started(tmp_path)
    try:
        cfg = Settings({"TRT_DAEMON_SOCK": rig.sock})
        rc = await asyncio.to_thread(daemon_mod.run_daemon, cfg, check=True)
        assert rc == 0 and json.loads(capsys.readouterr().out)["ok"] is True
        rig.engines["vlm"].ready = False
        rc = await asyncio.to_thread(daemon_mod.run_daemon, cfg, check=True)
        assert rc == 1
    finally:
        await rig.daemon.close()


@aio
async def test_failing_stats_and_health_give_engine_error_and_keep_connection(tmp_path):
    class Flaky(FakeEngine):
        def stats(self):
            raise RuntimeError("native stats failed")

        def health(self):
            raise RuntimeError("native health failed")

    rig = await started(tmp_path, main=Flaky("main"))
    try:
        reader, writer = await asyncio.open_unix_connection(rig.sock)
        for rid, op in (("1", "stats"), ("2", "health")):
            await write_frame(writer, {"id": rid, "op": op})
            reply = await asyncio.wait_for(read_frame(reader), 2)
            assert reply["id"] == rid and reply["type"] == "error" and reply["code"] == "engine_error"
            assert "native" not in reply["message"]
        await write_frame(writer, {"id": "3", "op": "voice_hint", "active": False})
        reply = await asyncio.wait_for(read_frame(reader), 2)
        assert reply["id"] == "3" and reply["type"] == "result"
        writer.close()
        await writer.wait_closed()
    finally:
        await rig.daemon.close()


class _Scripted(FakeEngine):
    """Streams a fixed list of chunks with a pause before each."""

    def __init__(self, role, chunks, delay_s=0.01):
        super().__init__(role)
        self.chunks, self.pause = chunks, delay_s

    async def stream_chat(self, body, *, priority):
        self.started += 1
        try:
            for c in self.chunks:
                await asyncio.sleep(self.pause)
                yield c
        except BaseException:
            self.cancelled += 1
            raise


def _delta_chunk(delta, finish=None):
    return {"id": "s", "object": "chat.completion.chunk", "created": 0, "model": "main",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@aio
async def test_reasoning_tokens_count_toward_bg_yield(tmp_path):
    from cabin.trt_broker.scheduler import Lane

    chunks = [_delta_chunk({"reasoning_content": "t"}) for _ in range(300)]
    eng = _Scripted("main", chunks, delay_s=0.005)
    rig = await started(tmp_path, main=eng)
    try:
        task = asyncio.create_task(_collect(rig.client.chat_completions(body(), lane="bg_bot")))
        await wait_for(lambda: eng.started == 1)
        await asyncio.sleep(0.05)
        voice = await rig.sched.admit(Lane.VOICE_RT, "main")
        with pytest.raises(TrtError) as ei:
            await asyncio.wait_for(task, 3)
        assert ei.value.code == "preempted"
        rig.sched.release(voice)
    finally:
        await rig.daemon.close()


@aio
async def test_completed_bg_reply_is_not_preempted_on_terminal_chunks(tmp_path):
    from cabin.trt_broker.scheduler import Lane

    chunks = [_delta_chunk({"content": "a"}), _delta_chunk({"content": "b"}),
              _delta_chunk({}, "stop"),
              {"id": "s", "object": "chat.completion.chunk", "created": 0, "model": "main",
               "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 9}}]
    eng = _Scripted("main", chunks, delay_s=0.1)
    rig = await started(tmp_path, main=eng)
    try:
        task = asyncio.create_task(_collect(rig.client.chat_completions(body(), lane="bg_bot")))
        await wait_for(lambda: eng.started == 1)
        await asyncio.sleep(0.25)
        voice = await rig.sched.admit(Lane.VOICE_RT, "main")
        out = await asyncio.wait_for(task, 3)
        assert len(out) == 4
        rig.sched.release(voice)
    finally:
        await rig.daemon.close()


@aio
async def test_socket_path_that_is_a_regular_file_is_refused_and_kept(tmp_path):
    path = tmp_path / "d.sock"
    path.write_text("precious")
    daemon = TrtDaemon({"main": FakeEngine("main")}, LaneScheduler(), str(path))
    with pytest.raises(SocketPathError) as ei:
        await daemon.start()
    assert "not a socket" in str(ei.value)
    assert path.read_text() == "precious"


@aio
async def test_socket_path_that_is_a_directory_gives_clear_error(tmp_path):
    path = tmp_path / "d.sock"
    path.mkdir()
    daemon = TrtDaemon({"main": FakeEngine("main")}, LaneScheduler(), str(path))
    with pytest.raises(SocketPathError) as ei:
        await daemon.start()
    assert "not a socket" in str(ei.value)
    assert path.is_dir()


def test_serve_exits_nonzero_when_socket_path_is_not_a_socket(tmp_path, capsys):
    path = tmp_path / "d.sock"
    path.write_text("precious")
    cfg = Settings({"TRT_DAEMON_SOCK": str(path)})
    rc = asyncio.run(daemon_mod._serve(cfg, {"main": FakeEngine("main")}, None))
    assert rc == 2 and "not a socket" in capsys.readouterr().err
    assert path.read_text() == "precious"


def test_serve_passes_cooldown_and_hint_ttl(tmp_path, monkeypatch):
    seen = {}

    class Recorder(daemon_mod.LaneScheduler):
        def __init__(self, **kw):
            seen.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(daemon_mod, "LaneScheduler", Recorder)
    path = tmp_path / "d.sock"
    path.write_text("x")
    cfg = Settings({"TRT_DAEMON_SOCK": str(path), "TRT_BG_COOLDOWN_MS": "250", "TRT_VOICE_HINT_TTL_MS": "4000"})
    rc = asyncio.run(daemon_mod._serve(cfg, {"main": FakeEngine("main")}, None))
    assert rc == 2
    assert seen["bg_cooldown_s"] == 0.25 and seen["voice_hint_ttl_s"] == 4.0


def test_serve_rejects_invalid_interactive_hold_cleanly(tmp_path, capsys):
    cfg = Settings({"TRT_DAEMON_SOCK": str(tmp_path / "d.sock"), "TRT_INTERACTIVE_HOLD": "sometimes"})
    rc = asyncio.run(daemon_mod._serve(cfg, {"main": FakeEngine("main")}, None))
    err = capsys.readouterr().err.strip()
    assert rc == 2 and "TRT_INTERACTIVE_HOLD" in err and "\n" not in err


def test_power_source_follows_overcurrent_watch():
    class Sampler:
        def __init__(self) -> None:
            self.sample = HwSample(ts_s=0.0, oc_events={"oc3": 0})

        def latest(self):
            return self.sample

    sampler = Sampler()
    read = daemon_mod._power_source(sampler, hold_s=5.0)
    assert read() is False
    sampler.sample = HwSample(ts_s=1.0, oc_events={"oc3": 4})
    assert read() is True


@aio
async def test_non_stream_bg_request_preempted_by_voice_completes_after_voice_ends(tmp_path):
    from cabin.trt_broker.scheduler import Lane

    eng = FakeEngine("main", tokens=["x"] * 60, delay_s=0.005)
    rig = await started(tmp_path, main=eng)
    try:
        http = trt_async_http_client(rig.sock, lane="bg_bot", timeout=10)
        async with openai.AsyncOpenAI(base_url="http://nova-trt/v1", api_key="x", max_retries=0, http_client=http) as oa:
            task = asyncio.create_task(oa.chat.completions.create(model="main", messages=[{"role": "user", "content": "hi"}]))
            await wait_for(lambda: eng.started == 1)
            await asyncio.sleep(0.03)
            voice = await rig.sched.admit(Lane.VOICE_RT, "main")
            await wait_for(lambda: eng.cancelled >= 1)
            await asyncio.sleep(0.1)
            assert not task.done()
            rig.sched.release(voice)
            res = await asyncio.wait_for(task, 5)
        assert res.choices[0].message.content == "x" * 60
        assert eng.started == 2
    finally:
        await rig.daemon.close()


def test_serve_logs_listening_and_engine_ready(tmp_path, caplog):
    import logging

    cfg = Settings({"TRT_DAEMON_SOCK": str(tmp_path / "d.sock")})

    async def run():
        task = asyncio.create_task(daemon_mod._serve(cfg, {"main": FakeEngine("main")}, None))
        await wait_for(lambda: os.path.exists(cfg.trt_daemon_sock()))
        await asyncio.sleep(0.2)
        os.kill(os.getpid(), __import__("signal").SIGINT)
        return await asyncio.wait_for(task, 5)

    with caplog.at_level(logging.INFO, logger="nova.trt"):
        assert asyncio.run(run()) == 0
    text = caplog.text
    assert f"listening on {cfg.trt_daemon_sock()}" in text and "engine main ready" in text


async def _first_chunk_time(client, model, lane):
    loop = asyncio.get_running_loop()
    async for _ in client.chat_completions(body(model), lane=lane):
        return loop.time()
    raise AssertionError("no chunk")


@aio
async def test_voice_tool_call_round_releases_ticket_before_scene_ask(tmp_path):
    call = [{"index": 0, "id": "c1", "function": {"name": "cabin_scene_ask", "arguments": "{\"q\": \"ahead\"}"}}]
    rig = await started(tmp_path, main=FakeEngine("main", tokens=["Let me look"], tool_calls=call),
                        vlm=FakeEngine("vlm"))
    try:
        [c async for c in rig.client.chat_completions(body("main"), lane="voice_rt")]
        t0 = asyncio.get_running_loop().time()
        first = await asyncio.wait_for(_first_chunk_time(rig.client, "vlm", "omni_interactive"), 0.5)
        assert first - t0 < 0.1
        snap = rig.sched.snapshot()
        assert snap["active"]["voice_rt"] == 0
        assert snap["interactive_holds"] == 0
        assert rig.daemon.stats()["scheduler"]["active"]["voice_rt"] == 0
    finally:
        await rig.daemon.close()


@aio
async def test_interactive_waits_for_concurrent_voice_prefill(tmp_path):
    rig = await started(tmp_path, main=FakeEngine("main", tokens=["a", "b"], first_delay_s=0.2),
                        vlm=FakeEngine("vlm"))
    try:
        voice = asyncio.create_task(_first_chunk_time(rig.client, "main", "voice_rt"))
        await wait_for(lambda: rig.engines["main"].started == 1)
        await asyncio.sleep(0.02)
        vlm = asyncio.create_task(_first_chunk_time(rig.client, "vlm", "omni_interactive"))
        t_voice, t_vlm = await asyncio.wait_for(asyncio.gather(voice, vlm), 2)
        assert t_vlm >= t_voice
        assert rig.sched.snapshot()["interactive_holds"] == 1
    finally:
        await rig.daemon.close()
