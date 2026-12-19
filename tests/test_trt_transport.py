import asyncio
import threading
import time

import httpx
import openai
import pytest
from aio_helper import aio

from cabin.trt_broker.client import TrtClient, TrtError, health_sync
from cabin.trt_broker.openai_transport import (
    BASE_URL,
    TrtTransport,
    assemble_completion,
    trt_async_http_client,
)
from cabin.trt_broker.protocol import MAX_FRAME_BYTES, read_frame, write_frame

HEALTH = {"ok": True, "engines": {"main": {"ready": True, "model": "m"}, "vlm": {"ready": False, "model": "v"}}}


def chunk(content=None, tool_calls=None, finish=None, usage=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    out = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "main",
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        out["usage"] = usage
        out["choices"] = []
    return out


CHUNKS = [chunk(content="Hel"), chunk(content="lo"),
          chunk(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "set_climate", "arguments": "{\"fan\""}}]),
          chunk(tool_calls=[{"index": 0, "function": {"arguments": ": 5}"}}], finish="tool_calls"),
          chunk(usage={"prompt_tokens": 7, "completion_tokens": 4})]


class FakeFrameServer:
    """Frame server on its own event loop in a background thread."""

    def __init__(self, sock: str) -> None:
        self.sock = sock
        self.requests: list[dict] = []
        self.eof = threading.Event()
        self.preempts = 0
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    async def _until_abandoned(self, reader) -> bool:
        """Wait for a cancel frame (True, connection stays usable) or for the client to hang up (False)."""
        while (msg := await read_frame(reader)) is not None:
            if msg["op"] == "cancel":
                self.eof.set()
                return True
        self.eof.set()
        return False

    async def _handle(self, reader, writer):
        try:
            while (msg := await read_frame(reader)) is not None:
                self.requests.append(msg)
                rid = msg["id"]
                if msg["op"] == "health":
                    await write_frame(writer, {"id": rid, "type": "result", "result": HEALTH})
                elif msg["body"].get("model") == "missing":
                    await write_frame(writer, {"id": rid, "type": "error", "code": "unknown_model",
                                               "message": "no such model"})
                elif msg["body"].get("model") == "late_error":
                    await write_frame(writer, {"id": rid, "type": "chunk", "chunk": CHUNKS[0]})
                    await write_frame(writer, {"id": rid, "type": "error", "code": "engine_error",
                                               "message": "engine died"})
                elif msg["body"].get("model") == "hang":
                    if not await self._until_abandoned(reader):
                        return
                elif (msg["body"].get("model") == "preempt_always"
                      or (msg["body"].get("model") == "preempt_once" and self.preempts < 1)):
                    self.preempts += 1
                    await write_frame(writer, {"id": rid, "type": "error", "code": "preempted",
                                               "message": "yielded"})
                elif msg["body"].get("model") == "slow":
                    await write_frame(writer, {"id": rid, "type": "chunk", "chunk": CHUNKS[0]})
                    if not await self._until_abandoned(reader):
                        return
                else:
                    for c in CHUNKS:
                        await write_frame(writer, {"id": rid, "type": "chunk", "chunk": c})
                    await write_frame(writer, {"id": rid, "type": "end"})
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    def _run(self):
        loop = asyncio.new_event_loop()
        self._loop = loop
        server = loop.run_until_complete(asyncio.start_unix_server(self._handle, self.sock))
        self._started.set()
        loop.run_forever()
        server.close()
        loop.run_until_complete(server.wait_closed())
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()

    def start(self):
        self._thread.start()
        self._started.wait(5)

    def stop(self):
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)


@pytest.fixture
def fake_frame_server(tmp_path):
    srv = FakeFrameServer(str(tmp_path / "t.sock"))
    srv.start()
    yield srv
    srv.stop()


fake_frame_server_thread = fake_frame_server

MESSAGES = [{"role": "user", "content": "hi"}]


def _sdk(sock):
    return openai.AsyncOpenAI(base_url=BASE_URL, api_key="local", max_retries=0,
                              http_client=trt_async_http_client(sock))


def test_assemble_completion():
    out = assemble_completion(CHUNKS, "main")
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Hello" and out["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["tool_calls"][0]["function"] == {"name": "set_climate", "arguments": "{\"fan\": 5}"}
    assert out["usage"]["completion_tokens"] == 4 and out["object"] == "chat.completion"


@aio
async def test_openai_sdk_streams_through_transport(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    stream = await client.chat.completions.create(model="main", messages=MESSAGES, stream=True)
    texts = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
    assert "".join(texts) == "Hello"
    assert fake_frame_server.requests[-1]["lane"] == "voice_rt"
    await client.close()


@aio
async def test_nova_lane_in_body_overrides_default(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    await client.chat.completions.create(model="main", messages=MESSAGES, extra_body={"nova_lane": "bg_bot"})
    req = fake_frame_server.requests[-1]
    assert req["lane"] == "bg_bot" and "nova_lane" not in req["body"]
    await client.close()


@aio
async def test_non_stream_request_assembled(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    out = await client.chat.completions.create(model="main", messages=MESSAGES, stream=False)
    assert out.choices[0].message.content == "Hello"
    await client.close()


@aio
async def test_error_frame_maps_to_http_status(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    with pytest.raises(openai.NotFoundError):
        await client.chat.completions.create(model="missing", messages=MESSAGES)
    await client.close()


@aio
async def test_daemon_not_running_is_503(tmp_path):
    client = _sdk(str(tmp_path / "none.sock"))
    with pytest.raises(openai.APIStatusError) as e:
        await client.chat.completions.create(model="main", messages=MESSAGES)
    assert e.value.status_code == 503 and "not running" in str(e.value)
    await client.close()


@aio
async def test_closing_stream_cancels_the_request(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    stream = await client.chat.completions.create(model="slow", messages=MESSAGES, stream=True)
    async for _ in stream:
        break
    await stream.close()
    assert await asyncio.to_thread(fake_frame_server.eof.wait, 5)
    await client.close()


@aio
async def test_models_listing_and_client_ops(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    page = await client.models.list()
    assert [m.id for m in page.data] == ["main", "vlm"]
    await client.close()
    trt = TrtClient(fake_frame_server.sock)
    assert (await trt.health())["ok"] is True
    with pytest.raises(TrtError) as e:
        await TrtClient(fake_frame_server.sock + ".none").health()
    assert e.value.code == "not_running"


def test_sync_transport_and_health_sync(fake_frame_server_thread):
    sock = fake_frame_server_thread.sock
    with httpx.Client(transport=TrtTransport(sock), base_url=BASE_URL) as http:
        client = openai.OpenAI(base_url=BASE_URL, api_key="local", max_retries=0, http_client=http)
        out = client.chat.completions.create(model="main", messages=MESSAGES)
        assert out.choices[0].message.content == "Hello"
        stream = client.chat.completions.create(model="main", messages=MESSAGES, stream=True)
        assert "".join(c.choices[0].delta.content for c in stream
                       if c.choices and c.choices[0].delta.content) == "Hello"
        with pytest.raises(openai.NotFoundError):
            client.chat.completions.create(model="missing", messages=MESSAGES)
    assert health_sync(sock)["engines"]["main"]["ready"] is True
    with pytest.raises(TrtError) as e:
        health_sync(sock + ".none")
    assert e.value.code == "not_running"


OVERSIZE = [{"role": "user", "content": "a" * (MAX_FRAME_BYTES + 1)}]


@aio
async def test_oversize_request_is_413(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    with pytest.raises(openai.APIStatusError) as e:
        await client.chat.completions.create(model="main", messages=OVERSIZE)
    assert e.value.status_code == 413
    await client.close()


def test_oversize_request_is_413_sync(fake_frame_server_thread):
    with httpx.Client(transport=TrtTransport(fake_frame_server_thread.sock), base_url=BASE_URL) as http:
        client = openai.OpenAI(base_url=BASE_URL, api_key="local", max_retries=0, http_client=http)
        with pytest.raises(openai.APIStatusError) as e:
            client.chat.completions.create(model="main", messages=OVERSIZE)
    assert e.value.status_code == 413


@aio
async def test_error_after_first_chunk_ends_stream_with_error(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    stream = await client.chat.completions.create(model="late_error", messages=MESSAGES, stream=True)
    with pytest.raises(openai.APIError, match="engine died"):
        async for _ in stream:
            pass
    await client.close()


def test_error_after_first_chunk_ends_stream_with_error_sync(fake_frame_server_thread):
    with httpx.Client(transport=TrtTransport(fake_frame_server_thread.sock), base_url=BASE_URL) as http:
        client = openai.OpenAI(base_url=BASE_URL, api_key="local", max_retries=0, http_client=http)
        stream = client.chat.completions.create(model="late_error", messages=MESSAGES, stream=True)
        with pytest.raises(openai.APIError, match="engine died"):
            for _ in stream:
                pass


def _sync_sdk(sock, timeout):
    http = httpx.Client(transport=TrtTransport(sock), base_url=BASE_URL, timeout=timeout)
    return openai.OpenAI(base_url=BASE_URL, api_key="local", max_retries=0, http_client=http)


@aio
async def test_async_hung_daemon_times_out_and_cancels_request(fake_frame_server):
    client = openai.AsyncOpenAI(base_url=BASE_URL, api_key="local", max_retries=0,
                                http_client=trt_async_http_client(fake_frame_server.sock, timeout=0.3))
    for stream in (False, True):
        fake_frame_server.eof.clear()
        t0 = time.monotonic()
        with pytest.raises(openai.APITimeoutError):
            await client.chat.completions.create(model="hang", messages=MESSAGES, stream=stream)
        assert time.monotonic() - t0 < 2.0
        assert await asyncio.to_thread(fake_frame_server.eof.wait, 5)
    await client.close()


def test_sync_hung_daemon_times_out_and_closes_socket(fake_frame_server_thread):
    client = _sync_sdk(fake_frame_server_thread.sock, 0.3)
    for stream in (False, True):
        fake_frame_server_thread.eof.clear()
        t0 = time.monotonic()
        with pytest.raises(openai.APITimeoutError):
            client.chat.completions.create(model="hang", messages=MESSAGES, stream=stream)
        assert time.monotonic() - t0 < 2.0
        assert fake_frame_server_thread.eof.wait(5)


@aio
async def test_stall_mid_stream_times_out(fake_frame_server):
    client = openai.AsyncOpenAI(base_url=BASE_URL, api_key="local", max_retries=0,
                                http_client=trt_async_http_client(fake_frame_server.sock, timeout=0.3))
    stream = await client.chat.completions.create(model="slow", messages=MESSAGES, stream=True)
    t0 = time.monotonic()
    with pytest.raises((httpx.ReadTimeout, openai.APITimeoutError)):
        async for _ in stream:
            pass
    assert time.monotonic() - t0 < 2.0
    await client.close()


@aio
async def test_daemon_down_gives_clear_error_for_every_stream_mode(tmp_path):
    sock = str(tmp_path / "none.sock")
    client = _sdk(sock)
    for stream in (False, True):
        with pytest.raises(openai.APIStatusError) as e:
            await client.chat.completions.create(model="main", messages=MESSAGES, stream=stream)
        assert e.value.status_code == 503 and "not running" in str(e.value)
    await client.close()
    sync = _sync_sdk(sock, 5)
    with pytest.raises(openai.APIStatusError) as e:
        sync.chat.completions.create(model="main", messages=MESSAGES)
    assert e.value.status_code == 503


@aio
async def test_non_stream_preempted_is_retried_transparently(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    out = await client.chat.completions.create(model="preempt_once", messages=MESSAGES)
    assert out.choices[0].message.content == "Hello" and fake_frame_server.preempts == 1
    await client.close()


def test_non_stream_preempted_is_retried_transparently_sync(fake_frame_server_thread):
    client = _sync_sdk(fake_frame_server_thread.sock, 5)
    out = client.chat.completions.create(model="preempt_once", messages=MESSAGES)
    assert out.choices[0].message.content == "Hello" and fake_frame_server_thread.preempts == 1


@aio
async def test_stream_preempted_is_not_retried_and_retries_are_bounded(fake_frame_server):
    client = _sdk(fake_frame_server.sock)
    with pytest.raises(openai.APIStatusError):
        await client.chat.completions.create(model="preempt_always", messages=MESSAGES, stream=True)
    assert fake_frame_server.preempts == 1
    with pytest.raises(openai.APIStatusError):
        await client.chat.completions.create(model="preempt_always", messages=MESSAGES)
    assert fake_frame_server.preempts == 1 + 4
    await client.close()


@aio
async def test_closing_one_lane_transport_leaves_the_shared_client_open(fake_frame_server):
    from cabin.trt_broker.openai_transport import TrtAsyncTransport

    a = TrtAsyncTransport(fake_frame_server.sock, lane="voice_rt")
    b = TrtAsyncTransport(fake_frame_server.sock, lane="agent")
    gen = a._client.chat_completions({"model": "slow", "stream": True})
    assert (await gen.__anext__())["choices"][0]["delta"]["content"] == "Hel"
    pending = asyncio.ensure_future(gen.__anext__())
    await b.aclose()
    await asyncio.sleep(0.1)
    assert not pending.done()                       # not failed by the other lane closing
    pending.cancel()
    await asyncio.gather(pending, return_exceptions=True)
    await gen.aclose()
    await a._client.aclose()
