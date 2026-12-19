"""TrtClient keeps one multiplexed connection per event loop."""
import asyncio
import threading

import pytest
from aio_helper import aio

from cabin.trt_broker.client import TrtClient, TrtError
from cabin.trt_broker.protocol import read_frame, write_frame


def _chunk(text):
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


class MuxDaemon:
    """Frame server on its own loop; request behaviour is picked by ``body["model"]``."""

    def __init__(self, sock: str) -> None:
        self.sock = sock
        self.connections = 0
        self.requests: list[dict] = []
        self.cancels: list[str] = []
        self.cancelled = threading.Event()
        self.closers: list = []
        self._gates: dict[str, asyncio.Event] = {}
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def release(self, name: str) -> None:
        self._loop.call_soon_threadsafe(self._gates[name].set)

    async def _serve(self, writer, lock, msg):
        rid, model = msg["id"], msg["body"].get("model", "")

        async def send(frame):
            async with lock:
                await write_frame(writer, {"id": rid, **frame})

        if model.startswith("gated:"):
            name = model.split(":", 1)[1]
            await send({"type": "chunk", "chunk": _chunk(f"{name}0")})
            await self._gates[name].wait()
            await send({"type": "chunk", "chunk": _chunk(f"{name}1")})
            await send({"type": "end"})
        elif model == "drop":
            await send({"type": "chunk", "chunk": _chunk("d0")})
            writer.close()
        elif model == "hold":
            await send({"type": "chunk", "chunk": _chunk("h0")})
            await asyncio.Event().wait()
        else:
            await send({"type": "chunk", "chunk": _chunk("o0")})
            await send({"type": "end"})

    async def _handle(self, reader, writer):
        self.connections += 1
        lock = asyncio.Lock()
        tasks: dict[str, asyncio.Task] = {}
        self.closers.append(writer)
        try:
            while (msg := await read_frame(reader)) is not None:
                self.requests.append(msg)
                if msg["op"] == "health":
                    async with lock:
                        await write_frame(writer, {"id": msg["id"], "type": "result", "result": {"ok": True}})
                elif msg["op"] == "cancel":
                    self.cancels.append(msg["target"])
                    task = tasks.pop(msg["target"], None)
                    if task is not None:
                        task.cancel()
                        async with lock:
                            await write_frame(writer, {"id": msg["target"], "type": "end"})
                    self.cancelled.set()
                else:
                    tasks[msg["id"]] = asyncio.create_task(self._serve(writer, lock, msg))
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            writer.close()

    def _run(self):
        loop = asyncio.new_event_loop()
        self._loop = loop
        self._gates = {n: asyncio.Event() for n in ("a", "b")}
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
def daemon(tmp_path):
    d = MuxDaemon(str(tmp_path / "mux.sock"))
    d.start()
    yield d
    d.stop()


def _text(frame):
    return frame["choices"][0]["delta"]["content"]


async def _first(gen):
    return _text(await gen.__anext__())


@aio
async def test_concurrent_streams_share_one_connection(daemon):
    client = TrtClient(daemon.sock)
    ga = client.chat_completions({"model": "gated:a"})
    gb = client.chat_completions({"model": "gated:b"})
    assert await _first(ga) == "a0"
    assert await _first(gb) == "b0"
    daemon.release("b")
    daemon.release("a")
    rest_a = [_text(c) async for c in ga]
    rest_b = [_text(c) async for c in gb]
    assert rest_a == ["a1"] and rest_b == ["b1"]
    assert daemon.connections == 1
    await client.aclose()


@aio
async def test_sequential_calls_reuse_the_connection(daemon):
    client = TrtClient(daemon.sock)
    for _ in range(3):
        assert [_text(c) async for c in client.chat_completions({"model": "x"})] == ["o0"]
    assert (await client.health())["ok"] is True
    assert daemon.connections == 1
    await client.aclose()


@aio
async def test_daemon_drop_fails_inflight_and_next_call_reconnects(daemon):
    client = TrtClient(daemon.sock)
    gen = client.chat_completions({"model": "drop"})
    assert await _first(gen) == "d0"
    with pytest.raises(TrtError) as e:
        await gen.__anext__()
    assert e.value.code == "engine_error"
    assert [_text(c) async for c in client.chat_completions({"model": "x"})] == ["o0"]
    assert daemon.connections == 2
    await client.aclose()


@aio
async def test_abandoned_stream_cancels_by_id_and_keeps_connection(daemon):
    client = TrtClient(daemon.sock)
    other = client.chat_completions({"model": "gated:a"})
    assert await _first(other) == "a0"
    held = client.chat_completions({"model": "hold"})
    assert await _first(held) == "h0"
    held_id = next(r["id"] for r in daemon.requests if r["body"]["model"] == "hold")
    await held.aclose()
    assert await asyncio.to_thread(daemon.cancelled.wait, 5)
    assert daemon.cancels == [held_id]
    daemon.release("a")
    assert [_text(c) async for c in other] == ["a1"]
    assert daemon.connections == 1
    await client.aclose()


@aio
async def test_cancelled_consumer_task_sends_cancel(daemon):
    client = TrtClient(daemon.sock)
    started = asyncio.Event()

    async def consume():
        async for _ in client.chat_completions({"model": "hold"}):
            started.set()

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(daemon.cancelled.wait, 5)
    assert len(daemon.cancels) == 1
    await client.aclose()


@aio
async def test_aclose_fails_inflight_and_closes_connection(daemon):
    client = TrtClient(daemon.sock)
    gen = client.chat_completions({"model": "hold"})
    assert await _first(gen) == "h0"
    pending = asyncio.create_task(gen.__anext__())
    await asyncio.sleep(0.05)
    await client.aclose()
    with pytest.raises(TrtError) as e:
        await pending
    assert e.value.code == "engine_error"
    assert [_text(c) async for c in client.chat_completions({"model": "x"})] == ["o0"]
    assert daemon.connections == 2
    await client.aclose()


def test_connection_is_not_shared_across_event_loops(daemon):
    client = TrtClient(daemon.sock)

    async def once():
        out = [_text(c) async for c in client.chat_completions({"model": "x"})]
        await client.aclose()
        return out

    assert asyncio.run(once()) == ["o0"]
    assert asyncio.run(once()) == ["o0"]
    assert daemon.connections == 2


def test_loops_alive_together_get_separate_connections(daemon):
    client = TrtClient(daemon.sock)
    results: list = []

    def worker():
        async def go():
            results.append([_text(c) async for c in client.chat_completions({"model": "x"})])
        asyncio.run(go())

    async def main():
        results.append([_text(c) async for c in client.chat_completions({"model": "x"})])
        await asyncio.to_thread(lambda: (t := threading.Thread(target=worker), t.start(), t.join())[0])
        results.append([_text(c) async for c in client.chat_completions({"model": "x"})])
        await client.aclose()

    asyncio.run(main())
    assert results == [["o0"]] * 3
    assert daemon.connections == 2


@aio
async def test_oversize_request_fails_alone_while_a_stream_on_the_connection_completes(daemon):
    from cabin.trt_broker.protocol import MAX_FRAME_BYTES

    client = TrtClient(daemon.sock)
    ga = client.chat_completions({"model": "gated:a"})
    assert await _first(ga) == "a0"
    big = {"model": "x", "messages": [{"role": "user", "content": "a" * (MAX_FRAME_BYTES + 1)}]}
    with pytest.raises(TrtError) as e:
        [c async for c in client.chat_completions(big)]
    assert e.value.code == "frame_too_large"
    daemon.release("a")
    assert [_text(c) async for c in ga] == ["a1"]
    assert daemon.connections == 1
    await client.aclose()


@aio
async def test_close_shared_clients_closes_each_shared_client_once(daemon):
    from cabin.trt_broker.client import close_shared_clients, shared_trt_client

    client = shared_trt_client(daemon.sock)
    gen = client.chat_completions({"model": "hold"})
    assert await _first(gen) == "h0"
    pending = asyncio.create_task(gen.__anext__())
    await asyncio.sleep(0.05)
    await close_shared_clients()
    with pytest.raises(TrtError):
        await pending
