"""Client for the daemon socket: async streaming client and a blocking health probe."""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import socket
import weakref
from collections.abc import AsyncIterator

from cabin.trt_broker.protocol import (
    ProtocolError,
    encode_frame,
    read_frame,
    read_frame_sync,
    write_frame_sync,
)


class TrtError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def not_running(sock_path: str) -> TrtError:
    return TrtError("not_running", f"nova-trt-daemon is not running at {sock_path}")


def _send_error(e: Exception, sock_path: str) -> TrtError:
    if isinstance(e, ProtocolError):
        return TrtError(e.code, e.message)
    return not_running(sock_path)


def send_sync(sock, obj: dict, sock_path: str) -> None:
    try:
        write_frame_sync(sock, obj)
    except (ProtocolError, OSError) as e:
        raise _send_error(e, sock_path) from None


_ids = itertools.count(1)


class _Connection:
    """One daemon connection on one event loop: a reader task fans reply frames out by request id."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writer = writer
        self._queues: dict[str, asyncio.Queue] = {}
        self._write_lock = asyncio.Lock()
        self.closed = False
        self._reader_task = asyncio.get_running_loop().create_task(self._read_loop(reader))

    async def _read_loop(self, reader: asyncio.StreamReader) -> None:
        err = TrtError("engine_error", "connection to the daemon was closed")
        try:
            while True:
                frame = await read_frame(reader)
                if frame is None:
                    err = TrtError("engine_error", "daemon closed the connection")
                    return
                queue = self._queues.get(frame.get("id"))
                if queue is not None:
                    queue.put_nowait(frame)
        except (ProtocolError, OSError) as e:
            err = TrtError("engine_error", f"bad reply from daemon: {e}")
        finally:
            self._fail(err)

    def _fail(self, err: TrtError) -> None:
        self.closed = True
        queues, self._queues = self._queues, {}
        for queue in queues.values():
            queue.put_nowait(err)
        self._writer.close()

    def register(self, rid: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self._queues[rid] = queue
        return queue

    def forget(self, rid: str) -> bool:
        """Drop ``rid``; True when it was still awaiting its final frame."""
        return self._queues.pop(rid, None) is not None

    async def send(self, obj: dict, sock_path: str) -> None:
        try:
            data = encode_frame(obj)             # a request that cannot be framed fails alone
        except ProtocolError as e:
            raise _send_error(e, sock_path) from None
        try:
            async with self._write_lock:
                self._writer.write(data)
                await self._writer.drain()
        except (ProtocolError, OSError) as e:
            self._fail(TrtError("engine_error", "connection to the daemon was lost"))
            raise _send_error(e, sock_path) from None

    def cancel(self, target: str) -> None:
        """Best-effort cancel of ``target``; one synchronous write, so it is safe while unwinding."""
        if self.closed:
            return
        try:
            self._writer.write(encode_frame({"id": str(next(_ids)), "op": "cancel", "target": target}))
        except (ProtocolError, OSError):
            pass

    async def aclose(self) -> None:
        self._fail(TrtError("engine_error", "client closed the connection"))
        self._reader_task.cancel()
        await asyncio.gather(self._reader_task, return_exceptions=True)
        with contextlib.suppress(OSError):
            await self._writer.wait_closed()

    def abort(self) -> None:
        self._fail(TrtError("engine_error", "client closed the connection"))
        self._reader_task.cancel()


class _LoopState:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.conn: _Connection | None = None


async def _reply(queue: asyncio.Queue) -> dict:
    item = await queue.get()
    if isinstance(item, TrtError):
        raise item
    return item


class TrtClient:
    """Async daemon client; requests share one connection per event loop, matched to replies by id."""

    def __init__(self, sock_path: str, *, connect_timeout: float = 2.0) -> None:
        self.sock_path = sock_path
        self.connect_timeout = connect_timeout
        self._states: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState] = weakref.WeakKeyDictionary()

    async def _open(self, timeout: float | None) -> _Connection:
        limit = self.connect_timeout if timeout is None else min(self.connect_timeout, timeout)
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.sock_path), limit)
        except (TimeoutError, FileNotFoundError, ConnectionRefusedError, PermissionError):
            raise not_running(self.sock_path) from None
        return _Connection(reader, writer)

    async def _connection(self, timeout: float | None = None) -> _Connection:
        loop = asyncio.get_running_loop()
        state = self._states.get(loop)
        if state is None:
            state = self._states[loop] = _LoopState()
        async with state.lock:
            if state.conn is None or state.conn.closed:
                state.conn = await self._open(timeout)
            return state.conn

    async def chat_completions(self, body: dict, *, lane: str = "voice_rt",
                               connect_timeout: float | None = None) -> AsyncIterator[dict]:
        conn = await self._connection(connect_timeout)
        rid = str(next(_ids))
        queue = conn.register(rid)
        try:
            await conn.send({"id": rid, "op": "chat_completions", "lane": lane, "body": body}, self.sock_path)
            while True:
                frame = await _reply(queue)
                kind = frame.get("type")
                if kind == "chunk":
                    yield frame["chunk"]
                elif kind == "end":
                    conn.forget(rid)
                    return
                elif kind == "error":
                    conn.forget(rid)
                    raise TrtError(frame.get("code", "engine_error"), frame.get("message", ""))
        finally:
            if conn.forget(rid):
                conn.cancel(rid)

    async def _call(self, op: str, **fields) -> dict:
        conn = await self._connection()
        rid = str(next(_ids))
        queue = conn.register(rid)
        try:
            await conn.send({"id": rid, "op": op, **fields}, self.sock_path)
            frame = await _reply(queue)
        finally:
            conn.forget(rid)
        if frame.get("type") == "error":
            raise TrtError(frame.get("code", "engine_error"), frame.get("message", ""))
        return frame.get("result", {})

    async def health(self) -> dict:
        return await self._call("health")

    async def stats(self) -> dict:
        return await self._call("stats")

    async def voice_hint(self, active: bool) -> None:
        await self._call("voice_hint", active=active)

    async def aclose(self) -> None:
        """Close every connection and fail the requests still in flight; later calls reconnect."""
        running = asyncio.get_running_loop()
        for loop, state in list(self._states.items()):
            conn, state.conn = state.conn, None
            if conn is None:
                continue
            if loop is running:
                await conn.aclose()
            elif not loop.is_closed():
                loop.call_soon_threadsafe(conn.abort)


_SHARED: dict[tuple[str, float], TrtClient] = {}


def shared_trt_client(sock_path: str, connect_timeout: float = 2.0) -> TrtClient:
    """The process-wide client for a socket, so every lane and caller rides one connection."""
    key = (sock_path, connect_timeout)
    if key not in _SHARED:
        _SHARED[key] = TrtClient(sock_path, connect_timeout=connect_timeout)
    return _SHARED[key]


async def close_shared_clients() -> None:
    """Close every process-wide client once, at shutdown."""
    for client in list(_SHARED.values()):
        await client.aclose()


def health_sync(sock_path: str, timeout: float = 2.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        try:
            s.connect(sock_path)
        except (TimeoutError, FileNotFoundError, ConnectionRefusedError, PermissionError):
            raise not_running(sock_path) from None
        send_sync(s, {"id": "health", "op": "health"}, sock_path)
        with s.makefile("rb") as f:
            try:
                frame = read_frame_sync(f)
            except (ProtocolError, OSError) as e:
                raise TrtError("engine_error", f"bad reply from daemon: {e}") from None
        if frame is None:
            raise TrtError("engine_error", "daemon closed the connection")
        if frame.get("type") == "error":
            raise TrtError(frame.get("code", "engine_error"), frame.get("message", ""))
        return frame.get("result", {})
    finally:
        s.close()
