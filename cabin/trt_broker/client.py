"""Client for the daemon socket: async streaming client and a blocking health probe."""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import socket
from collections.abc import AsyncIterator

from cabin.trt_broker.protocol import (
    ProtocolError,
    read_frame,
    read_frame_sync,
    write_frame,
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


async def _send(writer: asyncio.StreamWriter, obj: dict, sock_path: str) -> None:
    try:
        await write_frame(writer, obj)
    except (ProtocolError, OSError) as e:
        raise _send_error(e, sock_path) from None


def send_sync(sock, obj: dict, sock_path: str) -> None:
    try:
        write_frame_sync(sock, obj)
    except (ProtocolError, OSError) as e:
        raise _send_error(e, sock_path) from None


_ids = itertools.count(1)


class TrtClient:
    def __init__(self, sock_path: str, *, connect_timeout: float = 2.0) -> None:
        self.sock_path = sock_path
        self.connect_timeout = connect_timeout

    async def _connect(self, timeout: float | None = None):
        limit = self.connect_timeout if timeout is None else min(self.connect_timeout, timeout)
        try:
            return await asyncio.wait_for(asyncio.open_unix_connection(self.sock_path), limit)
        except (TimeoutError, FileNotFoundError, ConnectionRefusedError, PermissionError):
            raise not_running(self.sock_path) from None

    @staticmethod
    async def _close(writer: asyncio.StreamWriter) -> None:
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()

    async def _recv(self, reader: asyncio.StreamReader) -> dict:
        try:
            frame = await read_frame(reader)
        except (ProtocolError, OSError) as e:
            raise TrtError("engine_error", f"bad reply from daemon: {e}") from None
        if frame is None:
            raise TrtError("engine_error", "daemon closed the connection")
        return frame

    async def chat_completions(self, body: dict, *, lane: str = "voice_rt",
                               connect_timeout: float | None = None) -> AsyncIterator[dict]:
        reader, writer = await self._connect(connect_timeout)
        try:
            rid = str(next(_ids))
            await _send(writer, {"id": rid, "op": "chat_completions", "lane": lane, "body": body}, self.sock_path)
            while True:
                frame = await self._recv(reader)
                kind = frame.get("type")
                if kind == "chunk":
                    yield frame["chunk"]
                elif kind == "end":
                    return
                elif kind == "error":
                    raise TrtError(frame.get("code", "engine_error"), frame.get("message", ""))
        finally:
            await self._close(writer)

    async def _call(self, op: str, **fields) -> dict:
        reader, writer = await self._connect()
        try:
            await _send(writer, {"id": str(next(_ids)), "op": op, **fields}, self.sock_path)
            frame = await self._recv(reader)
            if frame.get("type") == "error":
                raise TrtError(frame.get("code", "engine_error"), frame.get("message", ""))
            return frame.get("result", {})
        finally:
            await self._close(writer)

    async def health(self) -> dict:
        return await self._call("health")

    async def stats(self) -> dict:
        return await self._call("stats")

    async def voice_hint(self, active: bool) -> None:
        await self._call("voice_hint", active=active)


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
