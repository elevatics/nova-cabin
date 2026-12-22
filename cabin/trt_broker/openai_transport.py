"""httpx transports that speak the OpenAI HTTP API on one side and daemon frames on the other."""
from __future__ import annotations

import asyncio
import json
import socket
import time
from collections.abc import AsyncIterator, Iterator

import httpx

from cabin.trt_broker.client import (
    TrtError,
    health_sync,
    not_running,
    send_sync,
    shared_trt_client,
)
from cabin.trt_broker.protocol import ProtocolError, read_frame_sync

BASE_URL = "http://nova-trt/v1"

HTTP_STATUS = {
    "bad_request": 400,
    "unknown_model": 404,
    "frame_too_large": 413,
    "overloaded": 429,
    "unsupported": 501,
    "not_ready": 503,
    "not_running": 503,
}


PREEMPT_RETRIES = 3
PREEMPT_BACKOFF_S = 0.15


def _timeouts(request: httpx.Request) -> tuple[float | None, float | None]:
    """The request's ``(connect, read)`` limits in seconds; ``None`` means unbounded."""
    t = request.extensions.get("timeout") or {}
    return t.get("connect"), t.get("read")


def _read_timeout(read: float | None) -> httpx.ReadTimeout:
    return httpx.ReadTimeout(f"no reply from the daemon within {read}s")


async def _anext(gen: AsyncIterator[dict], read: float | None) -> dict | None:
    """Next chunk of ``gen`` or ``None`` at its end; closes ``gen`` and raises ReadTimeout past ``read``."""
    async def step() -> dict | None:
        try:
            return await gen.__anext__()
        except StopAsyncIteration:
            return None

    try:
        return await asyncio.wait_for(step(), read)
    except TimeoutError:
        await gen.aclose()
        raise _read_timeout(read) from None


def _status(code: str) -> int:
    return HTTP_STATUS.get(code, 500)


def _error_body(code: str, message: str) -> dict:
    return {"error": {"message": message, "type": code, "code": code}}


def _error_response(err: TrtError) -> httpx.Response:
    return httpx.Response(_status(err.code), json=_error_body(err.code, err.message))


def _sse(obj: dict | str) -> bytes:
    data = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return b"data: " + data.encode("utf-8") + b"\n\n"


def assemble_completion(chunks: list[dict], model: str) -> dict:
    """Fold streamed ``chat.completion.chunk`` dicts into one ``chat.completion`` dict."""
    content: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish = None
    usage = None
    ident = f"chatcmpl-{int(time.time() * 1000)}"
    created = int(time.time())
    for c in chunks:
        ident = c.get("id") or ident
        created = c.get("created") or created
        if c.get("usage"):
            usage = c["usage"]
        for choice in c.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(tc.get("index", 0), {
                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    message: dict = {"role": "assistant", "content": "".join(content) or None}
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    out = {"id": ident, "object": "chat.completion", "created": created, "model": model,
           "choices": [{"index": 0, "message": message, "finish_reason": finish or "stop"}]}
    if usage:
        total = usage.get("total_tokens") or usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        out["usage"] = {**usage, "total_tokens": total}
    return out


def _parse(request: httpx.Request, default_lane: str):
    """Return ``(kind, body, lane)`` for a request the transport understands, else ``(None, None, None)``."""
    path = request.url.path.rstrip("/")
    if request.method == "POST" and path.endswith("/chat/completions"):
        try:
            body = json.loads(request.content or b"{}")
        except ValueError:
            raise TrtError("bad_request", "request body is not valid JSON") from None
        if not isinstance(body, dict):
            raise TrtError("bad_request", "request body must be a JSON object")
        lane = body.pop("nova_lane", None) or default_lane
        from ..prompt_prefix import prepare_trt_request
        return "chat", prepare_trt_request(body), lane
    if request.method == "GET" and path.endswith("/models"):
        return "models", None, default_lane
    return None, None, None


def _models_response(health: dict) -> httpx.Response:
    data = [{"id": role, "object": "model"} for role in (health.get("engines") or {})]
    return httpx.Response(200, json={"object": "list", "data": data})


def _not_found(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404, json=_error_body("bad_request", f"unsupported route {request.url.path}"))


class _AsyncSse(httpx.AsyncByteStream):
    def __init__(self, first: dict | None, gen: AsyncIterator[dict], read: float | None = None) -> None:
        self._first, self._gen, self._read = first, gen, read

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            if self._first is not None:
                yield _sse(self._first)
            while (chunk := await _anext(self._gen, self._read)) is not None:
                yield _sse(chunk)
        except TrtError as e:
            yield _sse(_error_body(e.code, e.message))
            return
        yield _sse("[DONE]")

    async def aclose(self) -> None:
        await self._gen.aclose()


class TrtAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, sock_path: str, *, lane: str = "voice_rt", connect_timeout: float = 2.0) -> None:
        self.sock_path, self.lane = sock_path, lane
        self._client = shared_trt_client(sock_path, connect_timeout)

    async def aclose(self) -> None:
        """The client is process-wide and shared by every lane; it is closed once by ``close_shared_clients`` at engine shutdown."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            kind, body, lane = _parse(request, self.lane)
            if kind == "models":
                return _models_response(await self._client.health())
            if kind is None:
                return _not_found(request)
            connect, read = _timeouts(request)
            if body.get("stream"):
                gen = self._client.chat_completions(body, lane=lane, connect_timeout=connect)
                try:
                    first = await _anext(gen, read)
                except TrtError:
                    await gen.aclose()
                    raise
                return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                      stream=_AsyncSse(first, gen, read))
            chunks = await self._collect(body, lane, connect, read)
            return httpx.Response(200, json=assemble_completion(chunks, str(body.get("model", ""))))
        except TrtError as e:
            return _error_response(e)

    async def _collect(self, body: dict, lane: str, connect: float | None, read: float | None) -> list[dict]:
        for attempt in range(PREEMPT_RETRIES + 1):
            gen = self._client.chat_completions(body, lane=lane, connect_timeout=connect)
            chunks: list[dict] = []
            try:
                while (chunk := await _anext(gen, read)) is not None:
                    chunks.append(chunk)
                return chunks
            except TrtError as e:
                if e.code != "preempted" or attempt == PREEMPT_RETRIES:
                    raise
                await asyncio.sleep(PREEMPT_BACKOFF_S)
            finally:
                await gen.aclose()
        raise AssertionError("unreachable")


def _sync_chunks(sock_path: str, body: dict, lane: str, connect_timeout: float,
                 read_timeout: float | None = None) -> Iterator[dict]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(connect_timeout)
    try:
        try:
            s.connect(sock_path)
        except (TimeoutError, FileNotFoundError, ConnectionRefusedError, PermissionError):
            raise not_running(sock_path) from None
        s.settimeout(read_timeout)
        send_sync(s, {"id": "1", "op": "chat_completions", "lane": lane, "body": body}, sock_path)
        with s.makefile("rb") as f:
            while True:
                try:
                    frame = read_frame_sync(f)
                except TimeoutError:
                    raise _read_timeout(read_timeout) from None
                except (ProtocolError, OSError) as e:
                    raise TrtError("engine_error", f"bad reply from daemon: {e}") from None
                if frame is None:
                    raise TrtError("engine_error", "daemon closed the connection")
                kind = frame.get("type")
                if kind == "chunk":
                    yield frame["chunk"]
                elif kind == "end":
                    return
                elif kind == "error":
                    raise TrtError(frame.get("code", "engine_error"), frame.get("message", ""))
    finally:
        s.close()


class _SyncSse(httpx.SyncByteStream):
    def __init__(self, first: dict | None, gen: Iterator[dict]) -> None:
        self._first, self._gen = first, gen

    def __iter__(self) -> Iterator[bytes]:
        try:
            if self._first is not None:
                yield _sse(self._first)
            for chunk in self._gen:
                yield _sse(chunk)
        except TrtError as e:
            yield _sse(_error_body(e.code, e.message))
            return
        yield _sse("[DONE]")

    def close(self) -> None:
        self._gen.close()


class TrtTransport(httpx.BaseTransport):
    def __init__(self, sock_path: str, *, lane: str = "voice_rt", connect_timeout: float = 2.0) -> None:
        self.sock_path, self.lane, self.connect_timeout = sock_path, lane, connect_timeout

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            kind, body, lane = _parse(request, self.lane)
            if kind == "models":
                return _models_response(health_sync(self.sock_path, self.connect_timeout))
            if kind is None:
                return _not_found(request)
            connect, read = _timeouts(request)
            limit = self.connect_timeout if connect is None else min(self.connect_timeout, connect)
            if body.get("stream"):
                gen = _sync_chunks(self.sock_path, body, lane, limit, read)
                try:
                    first = next(gen)
                except StopIteration:
                    first = None
                except TrtError:
                    gen.close()
                    raise
                return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                      stream=_SyncSse(first, gen))
            for attempt in range(PREEMPT_RETRIES + 1):
                try:
                    chunks = list(_sync_chunks(self.sock_path, body, lane, limit, read))
                    break
                except TrtError as e:
                    if e.code != "preempted" or attempt == PREEMPT_RETRIES:
                        raise
                    time.sleep(PREEMPT_BACKOFF_S)
            return httpx.Response(200, json=assemble_completion(chunks, str(body.get("model", ""))))
        except TrtError as e:
            return _error_response(e)


def trt_async_http_client(sock_path: str, *, lane: str = "voice_rt", timeout: float = 60.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=TrtAsyncTransport(sock_path, lane=lane), base_url=BASE_URL, timeout=timeout)


def trt_http_client(sock_path: str, *, lane: str = "voice_rt", timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(transport=TrtTransport(sock_path, lane=lane), base_url=BASE_URL, timeout=timeout)


_ASYNC_CLIENTS: dict[tuple[str, str], httpx.AsyncClient] = {}
_SYNC_CLIENTS: dict[tuple[str, str], httpx.Client] = {}


def shared_trt_async_http_client(sock_path: str, lane: str = "voice_rt") -> httpx.AsyncClient:
    """One process-lifetime async client per (socket, lane); requests multiplex over one daemon connection per event loop."""
    key = (sock_path, lane)
    if key not in _ASYNC_CLIENTS:
        _ASYNC_CLIENTS[key] = trt_async_http_client(sock_path, lane=lane)
    return _ASYNC_CLIENTS[key]


def shared_trt_http_client(sock_path: str, lane: str = "voice_rt") -> httpx.Client:
    """One process-lifetime sync client per (socket, lane)."""
    key = (sock_path, lane)
    if key not in _SYNC_CLIENTS:
        _SYNC_CLIENTS[key] = trt_http_client(sock_path, lane=lane)
    return _SYNC_CLIENTS[key]
