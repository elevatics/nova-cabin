"""Frame codec and request validation for the daemon socket. Stdlib only."""
from __future__ import annotations

import asyncio
import json
import struct

MAX_FRAME_BYTES = 32 * 1024 * 1024
HEADER = struct.Struct(">I")

OPS = ("chat_completions", "cancel", "health", "stats", "voice_hint", "embed_media")
LANES = ("voice_rt", "omni_interactive", "bg_bot")
ERROR_CODES = ("bad_request", "unknown_op", "unknown_model", "frame_too_large", "overloaded",
               "preempted", "unsupported", "engine_error", "not_ready")


class ProtocolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def encode_frame(obj: dict) -> bytes:
    payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError("frame_too_large", f"frame of {len(payload)} bytes exceeds {MAX_FRAME_BYTES}")
    return HEADER.pack(len(payload)) + payload


def decode_payload(data: bytes) -> dict:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ProtocolError("bad_request", f"frame is not valid UTF-8 JSON: {e}") from None
    if not isinstance(obj, dict):
        raise ProtocolError("bad_request", "frame must encode a JSON object")
    return obj


def _check_length(n: int) -> None:
    if n > MAX_FRAME_BYTES:
        raise ProtocolError("frame_too_large", f"declared frame of {n} bytes exceeds {MAX_FRAME_BYTES}")


async def read_frame(reader: asyncio.StreamReader) -> dict | None:
    try:
        header = await reader.readexactly(HEADER.size)
        (n,) = HEADER.unpack(header)
        _check_length(n)
        data = await reader.readexactly(n)
    except asyncio.IncompleteReadError:
        return None
    return decode_payload(data)


async def write_frame(writer: asyncio.StreamWriter, obj: dict) -> None:
    writer.write(encode_frame(obj))
    await writer.drain()


def _read_exact(fileobj, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        part = fileobj.read(n - len(buf))
        if not part:
            return None
        buf += part
    return buf


def read_frame_sync(fileobj) -> dict | None:
    header = _read_exact(fileobj, HEADER.size)
    if header is None:
        return None
    (n,) = HEADER.unpack(header)
    _check_length(n)
    data = _read_exact(fileobj, n)
    return None if data is None else decode_payload(data)


def write_frame_sync(sock, obj: dict) -> None:
    sock.sendall(encode_frame(obj))


def validate_request(msg: dict) -> dict:
    rid = msg.get("id")
    if not isinstance(rid, str) or not rid:
        raise ProtocolError("bad_request", "request needs a string id")
    op = msg.get("op")
    if op not in OPS:
        raise ProtocolError("unknown_op", f"unknown op {op!r}")
    out = dict(msg)
    if op == "chat_completions":
        if not isinstance(msg.get("body"), dict):
            raise ProtocolError("bad_request", "chat_completions needs an object body")
        lane = msg.get("lane", "voice_rt")
        if lane not in LANES:
            raise ProtocolError("bad_request", f"unknown lane {lane!r}")
        out["lane"] = lane
    elif op == "cancel":
        if not isinstance(msg.get("target"), str):
            raise ProtocolError("bad_request", "cancel needs a string target")
    elif op == "voice_hint" and not isinstance(msg.get("active"), bool):
        raise ProtocolError("bad_request", "voice_hint needs a boolean active")
    return out
