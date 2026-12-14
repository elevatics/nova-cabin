import asyncio

import pytest
from aio_helper import aio

from cabin.trt_broker.protocol import (
    MAX_FRAME_BYTES,
    ProtocolError,
    decode_payload,
    encode_frame,
    read_frame,
    validate_request,
)


def test_frame_round_trip():
    obj = {"id": "1", "op": "health"}
    data = encode_frame(obj)
    assert data[:4] == len(data[4:]).to_bytes(4, "big") and decode_payload(data[4:]) == obj


def test_oversize_frame_rejected():
    with pytest.raises(ProtocolError) as e:
        encode_frame({"x": "a" * (MAX_FRAME_BYTES + 1)})
    assert e.value.code == "frame_too_large"


@aio
async def test_read_frame_eof_and_bad_json():
    r = asyncio.StreamReader()
    r.feed_eof()
    assert await read_frame(r) is None
    r = asyncio.StreamReader()
    r.feed_data((3).to_bytes(4, "big") + b"{x}")
    r.feed_eof()
    with pytest.raises(ProtocolError) as e:
        await read_frame(r)
    assert e.value.code == "bad_request"


@aio
async def test_read_frame_truncated_mid_frame_is_eof():
    r = asyncio.StreamReader()
    r.feed_data((10).to_bytes(4, "big") + b"{}")
    r.feed_eof()
    assert await read_frame(r) is None


@aio
async def test_read_frame_declared_oversize():
    r = asyncio.StreamReader()
    r.feed_data((MAX_FRAME_BYTES + 1).to_bytes(4, "big"))
    r.feed_eof()
    with pytest.raises(ProtocolError) as e:
        await read_frame(r)
    assert e.value.code == "frame_too_large"


def test_validate_request():
    m = validate_request({"id": "a", "op": "chat_completions", "body": {"messages": []}})
    assert m["lane"] == "voice_rt"
    for bad in ({"op": "health"}, {"id": "a", "op": "nope"},
                {"id": "a", "op": "chat_completions", "body": {"messages": []}, "lane": "x"},
                {"id": "a", "op": "chat_completions", "body": "s"}):
        with pytest.raises(ProtocolError):
            validate_request(bad)
