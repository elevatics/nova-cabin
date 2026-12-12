"""Phase 3 tests: CUDA streaming TTS (WS /ws/tts + HTTP), CudaRemoteTTS, and peripheral bus hardening."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
from fastapi.testclient import TestClient

from cabin.config import Settings
from cabin.peripherals.client import PeripheralClient
from cabin.peripherals.daemon import LocalPeripheralProvider
from cabin.providers.tts_cuda import CudaRemoteTTS
from cabin.tts import make_tts
from scripts.stt_cuda_server import create_app


class _FakeTtsBackend:
    def stream_pcm_chunks(self, text: str, *, voice: str | None = None):
        _ = voice
        for word in text.split():
            if word:
                yield b"\x01\x00" * 1200


def test_stt_cuda_server_tts_ws_and_http():
    app = create_app(tts_backend_factory=lambda _kind: _FakeTtsBackend())
    tc = TestClient(app)

    hz = tc.get("/healthz").json()
    assert hz["ok"] is True
    assert hz["tts_default_model"] == "cuda_phonon"
    assert "cuda_phonon" in hz["supported_tts_models"]

    r = tc.post("/v1/audio/speech", json={"model": "cuda_phonon", "input": "Hello driver", "response_format": "pcm"})
    assert r.status_code == 200
    assert len(r.content) == 2 * 2400

    with tc.websocket_connect("/ws/tts") as ws:
        ws.send_text(json.dumps({"text": "Route ready", "model": "cuda_phonon"}))
        meta = ws.receive_json()
        assert meta["type"] == "meta" and meta["sample_rate"] == 24000
        pcm_total = 0
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                pcm_total += len(msg["bytes"])
            elif msg.get("text") is not None:
                ev = json.loads(msg["text"])
                if ev.get("type") == "done":
                    assert ev["duration_ms"] > 0
                    break
        assert pcm_total == 2 * 2400


def test_cuda_remote_tts_ws_and_http_fallback_and_make_tts():
    app = create_app(tts_backend_factory=lambda _kind: _FakeTtsBackend())
    transport = httpx.ASGITransport(app=app)

    @asynccontextmanager
    async def _fake_ws_connect(_url: str, **_kw):
        class _Ws:
            def __init__(self) -> None:
                self._items: list[bytes | str] = [
                    json.dumps({"type": "meta", "sample_rate": 24000}),
                    b"\x02\x00" * 2400,
                    b"\x03\x00" * 2400,
                    json.dumps({"type": "done", "duration_ms": 200.0}),
                ]

            async def send(self, _data: str) -> None:
                pass

            async def recv(self):
                return self._items.pop(0)

        yield _Ws()

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as hc:
            tts = CudaRemoteTTS("http://127.0.0.1:8766", hc, ws_connect=_fake_ws_connect)
            chunks = [c async for c in tts.synth_stream("Turn left ahead")]
            assert sum(len(c.pcm16) for c in chunks) == 9600

            # HTTP /v1/audio/speech fallback when WS fails
            @asynccontextmanager
            async def _broken_ws(_url: str, **_kw):
                raise OSError("ws refused")
                yield  # pragma: no cover

            tts_http = CudaRemoteTTS("http://127.0.0.1:8766", hc, ws_connect=_broken_ws)
            sp = await tts_http.synth("Two words")
            assert len(sp.pcm16) == 2 * 2400

            cfg = Settings({"TTS_PROVIDER": "cuda_phonon", "CUDA_TTS_URL": "http://127.0.0.1:8766"})
            selected = make_tts(cfg, hc)
            assert isinstance(selected, CudaRemoteTTS)

    asyncio.run(run())


def test_peripheral_client_persistent_retry_and_daemon_freshness():
    attempts = {"count": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ConnectError("transient hiccup", request=req)
        return httpx.Response(200, json={"ok": True})

    async def run() -> None:
        hc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pc = PeripheralClient("http://127.0.0.1:8770", "a" * 32, http_client=hc)
        res = await pc.healthz()
        assert res == {"ok": True}
        assert attempts["count"] == 2
        assert pc.consecutive_failures == 0
        assert pc.last_ok_at is not None
        await pc.aclose()
        await hc.aclose()

    asyncio.run(run())

    prov = LocalPeripheralProvider(start_gpsd=False)
    st = prov.status()
    assert "fix_age_s" in st["gps"]
    assert "frames_served" in st["camera"]
    assert "frame_age_s" in st["camera"]
