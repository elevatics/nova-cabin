"""Edge-LLM Qwen3-TTS backend, server routing, --tts-only mode and the client FallbackTTS."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import types

import httpx
import pytest
from fastapi.testclient import TestClient

from cabin.config import Settings
from cabin.providers.tts_cuda import CudaRemoteTTS
from cabin.tts import FallbackTTS, Speech, make_tts
from scripts import stt_cuda_server as srv


class _KindRecorder:
    def __init__(self) -> None:
        self.kinds: list[str] = []

    def __call__(self, kind: str):
        self.kinds.append(kind)

        class _B:
            def stream_pcm_chunks(self, text, *, voice=None):
                yield b"\x01\x00" * 1200

        return _B()


def test_trt_qwen3_alias_routes_to_backend():
    rec = _KindRecorder()
    tc = TestClient(srv.create_app(tts_backend_factory=rec))
    assert "trt_qwen3" in tc.get("/healthz").json()["supported_tts_models"]
    with tc.websocket_connect("/ws/tts") as ws:
        ws.send_text(json.dumps({"model": "qwen3-tts", "text": "Hi."}))
        meta = ws.receive_json()
        assert meta["sample_rate"] == 24000 and meta["model"] == "trt_qwen3"
        got = 0
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                got += len(msg["bytes"])
            elif json.loads(msg["text"]).get("type") == "done":
                break
        assert got > 0
    assert rec.kinds == ["trt_qwen3"]
    for alias in ("qwen/qwen3-tts-12hz-0.6b-customvoice", "trt_qwen3"):
        assert srv.resolve_tts_model_kind(alias) == "trt_qwen3"


def _install_fake_engine(monkeypatch, calls: dict):
    class AudioParams:
        def __init__(self, **kw):
            calls["params"] = kw

    class _Model:
        def generate_speech_stream(self, text, params):
            calls.setdefault("texts", []).append(text)
            for i in range(2):
                yield types.SimpleNamespace(audio_bytes=bytes([i + 1, 0]) * 8)

    def load_model(**kw):
        calls["load"] = kw
        return _Model()

    engine = types.ModuleType("tensorrt_edgellm.server.runtime.engine")
    engine.load_model = load_model
    engine.AudioParams = AudioParams
    for name in ("tensorrt_edgellm", "tensorrt_edgellm.server", "tensorrt_edgellm.server.runtime"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "tensorrt_edgellm.server.runtime.engine", engine)


def test_qwen3_backend_streams_audio_bytes(monkeypatch):
    calls: dict = {}
    _install_fake_engine(monkeypatch, calls)
    b = srv._Qwen3TrtTtsBackend("some/model", cache_dir="/c", speaker="ryan")
    assert calls["load"]["max_batch_size"] == 1
    out = list(b.stream_pcm_chunks("One. Two.", voice="aiden"))
    assert calls["params"]["voice"] == "aiden"
    assert calls["params"]["talker_top_k"] == 1
    assert out and all(isinstance(c, bytes) and c for c in out)
    assert b"\x01\x00" * 8 in out
    list(b.stream_pcm_chunks("Hello there."))
    assert calls["params"]["voice"] == "ryan"


def test_tts_only_skips_stt():
    def _boom(_kind):
        raise AssertionError("STT backend constructed")

    tc = TestClient(srv.create_app(tts_only=True, backend_factory=_boom,
                                   tts_backend_factory=_KindRecorder()))
    assert tc.get("/healthz").json()["ok"] is True
    r = tc.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"\x00\x00", "audio/wav")})
    assert r.status_code == 503


def test_tts_only_warns_without_ws_library(monkeypatch, caplog):
    for name in ("websockets", "wsproto"):
        monkeypatch.setitem(sys.modules, name, None)
    ran = {}
    monkeypatch.setattr(srv.uvicorn, "run", lambda app, **kw: ran.update(kw))
    with caplog.at_level(logging.WARNING):
        assert srv.main(["--tts-only", "--port", "1"]) == 0
    assert any("websockets" in r.getMessage() for r in caplog.records)
    assert ran["port"] == 1


class _Primary:
    def __init__(self, items, fail_at=None):
        self.items, self.fail_at = items, fail_at

    async def synth_stream(self, text):
        for i, it in enumerate(self.items):
            if self.fail_at == i:
                raise RuntimeError("primary down")
            yield it
        if self.fail_at == len(self.items):
            raise RuntimeError("primary down")


class _Fallback:
    def __init__(self):
        self.calls = 0

    async def synth_stream(self, text):
        self.calls += 1
        yield Speech(b"fb", [])


def _drain(tts, text="hi"):
    async def _run():
        return [c.pcm16 async for c in tts.synth_stream(text)]

    return asyncio.run(_run())


def test_fallback_before_first_chunk():
    fb = _Fallback()
    assert _drain(FallbackTTS(_Primary([], fail_at=0), fb)) == [b"fb"]
    assert fb.calls == 1


def test_no_fallback_after_audio_started():
    fb = _Fallback()
    tts = FallbackTTS(_Primary([Speech(b"a", [])], fail_at=1), fb)
    with pytest.raises(RuntimeError):
        _drain(tts)
    assert fb.calls == 0


def test_fallback_synth_non_streaming():
    class _P:
        async def synth(self, text):
            raise RuntimeError("down")

    class _F:
        async def synth(self, text):
            return Speech(b"ok", [])

    out = asyncio.run(FallbackTTS(_P(), _F()).synth("x"))
    assert out.pcm16 == b"ok"


def test_make_tts_trt_qwen3_requires_url(tmp_path):
    async def _go():
        async with httpx.AsyncClient() as http:
            cfg = Settings({"TTS_PROVIDER": "trt_qwen3", "CUDA_TTS_URL": ""})
            assert not isinstance(make_tts(cfg, http), FallbackTTS)
            cfg = Settings({"TTS_PROVIDER": "trt_qwen3", "CUDA_TTS_URL": "http://127.0.0.1:1"})
            t = make_tts(cfg, http)
            assert isinstance(t, FallbackTTS)
            assert isinstance(t.primary, CudaRemoteTTS) and t.primary.model == "trt_qwen3"

    asyncio.run(_go())


def test_tts_only_builds_without_multipart(monkeypatch):
    for name in ("multipart", "python_multipart"):
        monkeypatch.setitem(sys.modules, name, None)
    tc = TestClient(srv.create_app(tts_only=True, tts_backend_factory=_KindRecorder()))
    assert tc.get("/healthz").status_code == 200
    assert tc.post("/v1/audio/transcriptions", content=b"x").status_code == 503


def test_silent_primary_uses_fallback():
    fb = _Fallback()
    assert _drain(FallbackTTS(_Primary([]), fb)) == [b"fb"]
    assert fb.calls == 1


def test_remote_tts_no_http_repost_after_audio_started():
    posts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(1)
        return httpx.Response(200, content=b"\x00\x00" * 10)

    class _WS:
        def __init__(self):
            self.frames = [b"\x01\x00" * 100, json.dumps({"type": "error", "detail": "boom"})]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send(self, _m):
            pass

        async def recv(self):
            return self.frames.pop(0)

    async def _go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            tts = CudaRemoteTTS("http://x", http, ws_connect=lambda *a, **k: _WS())
            got = []
            with pytest.raises(RuntimeError):
                async for c in tts.synth_stream("hello there"):
                    got.append(c)
            return got

    got = asyncio.run(_go())
    assert len([c for c in got if c.pcm16]) == 1
    assert posts == []


def test_default_backend_passes_cache_cap_and_engine_limits(monkeypatch, tmp_path):
    calls: dict = {}
    _install_fake_engine(monkeypatch, calls)
    monkeypatch.setenv("TRT_EDGE_CACHE", "~/trt-cache")
    monkeypatch.delenv("TRT_CACHE_MAX_GB", raising=False)
    srv._default_tts_backend("trt_qwen3")
    kw = calls["load"]
    assert kw["engine_cache_max_size_gb"] == 150.0
    assert kw["max_input_len"] == 4096 and kw["max_kv_cache_capacity"] == 8192
    assert kw["cache_dir"] == str(__import__("pathlib").Path("~/trt-cache").expanduser())
    monkeypatch.setenv("TRT_CACHE_MAX_GB", "80")
    srv._default_tts_backend("trt_qwen3")
    assert calls["load"]["engine_cache_max_size_gb"] == 80.0


def _speech_post_voice(provider):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=b"\x00\x00" * 10)

    def _no_ws(*a, **k):
        raise OSError("no ws")

    async def _go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            cfg = Settings({"TTS_PROVIDER": provider, "CUDA_TTS_URL": "http://127.0.0.1:1", "PHONON_VOICE": "M1"})
            tts = make_tts(cfg, http)
            primary = getattr(tts, "primary", tts)
            primary._ws_connect = _no_ws
            await primary.synth("hello there")
            return tts

    tts = asyncio.run(_go())
    return seen[-1]["voice"], tts


def test_qwen3_request_uses_server_speaker():
    voice, _ = _speech_post_voice("trt_qwen3")
    assert voice is None
    assert _speech_post_voice("cuda_phonon")[0] == "M1"


class _Hung:
    async def synth_stream(self, text):
        await asyncio.sleep(30)
        yield Speech(b"late", [])


def test_hung_primary_falls_back_within_deadline():
    fb = _Fallback()
    tts = FallbackTTS(_Hung(), fb, first_audio_s=0.05)

    async def _run():
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        out = [c.pcm16 async for c in tts.synth_stream("hi")]
        return out, loop.time() - t0

    out, took = asyncio.run(_run())
    assert out == [b"fb"] and fb.calls == 1 and took < 2.0


def test_primary_with_only_empty_audio_falls_back():
    fb = _Fallback()
    primary = _Primary([Speech(b"", [("hi", 0.0, 0.1)])])
    assert _drain(FallbackTTS(primary, fb)) == [b"fb"]
    assert fb.calls == 1


def test_empty_chunks_are_held_until_audio_and_order_kept():
    fb = _Fallback()
    primary = _Primary([Speech(b"", [("a", 0.0, 0.1)]), Speech(b"x", [("b", 0.0, 0.1)]),
                        Speech(b"", [("c", 0.0, 0.1)])])

    async def _run():
        return [(c.pcm16, c.words) async for c in FallbackTTS(primary, fb).synth_stream("hi")]

    out = asyncio.run(_run())
    assert [c[0] for c in out] == [b"", b"x", b""]
    assert [c[1][0][0] for c in out] == ["a", "b", "c"]
    assert fb.calls == 0


def test_hung_primary_after_audio_is_not_replaced():
    class _Stall:
        async def synth_stream(self, text):
            yield Speech(b"a", [])
            await asyncio.sleep(0.2)
            yield Speech(b"b", [])

    fb = _Fallback()
    assert _drain(FallbackTTS(_Stall(), fb, first_audio_s=0.05)) == [b"a", b"b"]
    assert fb.calls == 0
