"""Thor CUDA STT Microservice (``127.0.0.1:8766``) serving ``cuda_cohere`` and ``cuda_nemotron``.

Exposes:
- ``GET  /healthz``                  liveness & loaded backends
- ``POST /v1/audio/transcriptions``  OpenAI-compatible multipart WAV/PCM16 endpoint
- ``WS   /ws/stt``                   streaming 16 kHz PCM16 with stabilized partials & final

Intended to run inside ``.venv-asr`` on Jetson AGX Thor while core ``nova-cabin``
connects cleanly over HTTP/WS via ``CUDA_STT_URL``.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import sys
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.audio import TTS_SR, resample, to_pcm16
from cabin.pipeline.pseudo_stream import PrefixStabilizer
from cabin.trt_broker.engines import DEFAULT_CACHE_MAX_GB
from cabin.tts import split_clauses

if TYPE_CHECKING:
    from cabin.providers.stt_cuda import CudaSTT

log = logging.getLogger("stt.cuda.server")

SAMPLE_RATE = 16000
BYTES_PER_S = SAMPLE_RATE * 2
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766

MODEL_ALIASES: dict[str, str] = {
    "cuda_cohere": "cuda_cohere",
    "cohere-transcribe-2.0-nano": "cuda_cohere",
    "coherelabs/cohere-transcribe-2.0-nano": "cuda_cohere",
    "cuda_nemotron": "cuda_nemotron",
    "nemotron-streaming-0.6b": "cuda_nemotron",
    "nemotron-speech-streaming-en-0.6b": "cuda_nemotron",
    "nvidia/nemotron-speech-streaming-en-0.6b": "cuda_nemotron",
}

TTS_MODEL_ALIASES: dict[str, str] = {
    "cuda_phonon": "cuda_phonon",
    "phonon": "cuda_phonon",
    "phonon-31m-en": "cuda_phonon",
    "gradium/phonon-31m-en": "cuda_phonon",
    "cuda_kokoro": "cuda_kokoro",
    "kokoro": "cuda_kokoro",
    "kokoro_onnx": "cuda_kokoro",
    "trt_qwen3": "trt_qwen3",
    "qwen3-tts": "trt_qwen3",
    "qwen/qwen3-tts-12hz-0.6b-customvoice": "trt_qwen3",
}

QWEN3_TTS_DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
QWEN3_TALKER_TEMPERATURE = 0.01
QWEN3_TALKER_TOP_K = 1
QWEN3_MAX_INPUT_LEN = 4096
QWEN3_MAX_KV_CACHE_CAPACITY = 8192


def resolve_model_kind(raw: str | None, fallback: str = "cuda_cohere") -> str:
    key = (raw or "").strip().lower()
    if not key:
        return fallback
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(f"Unsupported STT model {raw!r}; expected cuda_cohere or cuda_nemotron")


def resolve_tts_model_kind(raw: str | None, fallback: str = "cuda_phonon") -> str:
    key = (raw or "").strip().lower()
    if not key:
        return fallback
    if key in TTS_MODEL_ALIASES:
        return TTS_MODEL_ALIASES[key]
    raise ValueError(f"Unsupported TTS model {raw!r}; expected cuda_phonon, cuda_kokoro or trt_qwen3")


def _ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


class _PhononTtsBackend:
    """In-process streaming Phonon (gradium/phonon-31m-en) backend at 24 kHz mono PCM16."""

    def __init__(self, duration_delta: float = -0.25) -> None:
        from driveos.voice.tts import load_phonon

        self._model = load_phonon(duration_delta)

    def stream_pcm_chunks(self, text: str, *, voice: str | None = None):
        clauses = split_clauses(text, 180)
        for clause, pause_ms in clauses or [(text, 0)]:
            with self._model.stream(clause, voice=voice or None) as audio:
                rate = int(audio.sample_rate)
                for chunk in audio:
                    arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                    if rate != TTS_SR and arr.size > 0:
                        arr = resample(arr, rate, TTS_SR)
                    pcm = to_pcm16(arr)
                    if pcm:
                        yield pcm
            if pause_ms > 0:
                yield bytes(int(TTS_SR * pause_ms / 1000) * 2)


class _KokoroTtsBackend:
    """Fallback ONNX Kokoro backend (uses CUDAExecutionProvider when available)."""

    def __init__(self) -> None:
        import os

        from kokoro_onnx import Kokoro

        model_p = os.environ.get("KOKORO_MODEL", "").strip()
        voices_p = os.environ.get("KOKORO_VOICES", "").strip()
        if not model_p or not voices_p:
            raise RuntimeError("KOKORO_MODEL and KOKORO_VOICES env vars are required for cuda_kokoro")
        self._k = Kokoro(model_p, voices_p)

    def stream_pcm_chunks(self, text: str, *, voice: str | None = None):
        v = (voice or "af_heart").strip()
        for clause, pause_ms in split_clauses(text, 180) or [(text, 0)]:
            samples, sr = self._k.create(clause, voice=v, speed=1.05, lang="en-us")
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if int(sr) != TTS_SR and arr.size > 0:
                arr = resample(arr, int(sr), TTS_SR)
            pcm = to_pcm16(arr)
            if pcm:
                yield pcm
            if pause_ms > 0:
                yield bytes(int(TTS_SR * pause_ms / 1000) * 2)


class _Qwen3TrtTtsBackend:
    """TensorRT Edge-LLM Qwen3-TTS backend streaming 24 kHz mono PCM16."""

    def __init__(
        self,
        model: str = QWEN3_TTS_DEFAULT_MODEL,
        cache_dir: str = "",
        speaker: str = "",
        cache_max_gb: float = DEFAULT_CACHE_MAX_GB,
    ) -> None:
        from tensorrt_edgellm.server.runtime.engine import AudioParams, load_model

        self._audio_params = AudioParams
        self._speaker = speaker
        kw: dict[str, Any] = {
            "model": model,
            "max_batch_size": 1,
            "max_input_len": QWEN3_MAX_INPUT_LEN,
            "max_kv_cache_capacity": QWEN3_MAX_KV_CACHE_CAPACITY,
            "engine_cache_max_size_gb": cache_max_gb,
        }
        if cache_dir:
            kw["cache_dir"] = cache_dir
        self._model = load_model(**kw)

    def stream_pcm_chunks(self, text: str, *, voice: str | None = None):
        params = self._audio_params(
            voice=voice or self._speaker,
            talker_temperature=QWEN3_TALKER_TEMPERATURE,
            talker_top_k=QWEN3_TALKER_TOP_K,
        )
        for clause, pause_ms in split_clauses(text, 180) or [(text, 0)]:
            for delta in self._model.generate_speech_stream(clause, params):
                pcm = getattr(delta, "audio_bytes", b"")
                if pcm:
                    yield bytes(pcm)
            if pause_ms > 0:
                yield bytes(int(TTS_SR * pause_ms / 1000) * 2)


def _cache_max_gb() -> float:
    """Engine cache cap shared with the TRT daemon, from ``TRT_CACHE_MAX_GB``."""
    try:
        return float(os.environ.get("TRT_CACHE_MAX_GB", "").strip() or DEFAULT_CACHE_MAX_GB)
    except ValueError:
        return DEFAULT_CACHE_MAX_GB


def _default_stt_backend(kind: str):
    from cabin.providers.stt_cuda import CudaSTT

    return CudaSTT(kind=kind)


def _default_tts_backend(kind: str):
    if kind == "cuda_phonon":
        return _PhononTtsBackend()
    if kind == "cuda_kokoro":
        return _KokoroTtsBackend()
    if kind == "trt_qwen3":
        return _Qwen3TrtTtsBackend(
            os.environ.get("TRT_TTS_MODEL", "").strip() or QWEN3_TTS_DEFAULT_MODEL,
            cache_dir=os.path.expanduser(os.environ.get("TRT_EDGE_CACHE", "").strip()),
            speaker=os.environ.get("TRT_TTS_SPEAKER", "").strip(),
            cache_max_gb=_cache_max_gb(),
        )
    raise ValueError(f"Unsupported TTS backend: {kind}")


class SpeechRequest(BaseModel):
    model: str = "cuda_phonon"
    input: str
    voice: str | None = None
    response_format: str = "pcm"


def decode_audio_to_pcm16_16k(raw_bytes: bytes) -> bytes:
    """Decode RIFF WAV (any channel count/rate) to 16 kHz mono PCM16, or pass raw PCM16 through."""
    if not raw_bytes:
        return b""
    if raw_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw_bytes), "rb") as w:
            ch = w.getnchannels()
            sw = w.getsampwidth()
            sr = w.getframerate()
            frames = w.readframes(w.getnframes())
        if sw != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if sr != SAMPLE_RATE and arr.size > 0:
            new_len = max(1, round(arr.size * SAMPLE_RATE / sr))
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr)
        return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    even = len(raw_bytes) - (len(raw_bytes) % 2)
    return raw_bytes[:even]


def create_app(
    *,
    default_model: str = "cuda_cohere",
    default_tts_model: str = "cuda_phonon",
    backend_factory: Callable[[str], CudaSTT] | None = None,
    tts_backend_factory: Callable[[str], Any] | None = None,
    tts_only: bool = False,
) -> FastAPI:
    canonical_default = resolve_model_kind(default_model)
    canonical_tts_default = resolve_tts_model_kind(default_tts_model)
    factory = backend_factory or _default_stt_backend
    tts_factory = tts_backend_factory or _default_tts_backend
    backends: dict[str, CudaSTT] = {}
    tts_backends: dict[str, Any] = {}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-cuda-srv")
    tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-cuda-srv")

    def _get_backend(kind: str) -> CudaSTT:
        b = backends.get(kind)
        if b is None:
            b = factory(kind)
            backends[kind] = b
        return b

    def _get_tts_backend(kind: str):
        b = tts_backends.get(kind)
        if b is None:
            b = tts_factory(kind)
            tts_backends[kind] = b
        return b

    async def _transcribe(kind: str, pcm: bytes, language: str = "en") -> str:
        loop = asyncio.get_running_loop()

        queued = time.monotonic()

        def _work() -> str:
            started = time.monotonic()
            backend = _get_backend(kind)
            backend.lang = (language or "en").split("-")[0]
            ready = time.monotonic()
            text = backend.transcribe_sync(pcm)
            log.info("stt_queue_ms=%.1f backend_ms=%.1f decode_ms=%.1f pcm_bytes=%d",
                     (started - queued) * 1000, (ready - started) * 1000,
                     (time.monotonic() - ready) * 1000, len(pcm))
            return text

        return await loop.run_in_executor(pool, _work)

    async def _synth_all(kind: str, text: str, voice: str | None = None) -> bytes:
        loop = asyncio.get_running_loop()

        def _work() -> bytes:
            b = _get_tts_backend(kind)
            return b"".join(b.stream_pcm_chunks(text, voice=voice))

        return await loop.run_in_executor(tts_pool, _work)

    app = FastAPI(title="Nova Thor CUDA STT/TTS Microservice", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.backends = backends
    app.state.tts_backends = tts_backends
    app.state.pool = pool
    app.state.tts_pool = tts_pool

    @app.get("/healthz")
    async def healthz():
        return {
            "ok": True,
            "default_model": canonical_default,
            "loaded_models": sorted(backends.keys()),
            "supported_models": ["cuda_cohere", "cuda_nemotron"],
            "tts_default_model": canonical_tts_default,
            "loaded_tts_models": sorted(tts_backends.keys()),
            "supported_tts_models": ["cuda_phonon", "cuda_kokoro", "trt_qwen3"],
            "tts_only": tts_only,
            "ort_providers": _ort_providers(),
        }

    async def transcriptions(
        file: UploadFile = File(...),  # noqa: B008
        model: str = Form(canonical_default),
        language: str = Form("en"),
        response_format: str = Form("json"),
    ):
        if tts_only:
            raise HTTPException(status_code=503, detail="STT disabled (--tts-only)")
        try:
            kind = resolve_model_kind(model, canonical_default)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

        raw = await file.read()
        try:
            pcm = decode_audio_to_pcm16_16k(raw)
        except (wave.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid audio: {exc}") from None

        text = await _transcribe(kind, pcm, language=language)
        if (response_format or "json").strip().lower() == "text":
            return PlainTextResponse(text)
        return JSONResponse({"text": text, "model": kind})

    async def transcriptions_disabled(request: Request):
        _ = request
        return JSONResponse({"detail": "STT disabled (--tts-only)"}, status_code=503)

    if tts_only:
        app.post("/v1/audio/transcriptions")(transcriptions_disabled)
    else:
        app.post("/v1/audio/transcriptions")(transcriptions)

    @app.websocket("/ws/stt")
    async def ws_stt(ws: WebSocket):
        await ws.accept()
        if tts_only:
            await ws.send_json({"type": "error", "detail": "STT disabled (--tts-only)"})
            await ws.close(code=1013)
            return
        kind = canonical_default
        language = "en"
        pcm_buf = bytearray()
        stabilizer = PrefixStabilizer()
        last_partial_bytes = 0
        min_partial_step = int(0.4 * BYTES_PER_S)
        partial_task: asyncio.Task[str | None] | None = None
        partial_key = None

        async def _emit_partial(snapshot: bytes, active_kind: str, active_lang: str) -> str | None:
            try:
                raw_partial = await _transcribe(active_kind, snapshot, language=active_lang)
                stable = stabilizer.update(raw_partial)
                if stable:
                    await ws.send_json({"type": "partial", "text": stable, "model": active_kind})
                return raw_partial
            except asyncio.CancelledError:
                raise
            except Exception:
                log.debug("ws_stt partial failed", exc_info=True)

        async def _cancel_partial() -> None:
            nonlocal partial_task
            if partial_task is not None and not partial_task.done():
                partial_task.cancel()
                try:
                    await partial_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.debug("ws_stt partial cleanup ignored", exc_info=True)
            partial_task = None

        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    chunk = msg["bytes"]
                    if chunk:
                        pcm_buf.extend(chunk)
                        if (
                            len(pcm_buf) - last_partial_bytes >= min_partial_step
                            and (partial_task is None or partial_task.done())
                        ):
                            last_partial_bytes = len(pcm_buf)
                            partial_key = (last_partial_bytes, kind, language)
                            partial_task = asyncio.create_task(_emit_partial(bytes(pcm_buf), kind, language))
                elif msg.get("text") is not None:
                    cmd: dict[str, Any] = json.loads(msg["text"])
                    op = cmd.get("type")
                    if op == "config":
                        kind = resolve_model_kind(cmd.get("model"), kind)
                        language = str(cmd.get("language") or language)
                        await ws.send_json({"type": "configured", "model": kind, "language": language})
                    elif op == "reset":
                        await _cancel_partial()
                        pcm_buf.clear()
                        stabilizer = PrefixStabilizer()
                        last_partial_bytes = 0
                        await ws.send_json({"type": "reset_ok"})
                    elif op == "finish":
                        t0 = time.monotonic()
                        # PCM is append-only until reset. Only reuse the full raw
                        # decode when every byte and the model/language match.
                        text = None
                        if partial_task is not None and partial_key == (len(pcm_buf), kind, language):
                            text = await partial_task
                        await _cancel_partial()
                        reused = text is not None
                        if not reused:
                            text = await _transcribe(kind, bytes(pcm_buf), language=language)
                        audio_s = round(len(pcm_buf) / BYTES_PER_S, 3)
                        lat_ms = round((time.monotonic() - t0) * 1000.0, 2)
                        pcm_buf.clear()
                        stabilizer = PrefixStabilizer()
                        last_partial_bytes = 0
                        await ws.send_json({
                            "type": "final",
                            "text": text,
                            "audio_s": audio_s,
                            "latency_ms": lat_ms,
                            "full_decode_reused": reused,
                            "model": kind,
                        })
        except WebSocketDisconnect:
            pass
        except ValueError as exc:
            await ws.send_json({"type": "error", "detail": str(exc)})
            await ws.close(code=1008)
        finally:
            await _cancel_partial()

    @app.post("/v1/audio/speech")
    async def audio_speech(req: SpeechRequest):
        try:
            kind = resolve_tts_model_kind(req.model, canonical_tts_default)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        text = (req.input or "").strip()
        if not text:
            return Response(content=b"", media_type="audio/pcm")
        try:
            pcm = await _synth_all(kind, text, voice=req.voice)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"TTS unavailable: {exc}") from None
        return Response(content=pcm, media_type="audio/pcm", headers={"X-Sample-Rate": str(TTS_SR)})

    @app.websocket("/ws/tts")
    async def ws_tts(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") is None:
                    continue
                req = json.loads(msg["text"])
                text = str(req.get("text") or "").strip()
                voice = req.get("voice")
                kind = resolve_tts_model_kind(req.get("model"), canonical_tts_default)
                if not text:
                    await ws.send_json({"type": "done", "duration_ms": 0.0, "model": kind})
                    continue

                t0 = time.monotonic()
                await ws.send_json({"type": "meta", "sample_rate": TTS_SR, "channels": 1, "model": kind})
                loop = asyncio.get_running_loop()
                q: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

                def _produce(
                    p_kind: str,
                    p_text: str,
                    p_voice: str | None,
                    p_loop: asyncio.AbstractEventLoop,
                    p_q: asyncio.Queue[bytes | Exception | None],
                ) -> None:
                    try:
                        b = _get_tts_backend(p_kind)
                        for pcm in b.stream_pcm_chunks(p_text, voice=p_voice):
                            if pcm:
                                p_loop.call_soon_threadsafe(p_q.put_nowait, pcm)
                        p_loop.call_soon_threadsafe(p_q.put_nowait, None)
                    except Exception as exc:  # noqa: BLE001
                        p_loop.call_soon_threadsafe(p_q.put_nowait, exc)

                fut = loop.run_in_executor(tts_pool, _produce, kind, text, voice, loop, q)
                total_bytes = 0
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        await ws.send_json({"type": "error", "detail": str(item)})
                        break
                    total_bytes += len(item)
                    await ws.send_bytes(item)
                await fut
                dur_ms = round((total_bytes / 2 / TTS_SR) * 1000.0, 1)
                lat_ms = round((time.monotonic() - t0) * 1000.0, 1)
                await ws.send_json({"type": "done", "duration_ms": dur_ms, "latency_ms": lat_ms, "model": kind})
        except WebSocketDisconnect:
            pass
        except ValueError as exc:
            await ws.send_json({"type": "error", "detail": str(exc)})
            await ws.close(code=1008)

    return app


def _warn_if_no_ws_library() -> None:
    import importlib.util

    for name in ("websockets", "wsproto"):
        try:
            if importlib.util.find_spec(name) is not None:
                return
        except (ImportError, ValueError):
            continue
    log.warning(
        "neither websockets nor wsproto is importable: /ws/tts is refused and clients fall back to "
        "non-streaming POST /v1/audio/speech; install websockets in this environment for streaming TTS"
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Thor CUDA STT Microservice (cuda_cohere | cuda_nemotron)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--default-model", default="cuda_cohere")
    ap.add_argument("--default-tts-model", default="cuda_phonon")
    ap.add_argument("--tts-only", action="store_true", help="Serve TTS only; never construct an STT backend")
    ap.add_argument("--preload", action="store_true", help="Warm the default model on startup")
    ap.add_argument("--preload-tts", action="store_true", help="Warm the default TTS model on startup")
    args = ap.parse_args(argv)

    app = create_app(
        default_model=args.default_model, default_tts_model=args.default_tts_model, tts_only=args.tts_only,
    )
    if args.tts_only:
        _warn_if_no_ws_library()
    if args.preload and not args.tts_only:
        kind = resolve_model_kind(args.default_model)
        backend = _default_stt_backend(kind)
        backend.warm()
        backend.transcribe_sync(bytes(BYTES_PER_S))
        app.state.backends[kind] = backend
    if args.preload_tts:
        tkind = resolve_tts_model_kind(args.default_tts_model)
        synth = _default_tts_backend(tkind)
        for _ in synth.stream_pcm_chunks("Ready.", voice=None):
            pass
        app.state.tts_backends[tkind] = synth

    uvicorn.run(app, host=args.host, port=args.port, access_log=False, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
