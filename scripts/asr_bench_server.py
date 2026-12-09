"""Live Pipecat WebSocket ASR Benchmark Server & REST API (127.0.0.1:8765).

Pipeline per session:
    Browser AudioWorklet (16 kHz mono PCM16, 20 ms frames over /ws/asr)
      -> EngineAudioSource
      -> SessionInput
      -> FrontendVADProcessor (Silero ONNX or ai-coustics VAD)
      -> SmartTurnObserverProcessor (Smart Turn v3.2 probability)
      -> [optional] AICEnhanceProcessor (Quail Voice Focus quail-vf-2.3-s-16khz)
      -> BenchmarkSTTService (selected CUDA / ONNX / GGUF / Ollama ASR backend)
      -> BenchmarkSinkProcessor (metrics -> benchmarks/asr/*.jsonl + WebSocket)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import logging
import os
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.config import Settings
from cabin.pipeline.enhance import DEFAULT_ENHANCE_MODEL_ID, AICEnhanceProcessor
from cabin.pipeline.frontend import aic_config_summary, build_vad_analyzer
from cabin.pipeline.listener import EngineAudioSource
from cabin.server.session import SessionInput
from scripts.asr_backends import BaseASRBackend, list_specs, make_backend
from scripts.asr_metrics import (
    REFERENCE_SENTENCES,
    JsonlRecorder,
    compute_cer,
    compute_wer,
    sample_gpu_telemetry,
)

log = logging.getLogger("asr.bench.server")

SAMPLE_RATE = 16000
PREROLL_BYTES = int(0.5 * SAMPLE_RATE) * 2
UI_HTML_PATH = Path(__file__).with_name("asr_bench_ui.html")


class SmartTurnObserverProcessor(FrameProcessor):
    """Scores speech utterances with DriveOS Smart Turn v3.2 (``smart-turn-v3.2-cpu.onnx``)."""

    def __init__(self, on_smart_turn=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._on_smart_turn = on_smart_turn
        self._speaking = False
        self._samples: list[np.ndarray] = []
        self._analyzer = None
        self._last_p: float | None = None
        self._load_analyzer()

    def _load_analyzer(self) -> None:
        try:
            from driveos.voice.smart_turn import SmartTurnAnalyzer

            from cabin.providers.turn import _paths

            _, smart_path = _paths()
            if Path(smart_path).is_file():
                self._analyzer = SmartTurnAnalyzer(smart_path)
                self._analyzer.probability(np.zeros(4000, dtype=np.float32))
        except Exception as exc:  # noqa: BLE001
            log.debug("SmartTurnObserver unavailable: %s", exc)
            self._analyzer = None

    @property
    def last_probability(self) -> float | None:
        return self._last_p

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._speaking = True
            self._samples.clear()
            self._last_p = None
        elif isinstance(frame, InputAudioRawFrame) and self._speaking:
            arr = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0
            self._samples.append(arr)
            # Keep last 8s max (Smart Turn window)
            if sum(len(s) for s in self._samples) > SAMPLE_RATE * 9:
                self._samples = self._samples[-100:]
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._speaking = False
            if self._analyzer is not None and self._samples:
                buf = np.concatenate(self._samples)[-SAMPLE_RATE * 8 :]
                try:
                    p = float(await asyncio.to_thread(self._analyzer.probability, buf))
                    self._last_p = round(p, 4)
                    frame.smart_turn_p = self._last_p  # type: ignore[attr-defined]
                    if self._on_smart_turn is not None:
                        await self._on_smart_turn(self._last_p)
                except Exception as exc:  # noqa: BLE001
                    log.debug("smart-turn scoring skipped: %s", exc)
            self._samples.clear()
        await self.push_frame(frame, direction)


class BenchmarkSTTService(STTService):
    """Pipecat ``STTService`` wrapping any ``BaseASRBackend`` for live & WAV benchmarking."""

    def __init__(self, backend: BaseASRBackend, *, clock=time.monotonic, **kwargs) -> None:
        super().__init__(settings=STTSettings(model=backend.spec.id, language="en"), **kwargs)
        self._backend = backend
        self._clock = clock
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-bench")
        self._rolling = bytearray()
        self._active = False
        self._speech_start_at: float | None = None
        self._first_partial_at: float | None = None
        self._speech_bytes = 0
        self._smart_turn_p: float | None = None

    async def cleanup(self) -> None:
        await super().cleanup()
        self._pool.shutdown(wait=False)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await super().process_frame(frame, direction)
            self._active = True
            self._speech_start_at = self._clock()
            self._first_partial_at = None
            self._speech_bytes = 0
            self._smart_turn_p = None
            loop = asyncio.get_running_loop()
            preroll = bytes(self._rolling)

            def _begin():
                self._backend.start_stream()
                if preroll:
                    self._backend.feed_pcm16(preroll)

            await loop.run_in_executor(self._pool, _begin)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputAudioRawFrame):
            await super().process_frame(frame, direction)
            self._rolling.extend(frame.audio)
            if len(self._rolling) > PREROLL_BYTES:
                del self._rolling[: len(self._rolling) - PREROLL_BYTES]
            if self._active:
                self._speech_bytes += len(frame.audio)
                loop = asyncio.get_running_loop()
                partial = await loop.run_in_executor(self._pool, self._backend.feed_pcm16, frame.audio)
                if partial:
                    if self._first_partial_at is None:
                        self._first_partial_at = self._clock()
                    pf = InterimTranscriptionFrame(
                        text=partial,
                        user_id="bench",
                        timestamp=time_now_iso8601(),
                    )
                    if self._speech_start_at is not None:
                        pf.first_partial_ms = round((self._first_partial_at - self._speech_start_at) * 1000.0, 1)  # type: ignore[attr-defined]
                    await self.push_frame(pf, direction)
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            await super().process_frame(frame, direction)
            self._active = False
            stop_at = getattr(frame, "vad_stopped_at", None) or self._clock()
            smart_p = getattr(frame, "smart_turn_p", None)
            if smart_p is not None:
                self._smart_turn_p = smart_p
            loop = asyncio.get_running_loop()
            try:
                text = await loop.run_in_executor(self._pool, self._backend.finish_stream)
            except Exception:
                text = ""
                log.exception("ASR backend failed")
            done_at = self._clock()
            audio_s = round((self._speech_bytes / 2.0) / SAMPLE_RATE, 3)
            final_ms = round(max(0.0, (done_at - stop_at) * 1000.0), 1)
            start_at = self._speech_start_at or stop_at
            e2e_ms = round(max(0.0, (done_at - start_at) * 1000.0), 1)
            first_partial_ms = (
                round(max(0.0, (self._first_partial_at - start_at) * 1000.0), 1)
                if self._first_partial_at is not None
                else None
            )
            tf = TranscriptionFrame(text=text, user_id="bench", timestamp=time_now_iso8601())
            tf.bench_metrics = {  # type: ignore[attr-defined]
                "audio_s": audio_s,
                "first_partial_ms": first_partial_ms,
                "final_latency_ms": final_ms,
                "e2e_turn_ms": e2e_ms,
                "rtfx": round(audio_s / max(final_ms / 1000.0, 1e-6), 2) if audio_s > 0 else 0.0,
                "smart_turn_p": self._smart_turn_p,
            }
            await self.push_frame(frame, direction)
            await self.push_frame(tf, direction)
            return

        if isinstance(frame, (EndFrame, CancelFrame)):
            self._active = False
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def run_stt(self, audio: bytes):
        yield None


class BenchmarkSinkProcessor(FrameProcessor):
    """Collects VAD, partial, and final turn metrics from the Pipecat pipeline."""

    def __init__(self, on_event, **kwargs) -> None:
        super().__init__(**kwargs)
        self._on_event = on_event

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self._on_event({"type": "vad", "speaking": True})
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._on_event({
                "type": "vad",
                "speaking": False,
                "smart_turn_p": getattr(frame, "smart_turn_p", None),
            })
        elif isinstance(frame, InterimTranscriptionFrame):
            await self._on_event({
                "type": "partial",
                "text": frame.text,
                "first_partial_ms": getattr(frame, "first_partial_ms", None),
            })
        elif isinstance(frame, TranscriptionFrame):
            await self._on_event({
                "type": "final",
                "text": frame.text,
                "metrics": getattr(frame, "bench_metrics", {}),
            })
        await self.push_frame(frame, direction)


def build_turn_settings(base: Settings, *, aic_enabled: bool, enhance_model: str = DEFAULT_ENHANCE_MODEL_ID) -> Settings:
    """Build a ``Settings`` copy with ``ai-coustics`` enabled or disabled."""
    raw = dict(base.raw)
    if aic_enabled:
        raw["VAD_ENGINE"] = "aic"
        raw["VAD_ENHANCE"] = "on"
        raw["AIC_ENHANCE_MODEL"] = enhance_model or DEFAULT_ENHANCE_MODEL_ID
    else:
        raw["VAD_ENGINE"] = "silero"
        raw["VAD_ENHANCE"] = "off"
        raw["AIC_ENHANCE_MODEL"] = "off"
    raw["AIC_TYTO_ENABLED"] = "false"
    return Settings(raw)


class BenchmarkPipelineSession:
    """Owns one live Pipecat pipeline (source -> VAD -> SmartTurn -> AIC -> ASR -> sink)."""

    def __init__(
        self,
        *,
        base_settings: Settings,
        recorder: JsonlRecorder,
        emit_event,
        model_id: str = "mock",
        aic_enabled: bool = False,
        reference_text: str = "",
    ) -> None:
        self.base_settings = base_settings
        self.recorder = recorder
        self._emit = emit_event
        self.model_id = model_id
        self.aic_enabled = aic_enabled
        self.reference_text = reference_text
        self._source_name = "mic"
        self._turn_seq = 0
        self._backend: BaseASRBackend | None = None
        self._source: EngineAudioSource | None = None
        self._worker: PipelineWorker | None = None
        self._runner: WorkerRunner | None = None
        self._run_task: asyncio.Task | None = None
        self._turn_done_event: asyncio.Event | None = None
        self._last_turn_record: dict[str, Any] | None = None
        self._lock = asyncio.Lock()

    def current_config(self) -> dict[str, Any]:
        cfg = build_turn_settings(self.base_settings, aic_enabled=self.aic_enabled)
        aic = aic_config_summary(cfg)
        return {
            "model_id": self.model_id,
            "aic_requested": self.aic_enabled,
            **aic,
            "reference_text": self.reference_text,
            "telemetry": sample_gpu_telemetry(),
        }

    async def start(self) -> None:
        async with self._lock:
            await self._start_locked()

    async def _start_locked(self) -> None:
        await self._stop_pipeline_locked()
        await self._emit({"type": "status", "state": "loading", **self.current_config()})
        if self._backend is None or self._backend.spec.id != self.model_id:
            if self._backend is not None:
                await asyncio.to_thread(self._backend.unload)
            ollama_url = self.base_settings.ollama_base_url() if hasattr(self.base_settings, "ollama_base_url") else "http://127.0.0.1:11434"
            self._backend = make_backend(self.model_id, ollama_base_url=ollama_url)
            await asyncio.to_thread(self._backend.load)

        cfg = build_turn_settings(self.base_settings, aic_enabled=self.aic_enabled)
        aic_info = aic_config_summary(cfg)
        # Gracefully fall back to Silero when ai-coustics is toggled ON without AIC_SDK_LICENSE
        if aic_info["vad_engine"] == "aic" and not aic_info["aic_license_present"]:
            cfg = build_turn_settings(self.base_settings, aic_enabled=False)

        vad = build_vad_analyzer(cfg)
        from cabin.pipeline.vad import FrontendVADProcessor

        vad_proc = FrontendVADProcessor(vad_analyzer=vad)
        smart_proc = SmartTurnObserverProcessor(on_smart_turn=self._on_smart_turn)
        stages: list[FrameProcessor] = [
            EngineAudioSource(),
            SessionInput(),
            vad_proc,
            smart_proc,
        ]
        if aic_info["aic_enhance_active"]:
            stages.append(
                AICEnhanceProcessor(
                    license_key=cfg.get("AIC_SDK_LICENSE"),
                    model_id=str(aic_info["aic_enhance_model"]),
                    model_download_dir=Path(cfg.get("AIC_MODEL_DIR") or Path.home() / ".cache" / "CabinAssistant" / "aic-models"),
                    enhancement_level=1.0,
                )
            )
        stt = BenchmarkSTTService(self._backend)
        sink = BenchmarkSinkProcessor(self._on_pipeline_event)
        stages.extend([stt, sink])

        self._source = stages[0]  # type: ignore[assignment]
        pipeline = Pipeline(stages)
        self._worker = PipelineWorker(
            pipeline,
            params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE, enable_metrics=False),
            cancel_on_idle_timeout=False,
        )
        started = asyncio.Event()

        @self._worker.event_handler("on_pipeline_started")
        async def _on_started(_w, _f):
            started.set()

        self._runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        await self._runner.add_workers(self._worker)
        self._run_task = asyncio.create_task(self._runner.run())
        await asyncio.wait_for(started.wait(), timeout=20.0)
        await self._emit({"type": "status", "state": "ready", **self.current_config()})

    async def _stop_pipeline_locked(self) -> None:
        task, self._run_task = self._run_task, None
        worker, self._worker = self._worker, None
        source, self._source = self._source, None
        if task is None:
            return
        try:
            if source is not None:
                await asyncio.wait_for(source.drain(), 0.5)
            if worker is not None:
                await asyncio.wait_for(worker.stop_when_done(), 2.0)
            await asyncio.wait_for(task, 3.0)
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            task.cancel()
            if worker is not None:
                try:
                    await worker.cancel()
                except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                    log.debug("worker cancel ignored: %s", exc)

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_pipeline_locked()
            if self._backend is not None:
                await asyncio.to_thread(self._backend.unload)
                self._backend = None

    async def configure(self, *, model_id: str | None = None, aic_enabled: bool | None = None, reference_text: str | None = None) -> None:
        rebuild = False
        if model_id is not None and model_id != self.model_id:
            self.model_id = model_id
            rebuild = True
        if aic_enabled is not None and aic_enabled != self.aic_enabled:
            self.aic_enabled = aic_enabled
            rebuild = True
        if reference_text is not None:
            self.reference_text = reference_text
        if rebuild or self._worker is None:
            await self.start()
        else:
            await self._emit({"type": "status", "state": "ready", **self.current_config()})

    def push_pcm16(self, pcm: bytes) -> None:
        if self._source is not None and pcm:
            self._source.push_pcm(pcm)

    async def force_stop_turn(self) -> None:
        if self._worker is not None:
            await self._worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.0))

    async def run_pcm16_clip(self, pcm: bytes, *, source_name: str = "wav", timeout_s: float = 120.0) -> dict[str, Any] | None:
        """Stream a 16 kHz mono PCM16 clip in 20 ms chunks through the full Pipecat pipeline."""
        if self._worker is None:
            await self.start()
        self._source_name = source_name
        self._turn_done_event = asyncio.Event()
        self._last_turn_record = None
        chunk_bytes = 640  # 20 ms @ 16 kHz mono PCM16
        # Feed 160 ms leading silence, speech audio, then 900 ms trailing silence to trigger VAD stop cleanly
        silence_lead = b"\x00" * (160 * 32)
        silence_tail = b"\x00" * (950 * 32)
        stream_bytes = silence_lead + pcm + silence_tail
        for i in range(0, len(stream_bytes), chunk_bytes):
            self.push_pcm16(stream_bytes[i : i + chunk_bytes])
            await asyncio.sleep(0.004)
        try:
            await asyncio.wait_for(self._turn_done_event.wait(), timeout=timeout_s)
            if self._source is not None:
                await asyncio.wait_for(self._source.drain(), timeout=2.0)
            await asyncio.sleep(0.15)
        except TimeoutError:
            await self.force_stop_turn()
            try:
                await asyncio.wait_for(self._turn_done_event.wait(), timeout=15.0)
            except TimeoutError:
                pass
        finally:
            self._source_name = "mic"
        return self._last_turn_record

    async def _on_smart_turn(self, p: float) -> None:
        await self._emit({"type": "smart_turn", "probability": p})

    async def _on_pipeline_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind != "final":
            await self._emit(ev)
            return
        self._turn_seq += 1
        transcript = str(ev.get("text") or "").strip()
        metrics = dict(ev.get("metrics") or {})
        cfg = build_turn_settings(self.base_settings, aic_enabled=self.aic_enabled)
        aic = aic_config_summary(cfg)
        telem = sample_gpu_telemetry()
        ref = self.reference_text.strip()
        rec = self.recorder.append({
            "turn_id": self._turn_seq,
            "source": self._source_name,
            "model_id": self.model_id,
            "runtime": self._backend.spec.runtime if self._backend else "",
            "aic_enabled": bool(aic["aic_enabled"]),
            "vad_engine": aic["vad_engine"] if aic["aic_license_present"] else "silero",
            "aic_enhance_model": aic["aic_enhance_model"] if aic["aic_enhance_active"] else "off",
            "smart_turn_p": metrics.get("smart_turn_p"),
            "audio_s": metrics.get("audio_s"),
            "first_partial_ms": metrics.get("first_partial_ms"),
            "final_latency_ms": metrics.get("final_latency_ms"),
            "e2e_turn_ms": metrics.get("e2e_turn_ms"),
            "rtfx": metrics.get("rtfx"),
            "wer": compute_wer(ref, transcript) if ref else None,
            "cer": compute_cer(ref, transcript) if ref else None,
            "gpu_mem_mb": telem["gpu_mem_mb"],
            "gpu_util_pct": telem["gpu_util_pct"],
            "ram_avail_gb": telem["ram_avail_gb"],
            "reference": ref,
            "transcript": transcript,
            "error": "",
        })
        self._last_turn_record = rec
        if self._turn_done_event is not None:
            self._turn_done_event.set()
        await self._emit({"type": "turn", "record": rec, "summary": self.recorder.summary()})


def decode_wav_to_pcm16_16k(raw_bytes: bytes) -> bytes:
    """Decode WAV bytes (any channel count / rate) into 16 kHz mono PCM16."""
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
    if sr != SAMPLE_RATE and len(arr) > 0:
        new_len = max(1, round(len(arr) * SAMPLE_RATE / sr))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def create_app(*, base_settings: Settings | None = None, recorder: JsonlRecorder | None = None, default_model: str = "nemotron-streaming-0.6b") -> FastAPI:
    settings = base_settings or Settings.load()
    rec = recorder or JsonlRecorder()
    app = FastAPI(title="Nova Thor ASR Benchmark")
    app.state.settings = settings
    app.state.recorder = rec
    app.state.default_model = default_model

    @app.get("/", response_class=HTMLResponse)
    async def index():
        if UI_HTML_PATH.is_file():
            return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>ASR Benchmark UI missing</h1>", status_code=404)

    @app.get("/api/models")
    async def api_models():
        return JSONResponse({"models": list_specs(include_mock=True), "default_model": app.state.default_model})

    @app.get("/api/references")
    async def api_references():
        return JSONResponse({"references": REFERENCE_SENTENCES})

    @app.get("/api/results")
    async def api_results():
        return JSONResponse({
            "session_file": str(rec.path),
            "turns": rec.records,
            "summary": rec.summary(),
            "aic": aic_config_summary(settings),
            "telemetry": sample_gpu_telemetry(),
        })

    @app.get("/api/export.json")
    async def api_export_json():
        return PlainTextResponse(
            rec.to_json(),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="asr_benchmark.json"'},
        )

    @app.get("/api/export.csv")
    async def api_export_csv():
        return PlainTextResponse(
            rec.to_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="asr_benchmark.csv"'},
        )

    @app.post("/api/wav")
    async def api_wav(
        file: UploadFile = File(...),  # noqa: B008
        model_id: str = Form("mock"),
        aic_enabled: bool = Form(False),
        reference_text: str = Form(""),
    ):
        raw = await file.read()
        pcm = decode_wav_to_pcm16_16k(raw)
        events: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        sess = BenchmarkPipelineSession(
            base_settings=settings,
            recorder=rec,
            emit_event=_emit,
            model_id=model_id,
            aic_enabled=aic_enabled,
            reference_text=reference_text,
        )
        try:
            await sess.start()
            record = await sess.run_pcm16_clip(pcm, source_name=file.filename or "wav")
        finally:
            await sess.stop()
        return JSONResponse({"record": record, "summary": rec.summary()})

    @app.websocket("/ws/asr")
    async def ws_asr(ws: WebSocket):
        await ws.accept()
        send_lock = asyncio.Lock()

        async def emit(ev: dict[str, Any]) -> None:
            async with send_lock:
                try:
                    await ws.send_json(ev)
                except Exception as exc:  # noqa: BLE001
                    log.debug("smart-turn scoring skipped: %s", exc)

        sess = BenchmarkPipelineSession(
            base_settings=settings,
            recorder=rec,
            emit_event=emit,
            model_id=app.state.default_model,
            aic_enabled=bool(settings.get("AIC_SDK_LICENSE")),
            reference_text=REFERENCE_SENTENCES[0]["text"],
        )
        await emit({
            "type": "hello",
            "models": list_specs(include_mock=True),
            "references": REFERENCE_SENTENCES,
            "turns": rec.records,
            "summary": rec.summary(),
            **sess.current_config(),
        })
        try:
            await sess.start()
            rx_frames = 0
            last_meter_ts = 0.0
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = msg["bytes"]
                    if pcm:
                        rx_frames += 1
                        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
                        if rx_frames == 1:
                            log.info("WS audio capture active (%d bytes/frame, rms=%.4f)", len(pcm), rms)
                        sess.push_pcm16(pcm)
                        now = time.monotonic()
                        if now - last_meter_ts >= 0.08:
                            last_meter_ts = now
                            await emit({"type": "meter", "rms": round(min(1.0, rms * 4.0), 3)})
                elif msg.get("text") is not None:
                    import json

                    cmd = json.loads(msg["text"])
                    op = cmd.get("type")
                    if op == "configure":
                        await sess.configure(
                            model_id=cmd.get("model_id"),
                            aic_enabled=cmd.get("aic_enabled"),
                            reference_text=cmd.get("reference_text"),
                        )
                    elif op == "stop_turn":
                        await sess.force_stop_turn()
                    elif op == "clear_results":
                        rec.clear()
                        await emit({"type": "cleared"})
                    elif op == "replay_wav" and cmd.get("wav_b64"):
                        pcm = decode_wav_to_pcm16_16k(base64.b64decode(cmd["wav_b64"]))
                        await sess.run_pcm16_clip(pcm, source_name=cmd.get("filename") or "wav")
                    elif op == "telemetry":
                        await emit({"type": "telemetry", "telemetry": sample_gpu_telemetry()})
        except WebSocketDisconnect:
            pass
        finally:
            await sess.stop()

    return app


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Live Pipecat WebSocket ASR Benchmark WebUI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--default-model", default="nemotron-streaming-0.6b")
    args = ap.parse_args(argv)
    os.environ.setdefault("NOVA_AUDIO_MUTE", "1")
    app = create_app(default_model=args.default_model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
