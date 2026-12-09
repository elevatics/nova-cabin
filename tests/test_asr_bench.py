"""Unit tests for CUDA ASR benchmark metrics, Pipecat pipeline runner, REST/WS server, and CLI."""
from __future__ import annotations

import asyncio
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.config import Settings, load_dotenv
from scripts.asr_backends import ASR_SPECS, make_backend
from scripts.asr_bench_server import (
    BenchmarkPipelineSession,
    build_turn_settings,
    create_app,
    decode_wav_to_pcm16_16k,
)
from scripts.asr_metrics import (
    JsonlRecorder,
    compute_cer,
    compute_wer,
    normalize_text,
    summarize_records,
)


def _wav_bytes(samples: np.ndarray, sr: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


class _EnergyTestVAD(VADAnalyzer):
    """Deterministic fast VAD for offline Pipecat pipeline tests."""

    def __init__(self) -> None:
        super().__init__(
            sample_rate=16000,
            params=VADParams(confidence=0.5, start_secs=0.04, stop_secs=0.12, min_volume=0.0),
        )

    def num_frames_required(self) -> int:
        return 320

    def voice_confidence(self, buffer: bytes) -> float:
        arr = np.frombuffer(buffer, dtype=np.int16)
        return 1.0 if (arr.size and np.abs(arr).max() > 1000) else 0.0


def test_wer_cer_and_normalization():
    assert normalize_text("Hello, World! 101.") == "hello world 101"
    assert compute_wer("Navigate to Palo Alto.", "navigate to palo alto") == 0.0
    assert compute_cer("hello", "hello") == 0.0
    assert compute_wer("one two three four", "one two five four") == 0.25
    assert compute_wer("", "anything") is None
    assert compute_cer("", "anything") is None


def test_recorder_jsonl_summary_and_exports(tmp_path):
    p = tmp_path / "bench.jsonl"
    rec = JsonlRecorder(p)
    rec.append({
        "turn_id": 1,
        "source": "mic",
        "model_id": "nemotron-streaming-0.6b",
        "runtime": "transformers-cuda",
        "aic_enabled": False,
        "audio_s": 2.0,
        "first_partial_ms": 180.0,
        "final_latency_ms": 95.0,
        "e2e_turn_ms": 2095.0,
        "rtfx": 21.05,
        "wer": 0.0,
        "cer": 0.0,
        "gpu_mem_mb": 1400.0,
        "transcript": "hello world",
    })
    rec.append({
        "turn_id": 2,
        "source": "mic",
        "model_id": "nemotron-streaming-0.6b",
        "runtime": "transformers-cuda",
        "aic_enabled": True,
        "audio_s": 2.0,
        "first_partial_ms": 200.0,
        "final_latency_ms": 100.0,
        "e2e_turn_ms": 2100.0,
        "rtfx": 20.0,
        "wer": 0.05,
        "cer": 0.02,
        "gpu_mem_mb": 1420.0,
        "transcript": "hello world",
    })
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["model_id"] == "nemotron-streaming-0.6b"
    summary = summarize_records(rec.records)
    assert len(summary) == 2
    assert "nemotron-streaming-0.6b" in rec.to_csv()
    parsed = json.loads(rec.to_json())
    assert len(parsed["turns"]) == 2 and len(parsed["summary"]) == 2


def test_decode_wav_resamples_stereo_48k_to_mono_16k():
    t = np.linspace(0, 0.25, 12000, endpoint=False)
    mono = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)
    stereo = np.stack([mono, mono], axis=1).reshape(-1)
    pcm16 = decode_wav_to_pcm16_16k(_wav_bytes(stereo, sr=48000, channels=2))
    out_samples = len(pcm16) // 2
    assert 3900 <= out_samples <= 4100


def test_asr_specs_and_build_turn_settings():
    for expected in (
        "nemotron-streaming-0.6b",
        "parakeet-tdt-0.6b-v3",
        "parakeet-tdt-0.6b-v2",
        "cohere-transcribe-2.0-nano",
        "cohere-transcribe-2.0",
        "qwen3-asr-0.6b",
        "qwen3-asr-1.7b",
        "lfm3-audio-2b",
    ):
        assert expected in ASR_SPECS
    assert make_backend("mock").spec.id == "mock"

    on = build_turn_settings(Settings({"AIC_SDK_LICENSE": "lic"}), aic_enabled=True)
    assert on.get("VAD_ENGINE") == "aic" and on.get("AIC_ENHANCE_MODEL") == "quail-vf-2.3-s-16khz"
    off = build_turn_settings(Settings({"AIC_SDK_LICENSE": "lic"}), aic_enabled=False)
    assert off.get("VAD_ENGINE") == "silero" and off.get("AIC_ENHANCE_MODEL") == "off"


def test_pipecat_benchmark_session_end_to_end_with_mock(monkeypatch, tmp_path):
    monkeypatch.setattr("scripts.asr_bench_server.build_vad_analyzer", lambda _cfg: _EnergyTestVAD())
    recorder = JsonlRecorder(tmp_path / "e2e.jsonl")
    events: list[dict] = []

    async def emit(ev):
        events.append(ev)

    sess = BenchmarkPipelineSession(
        base_settings=Settings({}),
        recorder=recorder,
        emit_event=emit,
        model_id="mock",
        aic_enabled=False,
        reference_text="navigate to the nearest supercharger",
    )

    # 0.5s 440Hz speech burst
    t = np.linspace(0, 0.5, 8000, endpoint=False)
    speech = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16).tobytes()

    async def go():
        await sess.start()
        try:
            rec = await sess.run_pcm16_clip(speech, source_name="test_clip", timeout_s=15.0)
        finally:
            await sess.stop()
        return rec

    rec = asyncio.run(go())
    assert rec is not None
    assert rec["transcript"] == "navigate to the nearest supercharger"
    assert rec["wer"] == 0.0
    assert rec["cer"] == 0.0
    assert rec["audio_s"] >= 0.35
    assert rec["final_latency_ms"] >= 0.0
    assert any(ev.get("type") == "partial" for ev in events)
    assert any(ev.get("type") == "turn" for ev in events)


def test_server_rest_and_websocket_routes(monkeypatch, tmp_path):
    monkeypatch.setattr("scripts.asr_bench_server.build_vad_analyzer", lambda _cfg: _EnergyTestVAD())
    recorder = JsonlRecorder(tmp_path / "web.jsonl")
    app = create_app(base_settings=Settings({}), recorder=recorder, default_model="mock")
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert "Nova Cabin" in client.get("/").text
    models = client.get("/api/models").json()["models"]
    assert any(m["id"] == "cohere-transcribe-2.0-nano" for m in models)
    assert len(client.get("/api/references").json()["references"]) >= 5
    assert client.get("/api/export.csv").status_code == 200
    assert client.get("/api/export.json").status_code == 200

    with client.websocket_connect("/ws/asr") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["model_id"] == "mock"
        # Wait for status ready
        seen_ready = False
        for _ in range(5):
            msg = ws.receive_json()
            if msg.get("type") == "status" and msg.get("state") == "ready":
                seen_ready = True
                break
        assert seen_ready
        ws.send_json({"type": "configure", "model_id": "mock", "aic_enabled": False, "reference_text": "test"})
        ws.send_json({"type": "clear_results"})


def test_load_dotenv_strips_quotes_with_inline_comments(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'AIC_SDK_LICENSE="abc123" # comment\n'
        "SINGLE_QUOTED='abc123'\n"
        "PLAIN_COMMENT=abc123 # comment\n"
        "EMPTY_VAL=\n",
        encoding="utf-8",
    )
    parsed = load_dotenv(env_file)
    assert parsed["AIC_SDK_LICENSE"] == "abc123"
    assert parsed["SINGLE_QUOTED"] == "abc123"
    assert parsed["PLAIN_COMMENT"] == "abc123"
    assert parsed["EMPTY_VAL"] == ""
