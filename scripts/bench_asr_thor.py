"""Offline CUDA Streaming ASR Benchmark CLI on Jetson AGX Thor.

Runs selected ASR contenders through the exact Pipecat pipeline
(``EngineAudioSource -> SessionInput -> FrontendVADProcessor -> SmartTurn -> AICEnhanceProcessor -> STT -> Sink``)
with ``ai-coustics`` OFF vs ON, writing results to ``benchmarks/asr/*.jsonl``.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.config import Settings
from scripts.asr_backends import ASR_SPECS
from scripts.asr_bench_server import BenchmarkPipelineSession, decode_wav_to_pcm16_16k
from scripts.asr_metrics import REFERENCE_SENTENCES, JsonlRecorder

log = logging.getLogger("asr.bench.cli")

DEFAULT_MODELS = (
    "nemotron-streaming-0.6b",
    "parakeet-tdt-0.6b-v3",
    "parakeet-tdt-0.6b-v2",
    "cohere-transcribe-2.0-nano",
    "qwen3-asr-0.6b",
    "lfm3-audio-2b",
)


def _synth_wav_bytes(text: str) -> bytes:
    """Synthesize a clean 16 kHz mono WAV clip with ``espeak-ng`` / ``espeak`` for smoke tests."""
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise RuntimeError("No WAV files provided and espeak-ng/espeak is not installed")
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run([exe, "-s", "150", "-w", tmp.name, text], check=True)
        return Path(tmp.name).read_bytes()


async def run_matrix(
    *,
    models: list[str],
    clips: list[tuple[str, bytes, str]],
    aic_modes: list[bool],
    out_path: Path | None,
) -> JsonlRecorder:
    settings = Settings.load()
    recorder = JsonlRecorder(out_path)

    async def _noop_emit(_ev):
        return None

    for model_id in models:
        for aic_on in aic_modes:
            if aic_on and not settings.get("AIC_SDK_LICENSE"):
                log.info("Skipping aic=ON for %s (AIC_SDK_LICENSE not set)", model_id)
                continue
            sess = BenchmarkPipelineSession(
                base_settings=settings,
                recorder=recorder,
                emit_event=_noop_emit,
                model_id=model_id,
                aic_enabled=aic_on,
            )
            try:
                await sess.start()
                for name, pcm, ref in clips:
                    sess.reference_text = ref
                    rec = await sess.run_pcm16_clip(pcm, source_name=name)
                    if rec:
                        log.info(
                            "[%s | aic=%s] %s -> final=%.1fms rtfx=%.2fx wer=%s | %r",
                            model_id,
                            "ON" if aic_on else "OFF",
                            name,
                            rec.get("final_latency_ms") or 0.0,
                            rec.get("rtfx") or 0.0,
                            rec.get("wer"),
                            rec.get("transcript"),
                        )
            finally:
                await sess.stop()
    return recorder


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Thor CUDA ASR Benchmark Matrix")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model IDs")
    ap.add_argument("--wav", action="append", default=[], help="WAV path (repeatable); optional = ref text via ::text")
    ap.add_argument("--synth", type=int, default=0, help="Synthesize N reference sentences with espeak-ng")
    ap.add_argument("--aic", choices=("both", "on", "off"), default="both")
    ap.add_argument("--out", default="", help="Optional output JSONL path")
    args = ap.parse_args(argv)
    os.environ.setdefault("NOVA_AUDIO_MUTE", "1")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in ASR_SPECS:
            ap.error(f"Unknown model {m!r}; choices: {', '.join(ASR_SPECS)}")

    clips: list[tuple[str, bytes, str]] = []
    for item in args.wav:
        if "::" in item:
            path_s, ref = item.split("::", 1)
        else:
            path_s, ref = item, ""
        p = Path(path_s).expanduser()
        clips.append((p.name, decode_wav_to_pcm16_16k(p.read_bytes()), ref))

    if args.synth > 0 or not clips:
        n = args.synth if args.synth > 0 else 2
        for item in REFERENCE_SENTENCES[:n]:
            pcm = decode_wav_to_pcm16_16k(_synth_wav_bytes(item["text"]))
            clips.append((item["id"], pcm, item["text"]))

    aic_modes = [False, True] if args.aic == "both" else [args.aic == "on"]
    out_path = Path(args.out).expanduser() if args.out else None
    rec = asyncio.run(run_matrix(models=models, clips=clips, aic_modes=aic_modes, out_path=out_path))
    print(rec.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
