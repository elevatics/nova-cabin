"""Voice loop A/B benchmark: cuda_cohere vs cuda_nemotron (WS /ws/stt -> Talker -> WS /ws/tts)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.config import Settings
from scripts.eval_thor_ensemble import (
    VOICE_SYSTEM_PROMPT,
    OllamaNativeClient,
    compute_stats,
    unload_all_loaded,
)

VOICE_PROMPTS = [
    "Set the cabin temperature to seventy degrees and check my driving range.",
    "Navigate to the nearest fast EV charger along the highway.",
    "Remind me to pick up groceries on the way home this evening.",
]


def _normalize_words(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return [w for w in clean.split() if w]


def _word_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_words(ref)
    h = _normalize_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def _resample_pcm16(pcm_bytes: bytes, src_sr: int, dst_sr: int = 16000) -> bytes:
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0 or src_sr == dst_sr:
        return pcm_bytes
    n_dst = max(1, round(len(arr) * (dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    out = np.interp(x_new, x_old, arr)
    return (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


async def _synthesize_16k_clips(ws_tts_url: str, prompts: list[str]) -> list[tuple[str, bytes]]:
    clips: list[tuple[str, bytes]] = []
    async with websockets.connect(ws_tts_url, max_size=16 * 1024 * 1024) as ws:
        for text in prompts:
            await ws.send(json.dumps({"text": text, "model": "cuda_phonon"}))
            src_sr = 48000
            buf = bytearray()
            while True:
                msg = await ws.recv()
                if isinstance(msg, bytes):
                    buf.extend(msg)
                else:
                    ev = json.loads(msg)
                    if ev.get("type") == "meta":
                        src_sr = int(ev.get("sample_rate") or 48000)
                    elif ev.get("type") in {"done", "error"}:
                        break
            clips.append((text, _resample_pcm16(bytes(buf), src_sr, 16000)))
    return clips


async def _run_single_voice_turn(
    ws_stt_url: str,
    ws_tts_url: str,
    stt_model: str,
    talker_model: str,
    client: OllamaNativeClient,
    http: httpx.AsyncClient,
    pcm_16k: bytes,
) -> dict[str, Any]:
    async with websockets.connect(ws_stt_url, max_size=16 * 1024 * 1024) as stt_ws:
        await stt_ws.send(json.dumps({"type": "config", "model": stt_model, "language": "en"}))
        await stt_ws.recv()  # configured

        chunk_bytes = 5120  # 160ms @ 16kHz PCM16 mono
        for idx in range(0, len(pcm_16k), chunk_bytes):
            await stt_ws.send(pcm_16k[idx : idx + chunk_bytes])

        t_eou = time.perf_counter()
        await stt_ws.send(json.dumps({"type": "finish"}))
        transcript = ""
        while True:
            raw = await stt_ws.recv()
            if isinstance(raw, bytes):
                continue
            ev = json.loads(raw)
            if ev.get("type") == "final":
                transcript = str(ev.get("text") or "").strip()
                break
            if ev.get("type") == "error":
                raise RuntimeError(str(ev.get("detail") or "STT error"))
        t_stt_done = time.perf_counter()
        stt_final_ms = (t_stt_done - t_eou) * 1000.0

    # Talker first speakable clause
    t_talker_start = time.perf_counter()
    res = await client.chat_stream(
        http,
        talker_model,
        [
            {"role": "system", "content": VOICE_SYSTEM_PROMPT},
            {"role": "user", "content": transcript or "Hello Nova."},
        ],
        think=False,
        keep_alive="10m",
        max_tokens=160,
    )
    talker_fc_ms = float(res["first_clause_ms"])
    reply_text = str(res["text"] or "").strip() or "On it."
    # Extract first speakable clause (same heuristic) to stream to TTS
    first_clause = re.split(r"(?<=[.!?;])\s+", reply_text, maxsplit=1)[0]

    # TTS first audio chunk
    async with websockets.connect(ws_tts_url, max_size=16 * 1024 * 1024) as tts_ws:
        t_tts_start = time.perf_counter()
        await tts_ws.send(json.dumps({"text": first_clause, "model": "cuda_phonon"}))
        tts_first_ms: float | None = None
        while True:
            msg = await tts_ws.recv()
            if isinstance(msg, bytes) and msg:
                if tts_first_ms is None:
                    tts_first_ms = (time.perf_counter() - t_tts_start) * 1000.0
                break
            if isinstance(msg, str):
                ev = json.loads(msg)
                if ev.get("type") in {"done", "error"}:
                    break
        if tts_first_ms is None:
            tts_first_ms = (time.perf_counter() - t_tts_start) * 1000.0

    _talker_total_ms = (time.perf_counter() - t_talker_start) * 1000.0
    # Pipelined TTFA assumes TTS receives the first clause as soon as Talker emits it.
    pipelined_ttfa_ms = stt_final_ms + talker_fc_ms + tts_first_ms
    return {
        "transcript": transcript,
        "reply": first_clause,
        "stt_final_ms": stt_final_ms,
        "talker_first_clause_ms": talker_fc_ms,
        "tts_first_audio_ms": tts_first_ms,
        "ttfa_ms": pipelined_ttfa_ms,
    }


async def run_voice_ab(
    *,
    port: int = 18766,
    talker_model: str = "qwen4:latest",
    repeats: int = 3,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = Settings.load()
    ollama_url = cfg.ollama_base_url() if hasattr(cfg, "ollama_base_url") else "http://127.0.0.1:11434"
    dest = out_dir or (ROOT / "benchmarks" / "voice_ab")
    dest.mkdir(parents=True, exist_ok=True)

    srv_bin = ROOT / ".venv-asr" / "bin" / "python"
    proc = await asyncio.create_subprocess_exec(
        str(srv_bin),
        str(ROOT / "scripts" / "stt_cuda_server.py"),
        "--port",
        str(port),
        cwd=str(ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    base_http = f"http://127.0.0.1:{port}"
    ws_stt = f"ws://127.0.0.1:{port}/ws/stt"
    ws_tts = f"ws://127.0.0.1:{port}/ws/tts"

    try:
        async with httpx.AsyncClient() as http:
            # Wait for /healthz ready
            for _ in range(90):
                try:
                    r = await http.get(f"{base_http}/healthz", timeout=2.0)
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError("stt_cuda_server did not become healthy in 45s")

            # Warm Talker on Ollama
            await unload_all_loaded(http, ollama_url, keep={talker_model})
            client = OllamaNativeClient(ollama_url)
            await client.warmup(http, talker_model, think=False, keep_alive="10m")

            # Generate 16 kHz PCM test clips via Phonon TTS
            clips = await _synthesize_16k_clips(ws_tts, VOICE_PROMPTS)

            # Warm both STT backends with first clip before timing
            for stt_kind in ("cuda_cohere", "cuda_nemotron"):
                await _run_single_voice_turn(
                    ws_stt, ws_tts, stt_kind, talker_model, client, http, clips[0][1]
                )

            results: dict[str, Any] = {}
            for stt_kind in ("cuda_cohere", "cuda_nemotron"):
                turns: list[dict[str, Any]] = []
                for rep in range(max(1, repeats)):
                    for ref_text, pcm in clips:
                        res = await _run_single_voice_turn(
                            ws_stt, ws_tts, stt_kind, talker_model, client, http, pcm
                        )
                        wer = _word_error_rate(ref_text, res["transcript"])
                        res["repeat"] = rep + 1
                        res["ref"] = ref_text
                        res["wer"] = round(wer, 4)
                        turns.append(res)

                results[stt_kind] = {
                    "model": stt_kind,
                    "turns": turns,
                    "stt_final_ms": compute_stats([t["stt_final_ms"] for t in turns]),
                    "talker_first_clause_ms": compute_stats([t["talker_first_clause_ms"] for t in turns]),
                    "tts_first_audio_ms": compute_stats([t["tts_first_audio_ms"] for t in turns]),
                    "ttfa_ms": compute_stats([t["ttfa_ms"] for t in turns]),
                    "wer": compute_stats([t["wer"] for t in turns]),
                }

            await unload_all_loaded(http, ollama_url)

        lines = [
            f"# Voice Loop A/B Benchmark (`WS /ws/stt` -> `{talker_model}` -> `WS /ws/tts`)",
            "",
            "| STT Backend | STT Finalization (ms, mean±sd) | Talker 1st Clause (ms) | TTS 1st Audio (ms) | Total TTFA (ms, mean±sd, 95% CI) | WER |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for stt_kind in ("cuda_cohere", "cuda_nemotron"):
            r = results[stt_kind]
            st = r["stt_final_ms"]
            tk = r["talker_first_clause_ms"]
            tt = r["tts_first_audio_ms"]
            fa = r["ttfa_ms"]
            wr = r["wer"]
            lines.append(
                f"| `{stt_kind}` | {st['mean']:.1f}±{st['stdev']:.1f} | "
                f"{tk['mean']:.1f}±{tk['stdev']:.1f} | {tt['mean']:.1f}±{tt['stdev']:.1f} | "
                f"{fa['mean']:.1f}±{fa['stdev']:.1f} (CI±{fa['ci95']:.1f}) | {wr['mean']*100:.1f}% |"
            )
        md = "\n".join(lines) + "\n"
        payload = {"talker_model": talker_model, "repeats": repeats, "results": results}
        (dest / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (dest / "report.md").write_text(md, encoding="utf-8")
        return {"payload": payload, "markdown": md}
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except TimeoutError:
                proc.kill()
                await asyncio.wait_for(proc.wait(), timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A/B benchmark cuda_cohere vs cuda_nemotron voice loop")
    ap.add_argument("--port", type=int, default=18766)
    ap.add_argument("--talker", default="qwen4:latest")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "voice_ab")
    args = ap.parse_args(argv)
    out = asyncio.run(run_voice_ab(
        port=args.port,
        talker_model=args.talker,
        repeats=args.repeats,
        out_dir=args.out_dir,
    ))
    print(out["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
