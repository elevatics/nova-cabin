"""Benchmarks for the local TensorRT Edge-LLM daemon: ttft, pause and memory.

``--fake`` starts an in-process scripted daemon on a temporary socket and drives the same client code
path against it; its reports are labelled ``Fake`` and carry no hardware meaning.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.config import Settings
from cabin.thor_hw import percentile, read_meminfo_mb
from cabin.trt_broker.client import TrtClient, TrtError
from cabin.trt_broker.daemon import TrtDaemon
from cabin.trt_broker.engines import FakeEngine
from cabin.trt_broker.scheduler import LaneScheduler

SYSTEM_PROMPT = "You are a concise in-car voice assistant. Answer in one short sentence."
USER_PROMPT = "What does the tire pressure warning light mean?"
WARM_REQUESTS = 5
TTFT_MAX_TOKENS = 64
PAUSE_BG_MAX_TOKENS = 512
PAUSE_VOICE_DELAY_S = 1.0


def provenance(fake: bool) -> str:
    return "Fake" if fake else "Thor-Measured"


@asynccontextmanager
async def fake_daemon(*, tokens: int, delay_s: float) -> AsyncIterator[str]:
    with tempfile.TemporaryDirectory(prefix="trt-bench-") as tmp:
        sock = str(Path(tmp) / "d.sock")
        engines = {"main": FakeEngine("main", tokens=["tok "] * tokens, delay_s=delay_s)}
        daemon = TrtDaemon(engines, LaneScheduler(), sock)
        await daemon.start()
        try:
            yield sock
        finally:
            await daemon.close()


def _body(model: str, *, max_tokens: int, user: str = USER_PROMPT, **extra: Any) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "stream": True,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream_options": {"include_usage": True},
        **extra,
    }


def _has_token(chunk: dict) -> bool:
    return any((c.get("delta") or {}).get("content") for c in chunk.get("choices") or ())


async def _timed_request(client: TrtClient, model: str) -> tuple[float, float, int]:
    """Return (ttft_ms, decode_tok_s, tokens) for one greedy request."""
    t0 = time.perf_counter()
    first = last = None
    tokens = 0
    async for chunk in client.chat_completions(_body(model, max_tokens=TTFT_MAX_TOKENS), lane="voice_rt"):
        if _has_token(chunk):
            now = time.perf_counter()
            first = first if first is not None else now
            last = now
        usage = chunk.get("usage")
        if usage and usage.get("completion_tokens") is not None:
            tokens = int(usage["completion_tokens"])
    if first is None:
        raise TrtError("engine_error", "no tokens streamed")
    span = (last - first) if last is not None else 0.0
    tok_s = (tokens - 1) / span if span > 0 and tokens > 1 else 0.0
    return (first - t0) * 1000.0, tok_s, tokens


def _num_delta(before: dict, after: dict) -> dict:
    out: dict[str, Any] = {}
    for key, new in after.items():
        old = before.get(key)
        if isinstance(new, dict):
            out[key] = _num_delta(old if isinstance(old, dict) else {}, new)
        elif isinstance(new, (int, float)) and not isinstance(new, bool) and isinstance(old, (int, float)):
            out[key] = new - old
        else:
            out[key] = new
    return out


async def run_ttft(sock: str, model: str, reps: int) -> dict[str, Any]:
    client = TrtClient(sock)
    for _ in range(WARM_REQUESTS):
        await _timed_request(client, model)
    before = await client.stats()
    ttfts: list[float] = []
    rates: list[float] = []
    for _ in range(reps):
        ttft, tok_s, _tokens = await _timed_request(client, model)
        ttfts.append(ttft)
        rates.append(tok_s)
    after = await client.stats()
    return {
        "model": model,
        "reps": reps,
        "warm_requests": WARM_REQUESTS,
        "ttft_p50_ms": percentile(ttfts, 50.0),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "decode_tok_s_p50": percentile(rates, 50.0),
        "engine_stats": {"before": before, "after": after, "delta": _num_delta(before, after)},
    }


async def run_pause(sock: str, model: str) -> dict[str, Any]:
    client = TrtClient(sock)
    bg_times: list[float] = []
    bg_error: str | None = None
    bg_end: list[float] = []
    voice_submit: list[float] = []

    async def bg() -> None:
        nonlocal bg_error
        body = _body(model, max_tokens=PAUSE_BG_MAX_TOKENS, user="Tell me a long story.", ignore_eos=True)
        try:
            for _ in range(2):
                try:
                    async for chunk in client.chat_completions(body, lane="bg_bot"):
                        if _has_token(chunk):
                            bg_times.append(time.perf_counter())
                    return
                except TrtError as e:
                    bg_error = bg_error or e.code
                    if e.code != "preempted":
                        return
        finally:
            bg_end.append(time.perf_counter())

    async def voice() -> tuple[float, float]:
        await asyncio.sleep(PAUSE_VOICE_DELAY_S)
        submit = time.perf_counter()
        voice_submit.append(submit)
        first = None
        async for chunk in client.chat_completions(_body(model, max_tokens=TTFT_MAX_TOKENS), lane="voice_rt"):
            if first is None and _has_token(chunk):
                first = time.perf_counter()
        end = time.perf_counter()
        return ((first if first is not None else end) - submit) * 1000.0, end

    bg_task = asyncio.create_task(bg())
    voice_ttft_ms, voice_end = await voice()
    await bg_task
    return {
        "model": model,
        **pause_metrics(bg_times, voice_submit[0], voice_submit[0] + voice_ttft_ms / 1000.0, voice_end, bg_end[0], bg_error),
    }


def pause_metrics(bg_times: list[float], submit: float, voice_first: float, voice_end: float,
                  bg_end: float, bg_error: str | None) -> dict[str, Any]:
    during = [t for t in bg_times if submit < t <= voice_end]
    after = [t for t in bg_times if t > voice_end]
    return {
        "bg_tokens": len(bg_times),
        "last_bg_token_after_voice_ms": (during[-1] - submit) * 1000.0 if during else None,
        "bg_resumed": bool(after),
        "bg_finished_before_voice": bg_end < submit,
        "voice_ttft_ms": (voice_first - submit) * 1000.0,
        "bg_error": bg_error,
    }


def run_memory(baseline_mb: float | None) -> dict[str, Any]:
    used, total = read_meminfo_mb()
    delta = (used - baseline_mb) if used is not None and baseline_mb is not None else None
    return {"ram_used_mb": used, "ram_total_mb": total, "baseline_mb": baseline_mb, "delta_mb": delta}


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.cmd == "memory":
        return run_memory(args.baseline_mb)
    if args.fake:
        tokens, delay = (TTFT_MAX_TOKENS, 0.0005) if args.cmd == "ttft" else (PAUSE_BG_MAX_TOKENS, 0.004)
        async with fake_daemon(tokens=tokens, delay_s=delay) as sock:
            return await _dispatch(args, sock)
    return await _dispatch(args, args.sock or Settings.load().trt_daemon_sock())


async def _dispatch(args: argparse.Namespace, sock: str) -> dict[str, Any]:
    if args.cmd == "ttft":
        return await run_ttft(sock, args.model, args.reps)
    return await run_pause(sock, args.model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TensorRT Edge-LLM daemon benchmarks")
    ap.add_argument("cmd", choices=("ttft", "pause", "memory"))
    ap.add_argument("--sock", default=None, help="daemon socket (default: TRT_DAEMON_SOCK or the runtime dir)")
    ap.add_argument("--model", default="main")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--baseline-mb", type=float, default=None, help="RAM used with the daemon stopped, for the delta")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fake", action="store_true", help="run against an in-process scripted daemon")
    args = ap.parse_args(argv)

    try:
        metrics = asyncio.run(_run(args))
    except TrtError as e:
        print(f"bench failed: {e}", file=sys.stderr)
        return 1
    report = {
        "provenance": provenance(args.fake),
        "timestamp": datetime.now(UTC).isoformat(),
        "command": " ".join(shlex.quote(a) for a in ["bench_trt_m1a.py", *(argv if argv is not None else sys.argv[1:])]),
        "metrics": metrics,
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
