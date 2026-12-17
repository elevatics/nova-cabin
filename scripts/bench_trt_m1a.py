"""Benchmarks for the local TensorRT Edge-LLM daemon: ttft, warm-prefix, pause and memory.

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
LANES = ("voice_rt", "omni_interactive", "bg_bot")
WARM_PREFIX_PATH = ROOT / "scripts" / "data" / "warm_prefix.json"
WARM_PREFIX_MAX_TOKENS = 48
_CACHE_KEYS = ("reused_tokens", "matched_tokens", "hit_sequences", "admitted_sequences")


def provenance(fake: bool) -> str:
    return "Fake" if fake else "Thor-Measured"


@asynccontextmanager
async def fake_daemon(*, tokens: int, delay_s: float, tool_calls: list[dict] | None = None) -> AsyncIterator[str]:
    with tempfile.TemporaryDirectory(prefix="trt-bench-") as tmp:
        sock = str(Path(tmp) / "d.sock")
        engines = {"main": FakeEngine("main", tokens=["tok "] * tokens, delay_s=delay_s, tool_calls=tool_calls)}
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
    return any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("tool_calls")
               for c in chunk.get("choices") or ())


def _merge_tool_calls(acc: dict[int, dict[str, Any]], deltas: list[dict]) -> None:
    """Fold OpenAI streaming tool-call deltas into ``acc`` keyed by call index."""
    for pos, d in enumerate(deltas):
        cur = acc.setdefault(d.get("index", pos), {"id": "", "name": "", "arguments": ""})
        cur["id"] = d.get("id") or cur["id"]
        fn = d.get("function") or {}
        cur["name"] = fn.get("name") or cur["name"]
        cur["arguments"] += fn.get("arguments") or ""


async def _stream_timed(client: TrtClient, body: dict[str, Any], lane: str) -> dict[str, Any]:
    """Stream one request and return its ttft, decode rate, token counts and reply text."""
    t0 = time.perf_counter()
    first = last = None
    tokens = prompt_tokens = 0
    parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    async for chunk in client.chat_completions(body, lane=lane):
        if _has_token(chunk):
            now = time.perf_counter()
            first = first if first is not None else now
            last = now
            for c in chunk.get("choices") or ():
                delta = c.get("delta") or {}
                parts.append(delta.get("content") or "")
                _merge_tool_calls(calls, delta.get("tool_calls") or [])
        usage = chunk.get("usage")
        if usage:
            if usage.get("completion_tokens") is not None:
                tokens = int(usage["completion_tokens"])
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = int(usage["prompt_tokens"])
    if first is None:
        raise TrtError("engine_error", "no tokens streamed")
    span = (last - first) if last is not None else 0.0
    return {
        "ttft_ms": (first - t0) * 1000.0,
        "tok_s": (tokens - 1) / span if span > 0 and tokens > 1 else 0.0,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "reply": "".join(parts),
        "tool_calls": [calls[i] for i in sorted(calls)],
    }


async def _timed_request(client: TrtClient, model: str, *, lane: str = "voice_rt") -> tuple[float, float, int]:
    """Return (ttft_ms, decode_tok_s, tokens) for one greedy request."""
    r = await _stream_timed(client, _body(model, max_tokens=TTFT_MAX_TOKENS), lane)
    return r["ttft_ms"], r["tok_s"], r["tokens"]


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


def cache_reuse(delta_cc: dict) -> dict[str, Any]:
    """Summarise a context-cache counter delta; ``reuse_ratio`` is reused/matched tokens."""
    out: dict[str, Any] = {k: delta_cc.get(k) or 0 for k in _CACHE_KEYS}
    out["reuse_ratio"] = out["reused_tokens"] / out["matched_tokens"] if out["matched_tokens"] else None
    return {k: out[k] for k in (*_CACHE_KEYS, "reuse_ratio")}


def load_warm_prefix(path: Path = WARM_PREFIX_PATH) -> tuple[str, list[dict], list[str]]:
    """Return (system prompt, tool schemas, driver queries) for the multi-turn warm-prefix run."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["system"], data["tools"], data["queries"]


async def run_ttft(sock: str, model: str, reps: int, *, lane: str = "voice_rt",
                   hint_lead_ms: float = 0.0, gap_ms: float = 0.0) -> dict[str, Any]:
    client = TrtClient(sock)
    preempted = 0

    async def request() -> tuple[float, float, int]:
        # A background lane yields to voice by design; the daemon holds re-admission while voice is pending.
        nonlocal preempted
        while True:
            try:
                return await _timed_request(client, model, lane=lane)
            except TrtError as e:
                if lane == "voice_rt" or e.code != "preempted":
                    raise
                preempted += 1

    for _ in range(WARM_REQUESTS):
        await request()
    before = await client.stats()
    ttfts: list[float] = []
    rates: list[float] = []
    for _ in range(reps):
        if hint_lead_ms > 0:
            await client.voice_hint(True)
            await asyncio.sleep(hint_lead_ms / 1000.0)
        ttft, tok_s, _tokens = await request()
        ttfts.append(ttft)
        rates.append(tok_s)
        if gap_ms > 0:
            await asyncio.sleep(gap_ms / 1000.0)
    after = await client.stats()
    return {
        "model": model,
        "lane": lane,
        "reps": reps,
        "warm_requests": WARM_REQUESTS,
        "hint_lead_ms": hint_lead_ms,
        "gap_ms": gap_ms,
        "preempted": preempted,
        "ttft_p50_ms": percentile(ttfts, 50.0),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "decode_tok_s_p50": percentile(rates, 50.0),
        "engine_stats": {"before": before, "after": after, "delta": _num_delta(before, after)},
    }


def _assistant_turn(result: dict[str, Any], turn: int) -> list[dict[str, Any]]:
    """History entries for one reply: plain text, or an assistant tool round with canned tool results."""
    calls = [{**c, "id": c["id"] or f"call_{turn}_{n}"} for n, c in enumerate(result["tool_calls"])]
    if not calls:
        return [{"role": "assistant", "content": result["reply"]}]
    assistant = {
        "role": "assistant",
        "content": result["reply"],
        "tool_calls": [{"id": c["id"], "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}} for c in calls],
    }
    return [assistant, *({"role": "tool", "tool_call_id": c["id"], "content": '{"ok": true}'} for c in calls)]


async def run_warm_prefix(sock: str, model: str, *, lane: str = "voice_rt", turns: int = 10) -> dict[str, Any]:
    """Drive a growing multi-turn conversation over one static prefix and report KV cache reuse."""
    system, tools, queries = load_warm_prefix()
    client = TrtClient(sock)
    history: list[dict[str, Any]] = []
    per_turn: list[dict[str, Any]] = []
    before = await client.stats()
    for i in range(turns):
        messages = [{"role": "system", "content": system}, *history,
                    {"role": "user", "content": queries[i % len(queries)]}]
        body = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "stream": True,
            "temperature": 0,
            "max_tokens": WARM_PREFIX_MAX_TOKENS,
            "stream_options": {"include_usage": True},
        }
        r = await _stream_timed(client, body, lane)
        per_turn.append({"turn": i + 1, "ttft_ms": r["ttft_ms"], "prompt_tokens": r["prompt_tokens"]})
        history += [messages[-1], *_assistant_turn(r, i)]
    after = await client.stats()
    delta = _num_delta(before, after)
    cc = ((delta.get("engines") or {}).get(model) or {}).get("context_cache") or {}
    ttfts = [t["ttft_ms"] for t in per_turn]
    return {
        "model": model,
        "lane": lane,
        "turns": turns,
        "ttft_p50_ms": percentile(ttfts, 50.0),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "per_turn": per_turn,
        "context_cache": cache_reuse(cc),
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
        tokens, delay = {
            "ttft": (TTFT_MAX_TOKENS, 0.0005),
            "warm-prefix": (WARM_PREFIX_MAX_TOKENS, 0.0005),
        }.get(args.cmd, (PAUSE_BG_MAX_TOKENS, 0.004))
        async with fake_daemon(tokens=tokens, delay_s=delay) as sock:
            return await _dispatch(args, sock)
    return await _dispatch(args, args.sock or Settings.load().trt_daemon_sock())


async def _dispatch(args: argparse.Namespace, sock: str) -> dict[str, Any]:
    if args.cmd == "ttft":
        return await run_ttft(sock, args.model, args.reps, lane=args.lane,
                              hint_lead_ms=args.hint_lead_ms, gap_ms=args.gap_ms)
    if args.cmd == "warm-prefix":
        return await run_warm_prefix(sock, args.model, lane=args.lane)
    return await run_pause(sock, args.model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TensorRT Edge-LLM daemon benchmarks")
    ap.add_argument("cmd", choices=("ttft", "warm-prefix", "pause", "memory"))
    ap.add_argument("--sock", default=None, help="daemon socket (default: TRT_DAEMON_SOCK or the runtime dir)")
    ap.add_argument("--model", default="main")
    ap.add_argument("--lane", choices=LANES, default="voice_rt", help="scheduler lane for ttft and warm-prefix")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--hint-lead-ms", type=float, default=0.0,
                    help="send a speech-start hint this long before each measured request")
    ap.add_argument("--gap-ms", type=float, default=0.0, help="idle this long after each measured request")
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
