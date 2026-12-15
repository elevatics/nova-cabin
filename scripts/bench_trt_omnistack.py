"""Omni-stack benchmark harness for TensorRT Edge-LLM on Jetson AGX Thor.

Suites (``llm``, ``vlm``, ``omni``, ``asr``, ``tts``) are classes registered in ``SUITES``. The harness
owns everything around them: warmup discard, hardware energy/thermal windows, incremental JSONL and
Markdown output, per-model lifecycle (``close()`` then ``gc.collect()``), and provenance labelling.
``--fake`` swaps in deterministic stand-ins so the same code paths run without hardware; its reports
are labelled ``Fake`` and carry no hardware meaning.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import gc
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
import wave
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT_DIR = "benchmarks/trt_omnistack"
DEFAULT_CACHE_MAX_GB = 250.0
DEFAULT_WARMUP = 5
DEFAULT_REPS = 20
DEFAULT_SEED = 42
SAMPLER_INTERVAL_MS = 100
HW_CMD_TIMEOUT_S = 5.0
SUITE_ORDER = ("llm", "vlm", "omni", "asr", "tts")
SUITE_CHOICES = (*SUITE_ORDER, "all")

STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"


def provenance(fake: bool) -> str:
    return "Fake" if fake else "Thor-Measured"


def new_run_id(now: datetime | None = None) -> str:
    stamp = now or datetime.now(UTC)
    return f"{stamp.strftime('%Y%m%dT%H%M%S')}{stamp.microsecond:06d}Z-{os.getpid()}"


# --------------------------------------------------------------------------- statistics


def _percentile(ordered: list[float], pct: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def percentiles(values: Iterable[float | int | None]) -> dict[str, Any]:
    """``{p50, p95, mean, n}`` over the non-None values; all None with ``n == 0`` when empty."""
    ordered = sorted(float(v) for v in values if v is not None)
    if not ordered:
        return {"p50": None, "p95": None, "mean": None, "n": 0}
    return {
        "p50": _percentile(ordered, 50.0),
        "p95": _percentile(ordered, 95.0),
        "mean": sum(ordered) / len(ordered),
        "n": len(ordered),
    }


def _available(value: float | None) -> float | None:
    """Edge-LLM reports an unavailable timing or count as zero; a zero is missing data, not a measurement."""
    return value if value is not None and value > 0 else None


# --------------------------------------------------------------------------- hardware state


def _run_cmd(cmd: list[str], timeout_s: float) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def hw_state(timeout_s: float = HW_CMD_TIMEOUT_S) -> dict[str, str | None]:
    """Power-mode and clock state; each value is None when its command is missing or fails."""
    return {
        "nvpmodel": _run_cmd(["nvpmodel", "-q"], timeout_s),
        "jetson_clocks": _run_cmd(["jetson_clocks", "--show"], timeout_s),
    }


def make_sampler(fake: bool) -> Any:
    """A 100 ms ``ThorHardwareSampler``; offline synthetic telemetry in fake mode."""
    from cabin.thor_hw import ThorHardwareSampler

    return ThorHardwareSampler(interval_ms=SAMPLER_INTERVAL_MS, offline=fake)


# --------------------------------------------------------------------------- measurement


def _result_tokens(result: Any) -> int:
    if isinstance(result, dict):
        value = result.get("tokens")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return 0


def _temp_peak(summary: Any, key: str) -> float | None:
    temps = getattr(summary, "temps", None) or {}
    stats = temps.get(key)
    return getattr(stats, "peak_c", None) if stats is not None else None


def measure(
    fn: Callable[[], Any],
    *,
    warmup: int,
    reps: int,
    sampler: Any | None,
    idle_baseline_w: float | None = None,
    after_warmup: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Call ``fn`` ``warmup`` times unmeasured, then ``reps`` times inside one sampler window.

    ``after_warmup`` runs once between the warmup calls and the measured window, for snapshots
    (counters) that must exclude warmup.

    ``fn`` returns the per-rep result; a dict result with an integer ``tokens`` contributes to
    ``tokens`` and ``tok_per_joule``. Energy, power, RAM and temperature cover the measured calls
    only. Every hardware field is None when there is no sampler or the sampler saw no power.
    """
    for _ in range(max(0, warmup)):
        fn()
    if after_warmup is not None:
        after_warmup()

    results: list[Any] = []
    summary: Any = None

    def run_reps() -> float:
        started = time.perf_counter()
        for _ in range(reps):
            results.append(fn())
        return time.perf_counter() - started

    if sampler is None:
        wall_s = run_reps()
    else:
        with sampler.window(idle_baseline_w=idle_baseline_w) as state:
            wall_s = run_reps()
            state["output_tokens"] = sum(_result_tokens(r) for r in results)
            state["turns"] = len(results)
        summary = state.get("summary")

    tokens = sum(_result_tokens(r) for r in results)
    energy_j = getattr(summary, "total_energy_j", None)
    tok_per_joule = tokens / energy_j if energy_j is not None and energy_j > 0 and tokens > 0 else None
    return {
        "results": results,
        "reps": len(results),
        "warmup": max(0, warmup),
        "wall_s": wall_s,
        "tokens": tokens,
        "energy_j": energy_j,
        "mean_power_w": getattr(summary, "avg_power_w", None),
        "tok_per_joule": tok_per_joule,
        "ram_delta_mb": getattr(summary, "ram_delta_mb", None),
        "ram_peak_mb": getattr(summary, "ram_peak_mb", None),
        "tj_peak_c": _temp_peak(summary, "tj"),
        "gpu_peak_c": _temp_peak(summary, "gpu"),
    }


def hw_fields(m: dict[str, Any]) -> dict[str, Any]:
    """The energy/thermal/RAM fields of a ``measure`` result, ready to merge into a report row."""
    keys = ("reps", "warmup", "wall_s", "tokens", "energy_j", "mean_power_w", "tok_per_joule",
            "ram_delta_mb", "ram_peak_mb", "tj_peak_c", "gpu_peak_c")
    return {k: m.get(k) for k in keys}


@contextlib.contextmanager
def model_lifecycle(load: Callable[[], Any], close: Callable[[], Any]) -> Iterator[Any]:
    """Yield ``load()``; always run ``close()`` then ``gc.collect()``, even if load or the body raises."""
    try:
        yield load()
    finally:
        try:
            close()
        finally:
            gc.collect()


# --------------------------------------------------------------------------- report writer


def _flatten(row: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        elif isinstance(value, (list, tuple)):
            out[name] = json.dumps(value, default=str)
        else:
            out[name] = value
    return out


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


_META_COLUMNS = ("run_id", "provenance", "suite")


class Writer:
    """Incremental JSONL rows, a Markdown table per suite, and a final JSON summary."""

    def __init__(self, out_dir: Path | str, run_id: str, prov: str) -> None:
        self.out_dir = Path(out_dir)
        self.run_id = run_id
        self.provenance = prov
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / f"{run_id}.jsonl"
        self.md_path = self.out_dir / f"{run_id}.md"
        self.summary_path = self.out_dir / f"{run_id}.json"
        self.rows: list[dict[str, Any]] = []

    def add_row(
        self,
        suite: str,
        model: str,
        case: str,
        metrics: dict[str, Any] | None = None,
        *,
        status: str = STATUS_OK,
        error: str | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "run_id": self.run_id,
            "provenance": self.provenance,
            "suite": suite,
            "model": model,
            "case": case,
            "status": status,
            "error": error,
        }
        reserved = sorted(set(metrics or {}) & set(row))
        if reserved:
            raise ValueError(f"metrics use reserved row keys: {', '.join(reserved)}")
        row.update(metrics or {})
        self.rows.append(row)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return row

    def render_markdown(self) -> str:
        lines = [f"# Omni-stack benchmark {self.run_id}", "", f"Provenance: {self.provenance}", ""]
        for suite in dict.fromkeys(r["suite"] for r in self.rows):
            flat = [_flatten({k: v for k, v in r.items() if k not in _META_COLUMNS})
                    for r in self.rows if r["suite"] == suite]
            columns = list(dict.fromkeys(k for r in flat for k in r))
            lines += [f"## {suite}", "", "| " + " | ".join(columns) + " |",
                      "|" + "|".join(" --- " for _ in columns) + "|"]
            lines += ["| " + " | ".join(_cell(r.get(c)) for c in columns) + " |" for r in flat]
            lines.append("")
        return "\n".join(lines)

    def write_markdown(self) -> None:
        tmp = self.md_path.with_suffix(".md.tmp")
        tmp.write_text(self.render_markdown(), encoding="utf-8")
        os.replace(tmp, self.md_path)

    def write_summary(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for row in self.rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        summary = {
            "run_id": self.run_id,
            "provenance": self.provenance,
            "rows": len(self.rows),
            "status_counts": counts,
            "suites": list(dict.fromkeys(r["suite"] for r in self.rows)),
            "models": list(dict.fromkeys(f"{r['suite']}:{r['model']}" for r in self.rows)),
            "errors": [{"suite": r["suite"], "model": r["model"], "case": r["case"], "error": r["error"]}
                       for r in self.rows if r["status"] == STATUS_ERROR],
            **(extra or {}),
        }
        tmp = self.summary_path.with_name(self.summary_path.name + ".tmp")
        tmp.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.summary_path)
        return summary


# --------------------------------------------------------------------------- run context


@dataclass
class RunContext:
    provenance: str
    args: argparse.Namespace
    run_id: str
    hw: dict[str, Any]
    writer: Writer
    sampler: Any = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def fake(self) -> bool:
        return bool(self.args.fake)

    @property
    def warmup(self) -> int:
        return int(self.args.warmup)

    @property
    def reps(self) -> int:
        return int(self.args.reps)

    @property
    def seed(self) -> int:
        return int(self.args.seed)

    def engine_kwargs(self) -> dict[str, Any]:
        """Keyword arguments every Edge-LLM engine constructor receives."""
        return {"engine_cache_max_size_gb": float(self.args.cache_max_gb)}

    def sampling(self) -> dict[str, Any]:
        """Deterministic generation settings every request carries."""
        return {"temperature": 0, "seed": self.seed}

    def measure(self, fn: Callable[[], Any], *, after_warmup: Callable[[], Any] | None = None) -> dict[str, Any]:
        return measure(fn, warmup=self.warmup, reps=self.reps, sampler=self.sampler,
                       idle_baseline_w=self.hw.get("idle_baseline_w"), after_warmup=after_warmup)


# --------------------------------------------------------------------------- backends and suites


class Backend:
    """A model under test. ``load`` may raise; ``close`` must tolerate a partial or failed load."""

    def load(self) -> Any:
        return None

    def close(self) -> None:
        return None


class FakeBackend(Backend):
    """Deterministic stand-in: latencies derive from the model name and call index, sleeps are tiny."""

    SLEEP_S = 0.0005
    TOKENS_PER_CALL = 32

    def __init__(self, model: str, *, fail_on_load: bool = False) -> None:
        self.model = model
        self.fail_on_load = fail_on_load
        self.loaded = False
        self.closed = False
        self.calls = 0
        self._base_ms = 10.0 + (zlib.crc32(model.encode("utf-8")) % 4000) / 100.0

    def load(self) -> Any:
        if self.fail_on_load:
            raise RuntimeError(f"fake load failure for {self.model}")
        self.loaded = True
        return self

    def close(self) -> None:
        self.closed = True
        self.loaded = False

    def latency_ms(self, index: int) -> float:
        return self._base_ms + (index % 7) * 0.5

    def call(self) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        return {"latency_ms": self.latency_ms(index), "tokens": self.TOKENS_PER_CALL}


class Suite:
    """One benchmark family. Subclasses set ``name``/``default_models`` and override the hooks."""

    name: str = ""
    default_models: tuple[str, ...] = ()

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Register suite-specific CLI flags on the shared parser."""

    def prepare(self, ctx: RunContext) -> None:
        """Load and validate shared inputs once, before any engine is built; raise to skip the suite."""

    def finish(self, ctx: RunContext) -> None:
        """Run after every roster model, for steps that are not engine models; may write rows itself."""

    def roster(self, ctx: RunContext) -> list[str]:
        override = getattr(ctx.args, "models", None)
        return list(override) if override else list(self.default_models)

    def create_backend(self, ctx: RunContext, model: str) -> Backend:
        raise NotImplementedError

    def run_model(self, ctx: RunContext, model: str, backend: Backend, loaded: Any) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(case, metrics)`` per case; each row is written as soon as it is yielded."""
        raise NotImplementedError


SUITES: dict[str, Suite] = {}


def register(cls: type[Suite]) -> type[Suite]:
    suite = cls()
    SUITES[suite.name] = suite
    return cls


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _isolated(ctx: RunContext, suite: str, model: str, case: str,
              thunk: Callable[[], dict[str, Any]]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(case, thunk())``; a failing case gets its own error row and the model's other cases still run."""
    try:
        metrics = thunk()
    except Exception as exc:  # noqa: BLE001 - one case failing must not skip the model's other cases
        ctx.writer.add_row(suite, model, case, status=STATUS_ERROR, error=_describe(exc))
        return
    yield case, metrics


def run_suite(suite: Suite, ctx: RunContext) -> None:
    """Run every roster model; a failing model gets an error row and the next one still runs."""
    try:
        suite.prepare(ctx)
    except Exception as exc:  # noqa: BLE001 - bad inputs fail the suite before any engine is built
        ctx.writer.add_row(suite.name, "-", "setup", status=STATUS_ERROR, error=_describe(exc))
        ctx.writer.write_markdown()
    else:
        _run_roster(suite, ctx)
    try:
        suite.finish(ctx)
    except Exception as exc:  # noqa: BLE001 - recorded, the run continues
        ctx.writer.add_row(suite.name, "-", "finish", status=STATUS_ERROR, error=_describe(exc))
    ctx.writer.write_markdown()


def _run_roster(suite: Suite, ctx: RunContext) -> None:
    for model in suite.roster(ctx):
        try:
            backend = suite.create_backend(ctx, model)
            if isinstance(backend, FakeBackend) != ctx.fake:
                kind = "fake" if isinstance(backend, FakeBackend) else "real"
                raise RuntimeError(
                    f"{kind} backend in a {ctx.provenance} run; results would be mislabelled")
            with model_lifecycle(backend.load, backend.close) as loaded:
                for case, metrics in suite.run_model(ctx, model, backend, loaded):
                    ctx.writer.add_row(suite.name, model, case, metrics)
        except Exception as exc:  # noqa: BLE001 - one model's failure must not stop the run
            ctx.writer.add_row(suite.name, model, "model", status=STATUS_ERROR, error=_describe(exc))
        ctx.writer.write_markdown()


# --------------------------------------------------------------------------- llm suite

DEFAULT_TOOL_CASES = ROOT / "tests" / "eval" / "tool_calls.jsonl"
TOOL_CASE_COUNT = 12
LLM_MAX_INPUT_LEN = 4096
LLM_MAX_KV_CACHE_CAPACITY = 8192
NATIVE_MAX_TOKENS = 96
SERVED_MAX_TOKENS = 96
TOOL_MAX_TOKENS = 128
KV_TURN_MAX_TOKENS = 48
DECODE_PROMPT = "Explain in a few sentences how a heat pump keeps a car cabin warm in winter."
KV_SYSTEM_PROMPT = (
    "You are the in-car assistant of an electric vehicle. Answer in one or two short sentences, "
    "stay factual, and never invent vehicle data you were not given."
)
KV_USER_TURNS = (
    "Which drive mode saves the most energy on a long highway trip?",
    "And how does cabin pre-conditioning change that?",
    "What tyre pressure should I keep for a full passenger load?",
    "Summarise the three tips you gave me in one sentence.",
)
TOOL_SYSTEM_PROMPT = "You are an in-car assistant. Call the available tools when the driver asks for an action."
# Scheduling counters that are gauges or maxima, not monotonic totals; a delta of them means nothing.
_SCHEDULING_GAUGES = frozenset({
    "queued", "resident", "queue_latency_max_us", "queue_latency_avg_us", "step_time_max_us", "step_time_avg_us",
})
_KV_DELTA_FIELDS = ("matched_tokens", "reused_tokens", "hit_sequences", "admitted_sequences")


@dataclass(frozen=True)
class LlmEntry:
    """One roster line: the target model, its optional speculative setup, and engine batching."""

    label: str
    model: str
    draft_model: str = ""
    method: str = ""
    draft_top_k: int | None = None
    verify_tokens: int | None = None
    ifb: bool = False
    max_batch_size: int = 1

    def speculative_config(self) -> dict[str, Any] | None:
        if not self.method:
            return None
        cfg: dict[str, Any] = {"method": self.method}
        if self.draft_model:
            cfg["model"] = self.draft_model
        if self.draft_top_k is not None:
            cfg["draft_top_k"] = self.draft_top_k
        if self.verify_tokens is not None:
            cfg["verify_tokens"] = self.verify_tokens
        return cfg


_QWEN4 = "RadixArk/Qwen4-35B-A3B-NVFP4"
_QWEN4_DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
LLM_ENTRIES: tuple[LlmEntry, ...] = (
    LlmEntry("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
    LlmEntry(f"{_QWEN4}@dflash2-linear", _QWEN4, draft_model=_QWEN4_DRAFT, method="dflash",
             draft_top_k=1, ifb=True, max_batch_size=4),
    LlmEntry(f"{_QWEN4}@dflash2-ddtree", _QWEN4, draft_model=_QWEN4_DRAFT, method="dflash",
             draft_top_k=4, verify_tokens=16, ifb=True, max_batch_size=4),
    LlmEntry("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
             "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"),
    LlmEntry("centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf@mtp", "centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf", method="mtp"),
    LlmEntry("RadixArk/Qwen3.8-27B-NVFP4@dflash2", "RadixArk/Qwen3.8-27B-NVFP4",
             draft_model="z-lab/Qwen3.8-27B-DFlash2", method="dflash"),
)


def llm_entry(label: str) -> LlmEntry:
    """The roster entry for ``label``; an unknown label is a plain, non-speculative model id."""
    for entry in LLM_ENTRIES:
        if entry.label == label:
            return entry
    return LlmEntry(label, label)


def llm_kwargs(entry: LlmEntry, engine_kwargs: dict[str, Any], *, cache_dir: str = "",
               force_ifb: bool = False) -> dict[str, Any]:
    """Keyword arguments for ``tensorrt_edgellm.server.runtime.engine.LLM`` for one roster entry."""
    kw: dict[str, Any] = {
        **engine_kwargs,
        "max_input_len": LLM_MAX_INPUT_LEN,
        "max_batch_size": entry.max_batch_size,
        "max_kv_cache_capacity": LLM_MAX_KV_CACHE_CAPACITY,
        "context_cache_config": {"enabled": True},
    }
    if cache_dir:
        kw["cache_dir"] = cache_dir
    if entry.ifb or force_ifb:
        kw["enable_in_flight_batching"] = True
    spec = entry.speculative_config()
    if spec is not None:
        kw["speculative_config"] = spec
    return kw


def load_tool_cases(path: Path | str) -> list[dict[str, Any]]:
    """Cases from a JSONL file: ``id``, ``group``, ``phrase``, ``expected_calls``, optional ``alternatives``."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def stratified_cases(cases: list[dict[str, Any]], count: int, *, seed: int) -> list[dict[str, Any]]:
    """``count`` cases covering every group: one per group, the rest by largest remainder, drawn with ``seed``."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault(case["group"], []).append(case)
    if not groups:
        return []
    names = sorted(groups)
    total = len(cases)
    count = min(count, total)
    alloc = {g: min(1, len(groups[g])) for g in names}
    spare = count - sum(alloc.values())
    quotas = {g: spare * len(groups[g]) / total for g in names}
    for g in names:
        extra = min(int(quotas[g]), len(groups[g]) - alloc[g])
        alloc[g] += extra
    leftover = count - sum(alloc.values())
    for g in sorted(names, key=lambda n: (-(quotas[n] - int(quotas[n])), n)):
        if leftover <= 0:
            break
        if alloc[g] < len(groups[g]):
            alloc[g] += 1
            leftover -= 1
    rng = random.Random(seed)
    chosen: set[str] = set()
    for g in names:
        chosen.update(c["id"] for c in rng.sample(groups[g], alloc[g]))
    return [c for c in cases if c["id"] in chosen]


def score_tool_case(case: dict[str, Any], predicted: list[str]) -> dict[str, Any]:
    """Tool-name F1 of ``predicted`` against the best of the expected call set and its alternatives."""
    acceptable = [case.get("expected_calls") or [], *(case.get("alternatives") or [])]
    pred = Counter(predicted)
    best: dict[str, Any] | None = None
    for calls in acceptable:
        exp = Counter(c["tool"] for c in calls)
        tp = sum((exp & pred).values())
        fp = sum(pred.values()) - tp
        fn = sum(exp.values()) - tp
        f1 = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
        if best is None or f1 > best["f1"]:
            best = {"tp": tp, "fp": fp, "fn": fn, "f1": f1}
    assert best is not None
    return best


def aggregate_f1(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro F1 (mean of per-case F1) and micro F1 (pooled counts); None when undefined."""
    if not scores:
        return {"f1_macro": None, "f1_micro": None}
    tp = sum(s["tp"] for s in scores)
    fp = sum(s["fp"] for s in scores)
    fn = sum(s["fn"] for s in scores)
    denom = 2 * tp + fp + fn
    return {
        "f1_macro": sum(s["f1"] for s in scores) / len(scores),
        "f1_micro": 2 * tp / denom if denom else None,
    }


def scheduling_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any] | None:
    """Per-counter growth between two ``get_scheduling_metrics()`` snapshots; None if either is missing."""
    if not before or not after:
        return None
    out: dict[str, Any] = {}
    for key, end in after.items():
        start = before.get(key)
        if key in _SCHEDULING_GAUGES or isinstance(end, bool) or not isinstance(end, (int, float)):
            continue
        if isinstance(start, (int, float)) and not isinstance(start, bool):
            out[key] = end - start
    return out


def acceptance_length(delta: dict[str, Any] | None) -> float | None:
    """Tokens per decode step from ``step_tokens`` / ``decode_steps`` deltas; None when absent or no steps."""
    if not delta:
        return None
    steps, tokens = delta.get("decode_steps"), delta.get("step_tokens")
    if steps is None or tokens is None or steps <= 0:
        return None
    return tokens / steps


def kv_reuse_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Context-cache counter growth plus ``reuse_ratio = reused / matched`` (None when matched is 0)."""
    out: dict[str, Any] = dict.fromkeys(_KV_DELTA_FIELDS)
    out["reuse_ratio"] = None
    if not before or not after:
        return out
    for key in _KV_DELTA_FIELDS:
        if key in before and key in after:
            out[key] = after[key] - before[key]
    matched, reused = out["matched_tokens"], out["reused_tokens"]
    if matched and reused is not None and matched > 0:
        out["reuse_ratio"] = reused / matched
    return out


def chat_body(ctx: RunContext, messages: list[dict[str, Any]], max_tokens: int,
              tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A served-path request: deterministic sampling, ``stream`` and usage are added by the backend."""
    body: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens, **ctx.sampling(),
                            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    return body


def _tool_definitions(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names: set[str] = set()
    for case in cases:
        for calls in [case.get("expected_calls") or [], *(case.get("alternatives") or [])]:
            names.update(c["tool"] for c in calls)
    return [{"type": "function",
             "function": {"name": n, "description": f"In-car tool {n}.",
                          "parameters": {"type": "object", "properties": {}, "additionalProperties": True}}}
            for n in sorted(names)]


def _parse_sse(line: str) -> dict[str, Any] | None:
    """Parsed JSON of one ``data:`` event, None for ``[DONE]`` or non-data lines."""
    text = line.strip()
    if not text.startswith("data:"):
        return None
    data = text[5:].strip()
    return None if data == "[DONE]" else json.loads(data)


class EdgeLlmBackend(Backend):
    """A real Edge-LLM ``LLM`` driven natively (``generate_stream``) and through the served chat layers."""

    def __init__(self, entry: LlmEntry, engine_kwargs: dict[str, Any], *, cache_dir: str = "",
                 force_ifb: bool = False) -> None:
        self.entry = entry
        self._kwargs = llm_kwargs(entry, engine_kwargs, cache_dir=cache_dir, force_ifb=force_ifb)
        self._llm: Any = None
        self._client: Any = None
        self._serving: Any = None
        self._request_cls: Any = None
        self._sampling_cls: Any = None
        self._loop = asyncio.new_event_loop()

    def load(self) -> Any:
        from tensorrt_edgellm.server.api.protocol import ChatCompletionRequest
        from tensorrt_edgellm.server.api.serving_chat import OpenAIServingChat
        from tensorrt_edgellm.server.config import ApiConfig
        from tensorrt_edgellm.server.runtime.engine import LLM, SamplingParams
        from tensorrt_edgellm.server.runtime.engine_client import EngineClient

        self._llm = LLM(self.entry.model, **self._kwargs)
        api = ApiConfig(served_model_name=self.entry.label, enable_auto_tool_choice=True)
        self._client = EngineClient(self._llm, api)
        self._request_cls = ChatCompletionRequest
        self._sampling_cls = SamplingParams
        self._serving = OpenAIServingChat(self._client, api)
        return self

    def close(self) -> None:
        client, llm = self._client, self._llm
        self._client = self._serving = self._llm = None
        try:
            if client is not None:
                self._loop.run_until_complete(client.close())
            elif llm is not None:
                llm.close()
        finally:
            if not self._loop.is_closed():
                self._loop.close()

    def native_generate(self, messages: list[dict[str, Any]], max_tokens: int,
                        sampling: dict[str, Any]) -> dict[str, Any]:
        holder: list[Any] = []
        params = self._sampling_cls(**sampling, max_tokens=max_tokens)
        stream = self._llm.generate_stream(messages, params, on_metrics=holder.append)
        try:
            for _ in stream:
                pass
        finally:
            stream.close()
        m = holder[0] if holder else None
        generated = _available(getattr(m, "generated_tokens", None))
        return {
            "ttft_s": getattr(m, "time_to_first_token", None),
            "prompt_time_s": _available(getattr(m, "prompt_time", None)),
            "decode_tps": _available(getattr(m, "decode_tokens_per_second", None)),
            "generated_tokens": generated,
            "decoded_tokens": _available(getattr(m, "decoded_tokens", None)),
            "tokens": generated or 0,
        }

    async def _served(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = {**body, "stream": True, "stream_options": {"include_usage": True}}
        request = self._request_cls(**payload)
        started = time.perf_counter()
        first = last = None
        text: list[str] = []
        calls: dict[int, str] = {}
        usage: dict[str, Any] = {}
        gen = self._serving.stream_chat_completion(request)
        try:
            async for line in gen:
                obj = _parse_sse(line)
                if obj is None:
                    continue
                err = obj.get("error")
                if err:
                    raise RuntimeError(err.get("message", "") if isinstance(err, dict) else str(err))
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    tool_deltas = delta.get("tool_calls") or []
                    if piece or delta.get("reasoning_content") or tool_deltas:
                        now = time.perf_counter()
                        first = first if first is not None else now
                        last = now
                    text.append(piece)
                    for tc in tool_deltas:
                        name = (tc.get("function") or {}).get("name")
                        if name:
                            calls[int(tc.get("index", len(calls)))] = name
        finally:
            await gen.aclose()
        ended = time.perf_counter()
        completion = usage.get("completion_tokens")
        decode_tps = None
        if first is not None and last is not None and last > first and completion and completion > 1:
            decode_tps = (completion - 1) / (last - first)
        return {
            "ttft_s": None if first is None else first - started,
            "decode_tps": decode_tps,
            "total_s": ended - started,
            "completion_tokens": completion,
            "tokens": completion or 0,
            "text": "".join(text),
            "tool_names": [calls[i] for i in sorted(calls)],
        }

    def served_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._loop.run_until_complete(self._served(body))

    def cache_counters(self) -> dict[str, Any] | None:
        return self._llm.get_context_cache_counters() if self._llm is not None else None

    def scheduling_metrics(self) -> dict[str, Any] | None:
        return self._llm.get_scheduling_metrics() if self._llm is not None else None


class FakeLLMBackend(FakeBackend):
    """Deterministic stand-in with the same surface as ``EdgeLlmBackend``."""

    def __init__(self, model: str, entry: LlmEntry, oracle: dict[str, list[str]] | None = None,
                 *, force_ifb: bool = False, fail_on_load: bool = False) -> None:
        super().__init__(model, fail_on_load=fail_on_load)
        self.entry = entry
        self.oracle = oracle or {}
        self.ifb = entry.ifb or force_ifb
        self._counters = {"matched_tokens": 0, "reused_tokens": 0, "hit_sequences": 0, "admitted_sequences": 0}
        self._sched = {"decode_steps": 0, "step_tokens": 0, "queued": 0}

    def native_generate(self, messages: list[dict[str, Any]], max_tokens: int,
                        sampling: dict[str, Any]) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        self._sched["decode_steps"] += 8
        self._sched["step_tokens"] += 24
        ms = self.latency_ms(index)
        return {"ttft_s": ms / 1000.0, "prompt_time_s": ms / 4000.0, "decode_tps": 100.0 + index % 7,
                "generated_tokens": 32, "decoded_tokens": 31, "tokens": 32}

    def served_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        messages = body["messages"]
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in messages)
        self._counters["admitted_sequences"] += 1
        if len(messages) > 2:
            self._counters["hit_sequences"] += 1
            self._counters["matched_tokens"] += prompt_tokens
            self._counters["reused_tokens"] += (prompt_tokens * 3) // 4
        names: list[str] = []
        if body.get("tools"):
            phrase = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            names = list(self.oracle.get(phrase, []))
            if zlib.crc32(f"{self.model}|{phrase}".encode()) % 5 == 0:
                names = ["web_search"]
        ms = self.latency_ms(index)
        return {"ttft_s": ms / 1000.0, "decode_tps": 90.0 + index % 5, "total_s": ms / 500.0,
                "completion_tokens": 32, "tokens": 32, "text": f"reply {index}", "tool_names": names}

    def cache_counters(self) -> dict[str, Any] | None:
        return dict(self._counters) if self.ifb else None

    def scheduling_metrics(self) -> dict[str, Any] | None:
        return dict(self._sched) if self.ifb else None


@register
class LlmSuite(Suite):
    name = "llm"
    default_models = tuple(e.label for e in LLM_ENTRIES)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--tool-cases", type=Path, default=DEFAULT_TOOL_CASES,
                            help="JSONL of tool-call cases for the F1 case")
        parser.add_argument("--llm-cache-dir", default="", help="Edge-LLM engine build cache directory")
        parser.add_argument("--llm-ifb", action="store_true",
                            help="enable in-flight batching for every model so cache and scheduling counters exist")

    def _cases(self, ctx: RunContext) -> list[dict[str, Any]]:
        cached = ctx.extras.get("llm_tool_cases")
        if cached is None:
            cached = stratified_cases(load_tool_cases(ctx.args.tool_cases), TOOL_CASE_COUNT, seed=ctx.seed)
            ctx.extras["llm_tool_cases"] = cached
        return cached

    def create_backend(self, ctx: RunContext, model: str) -> Backend:
        entry = llm_entry(model)
        force_ifb = bool(ctx.args.llm_ifb)
        if ctx.fake:
            oracle = {c["phrase"]: [call["tool"] for call in c.get("expected_calls") or []] for c in self._cases(ctx)}
            return FakeLLMBackend(model, entry, oracle, force_ifb=force_ifb)
        return EdgeLlmBackend(entry, ctx.engine_kwargs(), cache_dir=ctx.args.llm_cache_dir, force_ifb=force_ifb)

    def run_model(self, ctx, model, backend, loaded):
        cases = (
            ("native", lambda: self._native(ctx, backend)),
            ("served", lambda: self._served(ctx, backend)),
            ("kv_reuse", lambda: self._kv_reuse(ctx, backend)),
            ("tool_f1", lambda: self._tool_f1(ctx, backend)),
        )
        for case, thunk in cases:
            yield from _isolated(ctx, self.name, model, case, thunk)

    @staticmethod
    def _native(ctx: RunContext, backend: Any) -> dict[str, Any]:
        messages = [{"role": "user", "content": DECODE_PROMPT}]
        snapshot: dict[str, Any] = {}
        m = ctx.measure(lambda: backend.native_generate(messages, NATIVE_MAX_TOKENS, ctx.sampling()),
                        after_warmup=lambda: snapshot.update(before=backend.scheduling_metrics()))
        delta = scheduling_delta(snapshot.get("before"), backend.scheduling_metrics())
        res = m["results"]
        return {
            "ttft_s": percentiles(r["ttft_s"] for r in res),
            "prompt_time_s": percentiles(r["prompt_time_s"] for r in res),
            "decode_tps": percentiles(r["decode_tps"] for r in res),
            "generated_tokens": percentiles(r["generated_tokens"] for r in res),
            "decoded_tokens": percentiles(r["decoded_tokens"] for r in res),
            "scheduling_delta": delta,
            "acceptance_length": acceptance_length(delta),
            **hw_fields(m),
        }

    @staticmethod
    def _served(ctx: RunContext, backend: Any) -> dict[str, Any]:
        body = chat_body(ctx, [{"role": "user", "content": DECODE_PROMPT}], SERVED_MAX_TOKENS)
        m = ctx.measure(lambda: backend.served_chat(dict(body)))
        res = m["results"]
        return {
            "ttft_s": percentiles(r["ttft_s"] for r in res),
            "decode_tps": percentiles(r["decode_tps"] for r in res),
            **hw_fields(m),
        }

    @staticmethod
    def _kv_reuse(ctx: RunContext, backend: Any) -> dict[str, Any]:
        history: list[dict[str, Any]] = [{"role": "system", "content": KV_SYSTEM_PROMPT}]
        counters_before = backend.cache_counters()
        sched_before = backend.scheduling_metrics()
        turn_ttft: list[float | None] = []
        for turn in KV_USER_TURNS:
            history.append({"role": "user", "content": turn})
            out = backend.served_chat(chat_body(ctx, list(history), KV_TURN_MAX_TOKENS))
            turn_ttft.append(out["ttft_s"])
            history.append({"role": "assistant", "content": out["text"]})
        counters_after = backend.cache_counters()
        return {
            "turns": len(KV_USER_TURNS),
            "turn_ttft_s": turn_ttft,
            **kv_reuse_delta(counters_before, counters_after),
            "counters_before": counters_before,
            "counters_after": counters_after,
            "scheduling_delta": scheduling_delta(sched_before, backend.scheduling_metrics()),
        }

    def _tool_f1(self, ctx: RunContext, backend: Any) -> dict[str, Any]:
        cases = self._cases(ctx)
        tools = _tool_definitions(cases)
        scores = []
        for case in cases:
            messages = [{"role": "system", "content": TOOL_SYSTEM_PROMPT},
                        {"role": "user", "content": case["phrase"]}]
            out = backend.served_chat(chat_body(ctx, messages, TOOL_MAX_TOKENS, tools))
            scores.append({**score_tool_case(case, out["tool_names"]), "group": case["group"]})
        by_group = {}
        for group in sorted({s["group"] for s in scores}):
            by_group[group] = aggregate_f1([s for s in scores if s["group"] == group])["f1_macro"]
        return {
            "n_cases": len(cases),
            "case_ids": [c["id"] for c in cases],
            **aggregate_f1(scores),
            "by_group": by_group,
        }


# --------------------------------------------------------------------------- vlm suite

VLM_MODELS = (
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
    "nvidia/Nemotron-3.5-Bolt-E4B-BF16",
    "Qwen/Qwen3.5-4B",
)
IMAGE_WIDTH = 672
IMAGE_HEIGHT = 960
VLM_MAX_TOKENS = 48
VLM_MAX_IMAGE_TOKENS = 2048
VLM_MODES = ("json_unconstrained", "regex_guided")
VLM_REGEX = r'\{"kind": "(cabin|code|other)", "count": [0-9]{1,2}\}'
VLM_PROMPT = (
    "Classify the image as cabin (a car interior seat layout), code (a square matrix code) or other, "
    "and count the distinct dark blocks or seats you can see (0 to 99). "
    'Reply with only JSON of the form {"kind": "cabin|code|other", "count": <integer>}.'
)
_IMAGE_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
Rect = tuple[int, int, int, int, tuple[int, int, int]]


def _png_chunk(tag: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)


def render_png(width: int, height: int, background: tuple[int, int, int], rects: list[Rect]) -> bytes:
    """An 8-bit RGB PNG of ``rects`` ``(x0, y0, x1, y1, rgb)`` painted in order over ``background``."""
    raw = bytearray()
    for y in range(height):
        row = bytearray(bytes(background) * width)
        for x0, y0, x1, y1, rgb in rects:
            if y0 <= y < y1:
                row[3 * x0:3 * x1] = bytes(rgb) * (x1 - x0)
        raw.append(0)
        raw += row
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"".join((b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", header),
                    _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6)), _png_chunk(b"IEND", b"")))


def cabin_png() -> bytes:
    """A top-down cabin: dashboard, two front seats, a rear bench of three seats; seat blocks are dark."""
    cabin = (214, 218, 224)
    rects: list[Rect] = [(60, 40, 612, 920, cabin), (60, 40, 612, 150, (70, 74, 82))]
    for x0 in (120, 392):
        rects.append((x0, 230, x0 + 160, 430, (28, 52, 120)))
    for x0 in (112, 256, 400):
        rects.append((x0, 600, x0 + 120, 780, (160, 40, 40)))
    return render_png(IMAGE_WIDTH, IMAGE_HEIGHT, (245, 245, 245), rects)


def qr_png() -> bytes:
    """A 21x21 module code with three finder patterns and seeded pseudo-random data modules."""
    module, grid = 28, 21
    ox, oy = (IMAGE_WIDTH - grid * module) // 2, (IMAGE_HEIGHT - grid * module) // 2
    black, white = (0, 0, 0), (255, 255, 255)
    rects: list[Rect] = [(ox, oy, ox + grid * module, oy + grid * module, white)]

    def cell(cx: int, cy: int, size: int, rgb: tuple[int, int, int]) -> None:
        rects.append((ox + cx * module, oy + cy * module, ox + (cx + size) * module, oy + (cy + size) * module, rgb))

    finders = ((0, 0), (grid - 7, 0), (0, grid - 7))

    def in_finder(cx: int, cy: int) -> bool:
        return any(fx - 1 <= cx <= fx + 7 and fy - 1 <= cy <= fy + 7 for fx, fy in finders)

    rng = random.Random(7)
    for cy in range(grid):
        for cx in range(grid):
            if not in_finder(cx, cy) and rng.random() < 0.5:
                cell(cx, cy, 1, black)
    for fx, fy in finders:
        cell(fx, fy, 7, black)
        cell(fx + 1, fy + 1, 5, white)
        cell(fx + 2, fy + 2, 3, black)
    return render_png(IMAGE_WIDTH, IMAGE_HEIGHT, white, rects)


@dataclass(frozen=True)
class VlmImage:
    name: str
    mime: str
    data: bytes

    def data_uri(self) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode('ascii')}"


def load_vlm_images(image_dir: Path | str | None) -> list[VlmImage]:
    """Fixture images from ``image_dir`` (png/jpg, sorted by name), else the two synthetic images."""
    if image_dir is None:
        return [VlmImage("cabin", "image/png", cabin_png()), VlmImage("qr", "image/png", qr_png())]
    files = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"no image fixtures (png/jpg) in {image_dir}")
    return [VlmImage(p.stem, _IMAGE_SUFFIXES[p.suffix.lower()], p.read_bytes()) for p in files]


def check_vlm_output(text: str | None, pattern: str) -> dict[str, bool]:
    """``json_valid``: parses to an object after stripping a code fence; ``regex_match``: the whole output matches."""
    body = (text or "").strip()
    unfenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", body).strip()
    try:
        json_valid = isinstance(json.loads(unfenced), dict)
    except ValueError:
        json_valid = False
    return {"json_valid": json_valid, "regex_match": bool(body) and re.fullmatch(pattern, body) is not None}


def vlm_body(ctx: RunContext, image: VlmImage, mode: str) -> dict[str, Any]:
    """A served-path request: one image as a data URI plus the prompt; guided mode adds regex + jump-forward."""
    content = [{"type": "image_url", "image_url": {"url": image.data_uri()}},
               {"type": "text", "text": VLM_PROMPT}]
    body = chat_body(ctx, [{"role": "user", "content": content}], VLM_MAX_TOKENS)
    if mode == "regex_guided":
        body["guided_decoding"] = {"regex": VLM_REGEX, "jump_forward": True}
    return body


class EdgeVlmBackend(EdgeLlmBackend):
    """A real Edge-LLM ``LLM`` for a vision-language model, driven through the served chat layer."""

    def __init__(self, model: str, engine_kwargs: dict[str, Any], *, cache_dir: str = "") -> None:
        super().__init__(LlmEntry(model, model), engine_kwargs, cache_dir=cache_dir)
        kw: dict[str, Any] = {
            **engine_kwargs,
            "max_input_len": LLM_MAX_INPUT_LEN,
            "max_batch_size": 1,
            "max_kv_cache_capacity": LLM_MAX_KV_CACHE_CAPACITY,
            "max_image_tokens": VLM_MAX_IMAGE_TOKENS,
            "max_image_tokens_per_image": VLM_MAX_IMAGE_TOKENS,
        }
        if cache_dir:
            kw["cache_dir"] = cache_dir
        self._kwargs = kw


class FakeVlmBackend(FakeBackend):
    """Deterministic stand-in: guided output always matches; free output is sometimes fenced or prose."""

    def served_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        good = f'{{"kind": "cabin", "count": {index % 9}}}'
        if "guided_decoding" in body:
            text = good
        else:
            text = (good, f"```json\n{good}\n```", good, "I see some seats.")[index % 4]
        ms = self.latency_ms(index)
        return {"ttft_s": ms / 2000.0, "total_s": ms / 1000.0, "completion_tokens": 16, "tokens": 16,
                "text": text, "vit_ms": None, "forced_tokens": None}


@register
class VlmSuite(Suite):
    name = "vlm"
    default_models = VLM_MODELS

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--image-dir", type=Path, default=None,
                            help="directory of png/jpg fixtures used instead of the synthetic images")
        parser.add_argument("--vlm-cache-dir", default="", help="Edge-LLM engine build cache directory for vlm models")

    def create_backend(self, ctx: RunContext, model: str) -> Backend:
        if ctx.fake:
            return FakeVlmBackend(model)
        return EdgeVlmBackend(model, ctx.engine_kwargs(), cache_dir=ctx.args.vlm_cache_dir)

    @staticmethod
    def _images(ctx: RunContext) -> list[VlmImage]:
        cached = ctx.extras.get("vlm_images")
        if cached is None:
            cached = load_vlm_images(ctx.args.image_dir)
            ctx.extras["vlm_images"] = cached
        return cached

    def prepare(self, ctx: RunContext) -> None:
        self._images(ctx)

    def run_model(self, ctx, model, backend, loaded):
        for image in self._images(ctx):
            for mode in VLM_MODES:
                yield from _isolated(ctx, self.name, model, f"{mode}/{image.name}",
                                     lambda image=image, mode=mode: self._case(ctx, backend, image, mode))

    @staticmethod
    def _case(ctx: RunContext, backend: Any, image: VlmImage, mode: str) -> dict[str, Any]:
        body = vlm_body(ctx, image, mode)
        m = ctx.measure(lambda: backend.served_chat(dict(body)))
        res = m["results"]
        checks = [check_vlm_output(r.get("text"), VLM_REGEX) for r in res]
        n = len(checks)
        forced = [r["forced_tokens"] for r in res if r.get("forced_tokens") is not None]
        done = sum(r["completion_tokens"] or 0 for r in res if r.get("forced_tokens") is not None)
        return {
            "mode": mode,
            "image": image.name,
            "total_ms": percentiles(None if r["total_s"] is None else r["total_s"] * 1000.0 for r in res),
            "ttft_ms": percentiles(None if r["ttft_s"] is None else r["ttft_s"] * 1000.0 for r in res),
            "vit_ms": percentiles(r.get("vit_ms") for r in res),
            "forced_token_ratio": sum(forced) / done if forced and done > 0 else None,
            "validity": {
                "n": n,
                "json_valid_rate": sum(c["json_valid"] for c in checks) / n if n else None,
                "regex_match_rate": sum(c["regex_match"] for c in checks) / n if n else None,
            },
            **hw_fields(m),
        }


# --------------------------------------------------------------------------- audio helpers

OMNI_SAMPLE_RATE = 24000
PCM_SAMPLE_FORMAT = "pcm_s16le"
ASR_SAMPLE_RATE = 16000
SYNTHETIC_CLIP_S = 2.0
SYNTHETIC_TONE_HZ = 440.0


def rtfx(audio_s: float | None, wall_s: float | None) -> float | None:
    """Audio seconds produced (or consumed) per wall second; None when either side is unknown."""
    if audio_s is None or wall_s is None or wall_s <= 0:
        return None
    return audio_s / wall_s


def pcm_seconds(nbytes: int, rate: int = OMNI_SAMPLE_RATE, *, width: int = 2, channels: int = 1) -> float:
    return nbytes / (width * channels * rate)


def levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Edit distance (insert, delete, substitute) between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w']+", " ", text.lower()).split()


def wer(reference: str, hypothesis: str) -> float | None:
    """Word error rate after lowercasing and dropping punctuation; None without a reference."""
    ref = _words(reference)
    if not ref:
        return None
    return levenshtein(ref, _words(hypothesis)) / len(ref)


def cer(reference: str, hypothesis: str) -> float | None:
    """Character error rate over the normalised word stream; None without a reference."""
    ref = " ".join(_words(reference))
    if not ref:
        return None
    return levenshtein(ref, " ".join(_words(hypothesis))) / len(ref)


@dataclass(frozen=True)
class WavData:
    pcm: bytes
    rate: int
    channels: int
    width: int

    @property
    def duration_s(self) -> float:
        return pcm_seconds(len(self.pcm), self.rate, width=self.width, channels=self.channels)


def wav_bytes(pcm: bytes, rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def write_wav(path: Path | str, pcm: bytes, rate: int, channels: int = 1) -> None:
    Path(path).write_bytes(wav_bytes(pcm, rate, channels))


def _read_wave(handle: Any) -> WavData:
    with wave.open(handle, "rb") as w:
        return WavData(w.readframes(w.getnframes()), w.getframerate(), w.getnchannels(), w.getsampwidth())


def read_wav_bytes(data: bytes) -> WavData:
    return _read_wave(io.BytesIO(data))


def read_wav(path: Path | str) -> WavData:
    return _read_wave(str(path))


@dataclass(frozen=True)
class WavClip:
    """One ASR input: the whole WAV file as bytes, its duration and an optional reference transcript."""

    name: str
    data: bytes
    duration_s: float
    reference: str | None


def synthetic_clips() -> list[WavClip]:
    """A tone and silence at 16 kHz mono; they have no transcript, so their WER is None."""
    count = int(ASR_SAMPLE_RATE * SYNTHETIC_CLIP_S)
    tone = struct.pack(f"<{count}h", *(
        int(9000 * math.sin(2 * math.pi * SYNTHETIC_TONE_HZ * i / ASR_SAMPLE_RATE)) for i in range(count)))
    silence = bytes(count * 2)
    return [WavClip(name, wav_bytes(pcm, ASR_SAMPLE_RATE), SYNTHETIC_CLIP_S, None)
            for name, pcm in (("synthetic_tone", tone), ("synthetic_silence", silence))]


def load_wav_dir(wav_dir: Path | str) -> list[WavClip]:
    """``*.wav`` files sorted by name; ``<name>.txt`` beside one is its reference transcript."""
    root = Path(wav_dir)
    files = sorted(p for p in root.iterdir() if p.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"no wav fixtures in {root}")
    clips = []
    for path in files:
        ref_path = path.with_suffix(".txt")
        reference = ref_path.read_text(encoding="utf-8").strip() if ref_path.is_file() else ""
        data = path.read_bytes()
        clips.append(WavClip(path.stem, data, read_wav_bytes(data).duration_s, reference or None))
    return clips


# --------------------------------------------------------------------------- omni suite

OMNI_DEFAULT_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
OMNI_MAX_TOKENS = 96
OMNI_PROMPT = "In two short sentences, tell the driver how to switch on the rear window defroster."


def _audio_params_kwargs(sampling: dict[str, Any]) -> dict[str, Any]:
    """Greedy talker settings that follow the run's sampling temperature."""
    return {"talker_temperature": float(sampling["temperature"]), "talker_top_k": 1}


class EdgeOmniBackend(Backend):
    """A real Edge-LLM ``LLM`` driven through ``generate_stream_with_audio`` (text interleaved with PCM)."""

    def __init__(self, model: str, engine_kwargs: dict[str, Any], *, cache_dir: str = "") -> None:
        self.model = model
        kw: dict[str, Any] = {
            **engine_kwargs,
            "max_input_len": LLM_MAX_INPUT_LEN,
            "max_batch_size": 1,
            "max_kv_cache_capacity": LLM_MAX_KV_CACHE_CAPACITY,
        }
        if cache_dir:
            kw["cache_dir"] = cache_dir
        self._kwargs = kw
        self._llm: Any = None
        self._sampling_cls: Any = None
        self._audio_cls: Any = None
        self._clock: Callable[[], float] = time.perf_counter

    def load(self) -> Any:
        from tensorrt_edgellm.server.runtime.engine import (
            LLM,
            AudioParams,
            SamplingParams,
        )

        self._sampling_cls = SamplingParams
        self._audio_cls = AudioParams
        self._llm = LLM(self.model, **self._kwargs)
        return self

    def close(self) -> None:
        llm, self._llm = self._llm, None
        if llm is not None:
            llm.close()

    def generate(self, prompt: str, max_tokens: int, sampling: dict[str, Any]) -> dict[str, Any]:
        params = self._sampling_cls(**sampling, max_tokens=max_tokens)
        audio = self._audio_cls(**_audio_params_kwargs(sampling))
        messages = [{"role": "user", "content": prompt}]
        started = self._clock()
        first_audio = first_text = last_text = None
        pcm_bytes = tokens = 0
        pieces: list[str] = []
        stream = self._llm.generate_stream_with_audio(messages, params, audio_params=audio)
        try:
            for delta in stream:
                now = self._clock()
                chunk = getattr(delta, "audio_bytes", None)
                if chunk:
                    first_audio = first_audio if first_audio is not None else now
                    pcm_bytes += len(chunk)
                    continue
                ids = getattr(delta, "token_ids", None) or []
                piece = getattr(delta, "text", "") or ""
                if piece or ids:
                    first_text = first_text if first_text is not None else now
                    last_text = now
                    tokens += len(ids)
                    pieces.append(piece)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        total = self._clock() - started
        text_tps = None
        if first_text is not None and last_text is not None and last_text > first_text and tokens > 1:
            text_tps = (tokens - 1) / (last_text - first_text)
        return {
            "ttfa_s": None if first_audio is None else first_audio - started,
            "ttft_s": None if first_text is None else first_text - started,
            "total_s": total,
            "audio_s": pcm_seconds(pcm_bytes),
            "pcm_bytes": pcm_bytes,
            "text_tokens": tokens,
            "text_tps": text_tps,
            "text": "".join(pieces),
            "tokens": tokens,
        }


class FakeOmniBackend(FakeBackend):
    """Deterministic stand-in with plausible shapes: audio first, text rate fixed."""

    def generate(self, prompt: str, max_tokens: int, sampling: dict[str, Any]) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        ms = self.latency_ms(index)
        audio_s = 2.0 + (index % 3) * 0.25
        total_s = ms / 100.0
        tokens = 24
        return {"ttfa_s": ms / 1000.0, "ttft_s": ms / 2000.0, "total_s": total_s, "audio_s": audio_s,
                "pcm_bytes": int(audio_s * OMNI_SAMPLE_RATE) * 2, "text_tokens": tokens,
                "text_tps": 40.0 + index % 5, "text": "fake reply", "tokens": tokens}


@register
class OmniSuite(Suite):
    name = "omni"
    default_models = (OMNI_DEFAULT_MODEL,)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--omni-model", default=OMNI_DEFAULT_MODEL,
                            help="Omni model id or a local checkpoint path")
        parser.add_argument("--omni-cache-dir", default="", help="Edge-LLM engine build cache directory for omni")

    def roster(self, ctx: RunContext) -> list[str]:
        override = getattr(ctx.args, "models", None)
        return list(override) if override else [ctx.args.omni_model]

    def create_backend(self, ctx: RunContext, model: str) -> Backend:
        if ctx.fake:
            return FakeOmniBackend(model)
        return EdgeOmniBackend(model, ctx.engine_kwargs(), cache_dir=ctx.args.omni_cache_dir)

    def run_model(self, ctx, model, backend, loaded):
        sampling = ctx.sampling()
        m = ctx.measure(lambda: backend.generate(OMNI_PROMPT, OMNI_MAX_TOKENS, sampling))
        res = m["results"]
        yield "stream", {
            "ttfa_ms": percentiles(None if r["ttfa_s"] is None else r["ttfa_s"] * 1000.0 for r in res),
            "ttft_ms": percentiles(None if r["ttft_s"] is None else r["ttft_s"] * 1000.0 for r in res),
            "rtfx": percentiles(rtfx(r["audio_s"], r["total_s"]) for r in res),
            "text_tps": percentiles(r["text_tps"] for r in res),
            "text_tokens": percentiles(r["text_tokens"] for r in res),
            "audio_s": percentiles(r["audio_s"] for r in res),
            "sample_rate": OMNI_SAMPLE_RATE,
            "sample_format": PCM_SAMPLE_FORMAT,
            "pcm_aligned": all(r["pcm_bytes"] % 2 == 0 for r in res),
            "audio_deterministic": False,
            **hw_fields(m),
        }


# --------------------------------------------------------------------------- asr suite

ASR_MODELS = ("Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B")
NEMOTRON_BIN = "nemotron_asr_inference"
NEMOTRON_LABEL = "nemotron-asr-bundle"
NEMOTRON_TIMEOUT_S = 900.0
CUDA_STT_LABEL = "cuda-stt"
CUDA_STT_TIMEOUT_S = 120.0
RAW_OUTPUT_LIMIT = 4000
_NUMBER_LINE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _./()%-]*?)\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?:ms|us|s|x|%)?\s*$")


class _MemoryUpload:
    """The slice of a Starlette ``UploadFile`` that ``OpenAIServingTranscription.transcribe`` uses."""

    def __init__(self, data: bytes, filename: str) -> None:
        self._data = data
        self.filename = filename

    async def read(self, size: int = -1) -> bytes:
        return self._data if size < 0 else self._data[:size]


class EdgeAsrBackend(Backend):
    """An Edge-LLM ``LLM`` with an audio encoder, driven through the transcription serving layer."""

    def __init__(self, model: str, engine_kwargs: dict[str, Any], *, cache_dir: str = "") -> None:
        self.model = model
        kw: dict[str, Any] = {
            **engine_kwargs,
            "max_input_len": LLM_MAX_INPUT_LEN,
            "max_batch_size": 1,
            "max_kv_cache_capacity": LLM_MAX_KV_CACHE_CAPACITY,
        }
        if cache_dir:
            kw["cache_dir"] = cache_dir
        self._kwargs = kw
        self._llm: Any = None
        self._client: Any = None
        self._serving: Any = None
        self._loop = asyncio.new_event_loop()

    def load(self) -> Any:
        from tensorrt_edgellm.server.api.serving_audio import OpenAIServingTranscription
        from tensorrt_edgellm.server.config import ApiConfig
        from tensorrt_edgellm.server.runtime.engine import LLM
        from tensorrt_edgellm.server.runtime.engine_client import EngineClient

        self._llm = LLM(self.model, **self._kwargs)
        self._client = EngineClient(self._llm, ApiConfig(served_model_name=self.model))
        self._serving = OpenAIServingTranscription(self._client)
        return self

    def close(self) -> None:
        client, llm = self._client, self._llm
        self._client = self._serving = self._llm = None
        try:
            if client is not None:
                self._loop.run_until_complete(client.close())
            elif llm is not None:
                llm.close()
        finally:
            if not self._loop.is_closed():
                self._loop.close()

    def transcribe(self, clip: WavClip, sampling: dict[str, Any]) -> dict[str, Any]:
        upload = _MemoryUpload(clip.data, f"{clip.name}.wav")
        started = time.perf_counter()
        response = self._loop.run_until_complete(
            self._serving.transcribe(upload, temperature=float(sampling["temperature"])))
        return {"latency_s": time.perf_counter() - started, "text": response.text,
                "language": getattr(response, "language", None)}


class FakeAsrBackend(FakeBackend):
    """Deterministic stand-in: echoes the reference, dropping its last word for half of the model names."""

    def transcribe(self, clip: WavClip, sampling: dict[str, Any]) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        if clip.reference is None:
            text = "fake transcript"
        else:
            words = clip.reference.split()
            drop = len(words) > 1 and zlib.crc32(self.model.encode("utf-8")) % 2 == 1
            text = " ".join(words[:-1] if drop else words)
        return {"latency_s": self.latency_ms(index) / 1000.0, "text": text, "language": "English"}


def post_wav(url: str, data: bytes, timeout_s: float = CUDA_STT_TIMEOUT_S) -> str:
    """POST one WAV body to ``url`` with urllib; returns ``text`` from a JSON reply, else the plain body."""
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("cuda-stt url must be http or https")
    import urllib.request

    request = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "audio/wav"})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        body = response.read().decode("utf-8", "replace")
    try:
        parsed = json.loads(body)
    except ValueError:
        return body.strip()
    if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
        return parsed["text"]
    return body.strip()


class UrlSttBackend(Backend):
    """An already running speech-to-text service reached over HTTP; the baseline, not an Edge-LLM model."""

    def __init__(self, url: str) -> None:
        self.url = url

    def transcribe(self, clip: WavClip, sampling: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        text = post_wav(self.url, clip.data)
        return {"latency_s": time.perf_counter() - started, "text": text, "language": None}


def parse_nemotron_output(text: str) -> dict[str, float] | None:
    """Numeric fields from a JSON object (whole output or last JSON line) or ``name: value`` lines."""
    def numbers(obj: Any) -> dict[str, float]:
        flat = _flatten(obj) if isinstance(obj, dict) else {}
        return {k: float(v) for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    stripped = text.strip()
    candidates = [stripped, *reversed([ln.strip() for ln in stripped.splitlines() if ln.strip().startswith("{")])]
    for candidate in candidates:
        try:
            found = numbers(json.loads(candidate))
        except ValueError:
            continue
        if found:
            return found
    found = {}
    for line in stripped.splitlines():
        match = _NUMBER_LINE.match(line)
        if match:
            found[re.sub(r"[^a-z0-9]+", "_", match.group(1).lower()).strip("_")] = float(match.group(2))
    return found or None


def run_nemotron_benchmark(bundle: Path | str) -> tuple[str, dict[str, Any], str | None]:
    """Run ``nemotron_asr_inference --benchmark`` inside ``bundle``; returns ``(status, metrics, error)``.

    The raw output (truncated) is always kept.
    """
    root = Path(bundle)
    exe = root / NEMOTRON_BIN
    cmd = [str(exe.resolve()) if exe.is_file() else NEMOTRON_BIN, "--benchmark"]
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=NEMOTRON_TIMEOUT_S, check=False,
                              cwd=str(root), errors="replace")
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return STATUS_ERROR, {"command": cmd, "raw_output": partial[:RAW_OUTPUT_LIMIT]}, _describe(exc)
    except OSError as exc:
        return STATUS_ERROR, {"command": cmd}, _describe(exc)
    wall_s = time.perf_counter() - started
    raw = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    parsed = parse_nemotron_output(proc.stdout or "")
    metrics: dict[str, Any] = {"command": cmd, "returncode": proc.returncode, "wall_s": wall_s, "parsed": parsed}
    metrics["raw_output"] = raw.strip()[:RAW_OUTPUT_LIMIT]
    if proc.returncode != 0:
        return STATUS_ERROR, metrics, f"exit code {proc.returncode}"
    return STATUS_OK, metrics, None


@register
class AsrSuite(Suite):
    name = "asr"
    default_models = ASR_MODELS

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--wav-dir", type=Path, default=None,
                            help="directory of .wav fixtures; <name>.txt beside one is its reference transcript")
        parser.add_argument("--nemotron-asr-bundle", type=Path, default=None,
                            help="Nemotron ASR bundle directory; runs nemotron_asr_inference --benchmark")
        parser.add_argument("--cuda-stt-url", default=None,
                            help="URL of a running speech-to-text service used as a baseline")
        parser.add_argument("--asr-cache-dir", default="", help="Edge-LLM engine build cache directory for asr")

    @staticmethod
    def _clips(ctx: RunContext) -> list[WavClip]:
        cached = ctx.extras.get("asr_clips")
        if cached is None:
            cached = load_wav_dir(ctx.args.wav_dir) if ctx.args.wav_dir else synthetic_clips()
            ctx.extras["asr_clips"] = cached
        return cached

    def prepare(self, ctx: RunContext) -> None:
        self._clips(ctx)

    def create_backend(self, ctx: RunContext, model: str) -> Backend:
        if ctx.fake:
            return FakeAsrBackend(model)
        return EdgeAsrBackend(model, ctx.engine_kwargs(), cache_dir=ctx.args.asr_cache_dir)

    def run_model(self, ctx, model, backend, loaded):
        for clip in self._clips(ctx):
            try:
                metrics = self._case(ctx, backend, clip)
            except Exception as exc:  # noqa: BLE001 - one clip failing must not skip the others
                ctx.writer.add_row(self.name, model, clip.name, status=STATUS_ERROR, error=_describe(exc))
                continue
            yield clip.name, metrics

    @staticmethod
    def _case(ctx: RunContext, backend: Any, clip: WavClip) -> dict[str, Any]:
        sampling = ctx.sampling()
        m = ctx.measure(lambda: backend.transcribe(clip, sampling))
        res = m["results"]
        hypothesis = res[0]["text"] if res else ""
        has_reference = clip.reference is not None
        return {
            "duration_s": clip.duration_s,
            "latency_ms": percentiles(r["latency_s"] * 1000.0 for r in res),
            "rtfx": percentiles(rtfx(clip.duration_s, r["latency_s"]) for r in res),
            "has_reference": has_reference,
            "wer": wer(clip.reference, hypothesis) if has_reference else None,
            "cer": cer(clip.reference, hypothesis) if has_reference else None,
            "hypothesis": hypothesis,
            "language": res[0].get("language") if res else None,
            **hw_fields(m),
        }

    def finish(self, ctx: RunContext) -> None:
        for label, step in ((NEMOTRON_LABEL, self._nemotron), (CUDA_STT_LABEL, self._cuda_stt)):
            try:
                step(ctx)
            except Exception as exc:  # noqa: BLE001 - one baseline failing must not stop the other
                ctx.writer.add_row("asr", label, "baseline", status=STATUS_ERROR, error=_describe(exc))

    @staticmethod
    def _nemotron(ctx: RunContext) -> None:
        bundle = ctx.args.nemotron_asr_bundle
        if bundle is None:
            ctx.writer.add_row("asr", NEMOTRON_LABEL, "benchmark", status=STATUS_SKIPPED,
                               error="--nemotron-asr-bundle not given")
            return
        if ctx.fake:
            base = 10.0 + (zlib.crc32(NEMOTRON_LABEL.encode("utf-8")) % 4000) / 100.0
            metrics = {"command": [NEMOTRON_BIN, "--benchmark"], "returncode": 0, "wall_s": 0.0,
                       "parsed": {"latency_ms": base, "rtfx": 1000.0 / base}}
            ctx.writer.add_row("asr", NEMOTRON_LABEL, "benchmark", metrics)
            return
        status, metrics, error = run_nemotron_benchmark(bundle)
        ctx.writer.add_row("asr", NEMOTRON_LABEL, "benchmark", metrics, status=status, error=error)

    def _cuda_stt(self, ctx: RunContext) -> None:
        url = ctx.args.cuda_stt_url
        if not url:
            ctx.writer.add_row("asr", CUDA_STT_LABEL, "baseline", status=STATUS_SKIPPED,
                               error="--cuda-stt-url not given")
            return
        clips = ctx.extras.get("asr_clips")
        if clips is None:
            ctx.writer.add_row("asr", CUDA_STT_LABEL, "baseline", status=STATUS_ERROR,
                               error="no audio inputs were loaded")
            return
        backend = FakeAsrBackend(CUDA_STT_LABEL) if ctx.fake else UrlSttBackend(url)
        for clip in clips:
            try:
                ctx.writer.add_row("asr", CUDA_STT_LABEL, clip.name, self._case(ctx, backend, clip))
            except Exception as exc:  # noqa: BLE001 - one clip failing must not skip the others
                ctx.writer.add_row("asr", CUDA_STT_LABEL, clip.name, status=STATUS_ERROR, error=_describe(exc))


# --------------------------------------------------------------------------- tts suite

TTS_MODELS = (
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "UrocyonF/Qwen3-TTS-12Hz-1.7B-NVFP4",
)
TTS_PROMPTS = (
    "Turn left in two hundred meters onto Maple Street.",
    "Your destination is on the right, in five hundred meters.",
    "The cabin temperature is now set to twenty two degrees.",
    "Tire pressure is low on the rear left wheel. Please check it soon.",
    "Battery level is eighteen percent. The nearest charger is four kilometers ahead.",
    "Heavy traffic ahead. A faster route saves eleven minutes. Should I take it?",
    "Lane keeping assist is now active.",
    "Your phone is connected. Playing your driving playlist.",
    "Rain detected. Wipers are set to automatic.",
    "Please fasten your seat belt. The vehicle will move shortly.",
)


def _consume_audio(stream: Any, clock: Callable[[], float], started: float) -> dict[str, Any]:
    first = None
    pcm_bytes = 0
    try:
        for delta in stream:
            chunk = getattr(delta, "audio_bytes", None)
            if chunk:
                first = first if first is not None else clock()
                pcm_bytes += len(chunk)
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    return {"ttfa_s": None if first is None else first - started, "total_s": clock() - started,
            "audio_s": pcm_seconds(pcm_bytes), "pcm_bytes": pcm_bytes}


class EdgeTtsBackend(Backend):
    """A standalone Edge-LLM TTS runtime (``load_model`` picks ``TTS`` for qwen3_tts checkpoints)."""

    def __init__(self, model: str, engine_kwargs: dict[str, Any], *, cache_dir: str = "") -> None:
        self.model = model
        kw: dict[str, Any] = {
            **engine_kwargs,
            "max_input_len": LLM_MAX_INPUT_LEN,
            "max_batch_size": 1,
            "max_kv_cache_capacity": LLM_MAX_KV_CACHE_CAPACITY,
        }
        if cache_dir:
            kw["cache_dir"] = cache_dir
        self._kwargs = kw
        self._tts: Any = None
        self._audio_cls: Any = None
        self._clock: Callable[[], float] = time.perf_counter

    def load(self) -> Any:
        from tensorrt_edgellm.server.runtime.engine import AudioParams, load_model

        self._audio_cls = AudioParams
        self._tts = load_model(model=self.model, **self._kwargs)
        return self

    def close(self) -> None:
        tts, self._tts = self._tts, None
        if tts is not None:
            tts.close()

    def speak(self, text: str, sampling: dict[str, Any]) -> dict[str, Any]:
        audio = self._audio_cls(**_audio_params_kwargs(sampling))
        started = self._clock()
        return _consume_audio(self._tts.generate_speech_stream(text, audio), self._clock, started)


class FakeTtsBackend(FakeBackend):
    """Deterministic stand-in: audio length follows the text length."""

    def speak(self, text: str, sampling: dict[str, Any]) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        time.sleep(self.SLEEP_S)
        ms = self.latency_ms(index)
        audio_s = 0.06 * len(text)
        return {"ttfa_s": ms / 1000.0, "total_s": ms / 400.0, "audio_s": audio_s,
                "pcm_bytes": int(audio_s * OMNI_SAMPLE_RATE) * 2}


@register
class TtsSuite(Suite):
    name = "tts"
    default_models = TTS_MODELS

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--tts-cache-dir", default="", help="Edge-LLM engine build cache directory for tts")

    def create_backend(self, ctx: RunContext, model: str) -> Backend:
        if ctx.fake:
            return FakeTtsBackend(model)
        return EdgeTtsBackend(model, ctx.engine_kwargs(), cache_dir=ctx.args.tts_cache_dir)

    def run_model(self, ctx, model, backend, loaded):
        sampling = ctx.sampling()
        cursor = {"next": 0}

        def speak_next() -> dict[str, Any]:
            index = cursor["next"] % len(TTS_PROMPTS)
            cursor["next"] += 1
            return {**backend.speak(TTS_PROMPTS[index], sampling), "prompt_index": index}

        m = ctx.measure(speak_next, after_warmup=lambda: cursor.update(next=0))
        res = m["results"]
        yield "all", {
            "prompts": len(TTS_PROMPTS),
            "ttfa_ms": percentiles(None if r["ttfa_s"] is None else r["ttfa_s"] * 1000.0 for r in res),
            "rtfx": percentiles(rtfx(r["audio_s"], r["total_s"]) for r in res),
            "audio_s": percentiles(r["audio_s"] for r in res),
            "sample_rate": OMNI_SAMPLE_RATE,
            "sample_format": PCM_SAMPLE_FORMAT,
            "pcm_aligned": all(r["pcm_bytes"] % 2 == 0 for r in res),
            "audio_deterministic": False,
            **hw_fields(m),
        }
        for index, prompt in enumerate(TTS_PROMPTS):
            mine = [r for r in res if r["prompt_index"] == index]
            if not mine:
                continue
            ttfa = percentiles(None if r["ttfa_s"] is None else r["ttfa_s"] * 1000.0 for r in mine)["mean"]
            yield f"prompt_{index + 1:02d}", {
                "prompt": prompt,
                "n": len(mine),
                "ttfa_ms": ttfa,
                "rtfx": percentiles(rtfx(r["audio_s"], r["total_s"]) for r in mine)["mean"],
                "audio_s": mine[0]["audio_s"],
            }


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TensorRT Edge-LLM omni-stack benchmarks")
    ap.add_argument("--suite", choices=SUITE_CHOICES, default="all")
    ap.add_argument("--models", nargs="+", default=None, help="override the roster of each selected suite")
    ap.add_argument("--fake", action="store_true", help="deterministic stand-ins; reports are labelled Fake")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    ap.add_argument("--cache-max-gb", type=float, default=DEFAULT_CACHE_MAX_GB,
                    help="engine_cache_max_size_gb passed to every engine")
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="discarded calls before measuring")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help="measured calls per case")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    for suite in SUITES.values():
        suite.add_arguments(ap)
    return ap


def selected_suites(name: str) -> list[str]:
    return [s for s in SUITE_ORDER if s in SUITES] if name == "all" else [name]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.models and args.suite == "all":
        print("warning: --models applies to every selected suite", file=sys.stderr)
    run_id = new_run_id()
    prov = provenance(args.fake)
    writer = Writer(args.out_dir, run_id, prov)
    hw: dict[str, Any] = {"nvpmodel": None, "jetson_clocks": None, "idle_baseline_w": None}

    try:
        try:
            if not args.fake:
                hw.update(hw_state())
            sampler = make_sampler(args.fake)
            hw["idle_baseline_w"] = sampler.measure_idle_baseline()
        except Exception as exc:  # noqa: BLE001 - setup failure is recorded, the summary still gets written
            writer.add_row("harness", "-", "setup", status=STATUS_ERROR, error=_describe(exc))
        else:
            ctx = RunContext(provenance=prov, args=args, run_id=run_id, hw=hw, writer=writer, sampler=sampler)
            for name in selected_suites(args.suite):
                suite = SUITES.get(name)
                if suite is None:
                    writer.add_row(name, "-", "suite", status=STATUS_SKIPPED, error="suite not available")
                    writer.write_markdown()
                    continue
                run_suite(suite, ctx)
    finally:
        writer.write_markdown()
        writer.write_summary({
            "hw": hw,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        })
    if writer.rows and not any(r["status"] == STATUS_OK for r in writer.rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
