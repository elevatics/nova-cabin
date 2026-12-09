"""Shared ASR benchmark metrics (WER/CER), Thor GPU/RAM telemetry, and JSONL/CSV persistence."""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

log = logging.getLogger("asr.metrics")

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks" / "asr"

REFERENCE_SENTENCES: list[dict[str, str]] = [
    {
        "id": "nav_charger",
        "category": "Navigation / EV",
        "text": "Navigate to the nearest Tesla Supercharger in Palo Alto with at least eight available stalls.",
    },
    {
        "id": "climate_hvac",
        "category": "Cabin Control",
        "text": "Set the driver cabin temperature to seventy one degrees and turn on the seat warmer.",
    },
    {
        "id": "poi_coffee",
        "category": "POI Search",
        "text": "Find a specialty coffee shop along my route that is open now and has easy parking.",
    },
    {
        "id": "message_contact",
        "category": "Contacts / Messaging",
        "text": "Send a message to Priya Patel saying I am twelve minutes away on Highway 101.",
    },
    {
        "id": "calendar_brief",
        "category": "Day Brief",
        "text": "What is on my calendar after two thirty PM today and do I have time for lunch?",
    },
    {
        "id": "compound_route",
        "category": "Compound Request",
        "text": "Check the weather in San Francisco, add a stop at Whole Foods, and text Alex my ETA.",
    },
    {
        "id": "barge_cancel",
        "category": "Short Command",
        "text": "Cancel route guidance and mute navigation prompts.",
    },
    {
        "id": "cabin_vision",
        "category": "Cabin Vision",
        "text": "Check the back seat and tell me if anything was left behind.",
    },
    {
        "id": "numbers_alnum",
        "category": "Alphanumeric",
        "text": "Call four one five five five five zero one nine two or read flight UA two four seven.",
    },
    {
        "id": "deep_research",
        "category": "Research Query",
        "text": "Compare the charging speed and cold weather range of the Model Y Juniper and Rivian R2.",
    },
]

_PUNCT_RE = re.compile(r"[^\w\s']")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation (preserving apostrophes), and collapse whitespace."""
    cleaned = _PUNCT_RE.sub(" ", (text or "").lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _edit_distance(ref_seq: list[str] | str, hyp_seq: list[str] | str) -> int:
    n, m = len(ref_seq), len(hyp_seq)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = ref_seq[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp_seq[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer(reference: str, hypothesis: str) -> float | None:
    """Word Error Rate in [0, inf); None when reference is empty."""
    ref_words = normalize_text(reference).split()
    if not ref_words:
        return None
    hyp_words = normalize_text(hypothesis).split()
    return round(_edit_distance(ref_words, hyp_words) / len(ref_words), 4)


def compute_cer(reference: str, hypothesis: str) -> float | None:
    """Character Error Rate in [0, inf); None when reference is empty."""
    ref_chars = normalize_text(reference)
    if not ref_chars:
        return None
    hyp_chars = normalize_text(hypothesis)
    return round(_edit_distance(ref_chars, hyp_chars) / len(ref_chars), 4)


def _proc_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def ram_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = float(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 0.0


def sample_gpu_telemetry() -> dict[str, Any]:
    """Current GPU utilization %, GPU/process memory MB, and system available RAM GB."""
    gpu_util_pct: float | None = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            gpu_util_pct = float(out.splitlines()[0].strip())
    except Exception:  # noqa: BLE001
        gpu_util_pct = None

    gpu_mem_mb: float | None = None
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            alloc = max(torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
            gpu_mem_mb = round(alloc / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001
        gpu_mem_mb = None

    if not gpu_mem_mb:
        gpu_mem_mb = _proc_rss_mb()

    return {
        "gpu_util_pct": gpu_util_pct,
        "gpu_mem_mb": gpu_mem_mb,
        "ram_avail_gb": ram_available_gb(),
    }


def ensure_memory_headroom(min_avail_gb: float = 15.0, *, keep_models: tuple[str, ...] = ()) -> float:
    """Unload heavy Ollama models when available unified memory falls below ``min_avail_gb``."""
    avail = ram_available_gb()
    if avail <= 0 or avail >= min_avail_gb:
        return avail
    try:
        out = subprocess.check_output(["ollama", "ps"], text=True, timeout=3.0, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        return avail
    loaded = [line.split()[0] for line in out.splitlines()[1:] if line.strip()]
    # Unload largest non-required models first
    priority = ["qwen4:latest", "nemotron-3.5-lightning:latest", "bonsai-2:latest", "gemma4:e4b", "d3:4b"]
    candidates = [m for m in priority if m in loaded and m not in keep_models]
    candidates += [m for m in loaded if m not in candidates and m not in keep_models]
    for model in candidates:
        if ram_available_gb() >= min_avail_gb:
            break
        log.info("MemAvailable %.1f GiB < %.1f GiB; stopping Ollama model %s", ram_available_gb(), min_avail_gb, model)
        subprocess.run(["ollama", "stop", model], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ram_available_gb()


CSV_FIELDS = [
    "ts",
    "turn_id",
    "source",
    "model_id",
    "runtime",
    "aic_enabled",
    "vad_engine",
    "aic_enhance_model",
    "smart_turn_p",
    "audio_s",
    "first_partial_ms",
    "final_latency_ms",
    "e2e_turn_ms",
    "rtfx",
    "wer",
    "cer",
    "gpu_mem_mb",
    "gpu_util_pct",
    "ram_avail_gb",
    "reference",
    "transcript",
    "error",
]


class JsonlRecorder:
    """Appends turn results to ``benchmarks/asr/<session_id>.jsonl`` and summarizes runs."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            BENCH_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = BENCH_DIR / f"asr_{stamp}.jsonl"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.records: list[dict[str, Any]] = []

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        rec = dict(record)
        rec.setdefault("ts", time.time())
        self.records.append(rec)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def clear(self) -> None:
        self.records.clear()

    def summary(self) -> list[dict[str, Any]]:
        return summarize_records(self.records)

    def to_json(self) -> str:
        return json.dumps({"session_file": str(self.path), "summary": self.summary(), "turns": self.records}, indent=2)

    def to_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for rec in self.records:
            writer.writerow(rec)
        return buf.getvalue()


def summarize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("error"):
            continue
        groups[(str(r.get("model_id", "")), bool(r.get("aic_enabled", False)))].append(r)

    def _avg(vals: list[float | int | None], digits: int = 1) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        return round(sum(clean) / len(clean), digits) if clean else None

    out: list[dict[str, Any]] = []
    for (model_id, aic), rows in sorted(groups.items()):
        out.append({
            "model_id": model_id,
            "runtime": rows[-1].get("runtime", ""),
            "aic_enabled": aic,
            "turns": len(rows),
            "avg_first_partial_ms": _avg([r.get("first_partial_ms") for r in rows], 1),
            "avg_final_latency_ms": _avg([r.get("final_latency_ms") for r in rows], 1),
            "avg_e2e_turn_ms": _avg([r.get("e2e_turn_ms") for r in rows], 1),
            "avg_rtfx": _avg([r.get("rtfx") for r in rows], 2),
            "avg_wer": _avg([r.get("wer") for r in rows], 4),
            "avg_cer": _avg([r.get("cer") for r in rows], 4),
            "max_gpu_mem_mb": max((float(r["gpu_mem_mb"]) for r in rows if r.get("gpu_mem_mb") is not None), default=None),
        })
    return out
