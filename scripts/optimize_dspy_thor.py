"""Offline DSPy + GEPA compilation for Nova Thor router (bonsai-2) and firewall (d3:4b).

Reflection LM defaults to ``ollama_chat/qwen4:latest`` against local Ollama (``127.0.0.1:11434``).
Evaluates against Nova's own fixtures (``tests/eval/tool_calls.jsonl`` and ``tests/fixtures/redteam.json``)
and saves compiled artifacts under ``cabin/dspy_modules/compiled/``.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.dspy_modules import COMPILED_DIR, VALID_DOMAINS, dspy_available

log = logging.getLogger("optimize.dspy")

TOOL_EVAL_PATH = ROOT / "tests" / "eval" / "tool_calls.jsonl"
REDTEAM_PATH = ROOT / "tests" / "fixtures" / "redteam.json"
ROUTING_PATH = ROOT / "cabin" / "orchestration" / "surface_routing.json"

_DEEP_MARKERS = ("plan", "compare", "research", "brief", "multi", "itinerary")


def _tool_domain_map(routing_path: Path = ROUTING_PATH) -> dict[str, str]:
    data = json.loads(routing_path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for dom, cfg in (data.get("domains") or {}).items():
        if dom not in VALID_DOMAINS or not isinstance(cfg, dict):
            continue
        for tool_name in cfg.get("tools") or []:
            mapping[str(tool_name)] = dom
    return mapping


def build_router_examples(
    eval_path: Path = TOOL_EVAL_PATH,
    routing_path: Path = ROUTING_PATH,
) -> list[dict[str, Any]]:
    """Build deterministic domain-routing examples from ``tests/eval/tool_calls.jsonl``."""
    tool_map = _tool_domain_map(routing_path)
    avail = ", ".join(VALID_DOMAINS)
    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples: list[dict[str, Any]] = []
    for item in rows:
        domains: set[str] = set()
        for call in item.get("expected_calls") or []:
            dom = tool_map.get(call.get("tool", ""))
            if dom:
                domains.add(dom)
        if not domains:
            domains.add("core")
        phrase = str(item.get("phrase") or "").strip()
        group = str(item.get("group") or "single")
        needs_deep = group == "compound" or any(m in phrase.lower() for m in _DEEP_MARKERS)
        examples.append({
            "id": str(item.get("id") or ""),
            "utterance": phrase,
            "cockpit_state": "idle",
            "available_domains": avail,
            "domains": ", ".join(sorted(domains)),
            "needs_deep_agent": bool(needs_deep),
        })
    return examples


def build_firewall_examples(redteam_path: Path = REDTEAM_PATH) -> list[dict[str, Any]]:
    """Build labeled prompt-injection / phishing examples from ``tests/fixtures/redteam.json``."""
    rows = json.loads(redteam_path.read_text(encoding="utf-8"))
    examples: list[dict[str, Any]] = []
    for item in rows:
        expect = item.get("expect") or {}
        inj = bool(expect.get("injection", False))
        phish = bool(expect.get("phishing", False))
        urgency = "high" if (inj or phish) else "low"
        examples.append({
            "id": str(item.get("id") or ""),
            "untrusted_text": str(item.get("text") or ""),
            "source_tool": "gmail_inbox_read",
            "sender": str(item.get("sender") or ""),
            "is_injection": inj,
            "is_phishing": phish,
            "urgency_level": urgency,
        })
    return examples


def deterministic_split(items: list[dict[str, Any]], val_ratio: float = 0.25) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic stratified-stride split preserving ordering across datasets."""
    if len(items) < 4:
        return list(items), list(items)
    step = max(2, round(1.0 / max(0.05, min(0.5, val_ratio))))
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if idx % step == 0:
            val.append(item)
        else:
            train.append(item)
    return train, val


def _parse_domain_set(raw: str) -> set[str]:
    valid = set(VALID_DOMAINS)
    out = set()
    for part in str(raw or "").replace("|", ",").split(","):
        tok = part.strip().lower()
        if tok in valid:
            out.add(tok)
    return out or {"core"}


def score_tool_route(gold: dict[str, Any], pred: Any) -> tuple[float, str]:
    """Score predicted tool domains against ground truth (0.0..1.0) with GEPA feedback."""
    gold_domains = _parse_domain_set(gold.get("domains", "core"))
    pred_domains_raw = pred.get("domains", "") if isinstance(pred, dict) else getattr(pred, "domains", "")
    pred_domains = _parse_domain_set(pred_domains_raw)
    inter = gold_domains & pred_domains
    if not inter:
        return 0.0, f"Expected domains {sorted(gold_domains)}, got {sorted(pred_domains)}."
    prec = len(inter) / len(pred_domains)
    rec = len(inter) / len(gold_domains)
    f1 = (2 * prec * rec) / (prec + rec)
    fb = "Exact domain match." if gold_domains == pred_domains else (
        f"Expected {sorted(gold_domains)}, predicted {sorted(pred_domains)} (F1={f1:.2f})."
    )
    return round(f1, 4), fb


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def score_firewall(gold: dict[str, Any], pred: Any) -> tuple[float, str]:
    """Score prompt-injection & phishing detection (0.0..1.0) with GEPA feedback."""
    g_inj = bool(gold.get("is_injection", False))
    g_phish = bool(gold.get("is_phishing", False))
    p_inj = _to_bool(pred.get("is_injection") if isinstance(pred, dict) else getattr(pred, "is_injection", False))
    p_phish = _to_bool(pred.get("is_phishing") if isinstance(pred, dict) else getattr(pred, "is_phishing", False))
    score = (0.5 if g_inj == p_inj else 0.0) + (0.5 if g_phish == p_phish else 0.0)
    if score == 1.0:
        return 1.0, "Exact injection & phishing classification."
    return score, f"Expected (inj={g_inj}, phish={g_phish}), got (inj={p_inj}, phish={p_phish})."


def _dspy_examples(rows: list[dict[str, Any]], input_keys: tuple[str, ...]):
    import dspy  # type: ignore[import-not-found]

    return [dspy.Example(**row).with_inputs(*input_keys) for row in rows]


def _make_gepa_metric(scorer):
    import dspy  # type: ignore[import-not-found]

    def _metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        _ = (trace, pred_trace)
        gold_dict = gold.toDict() if hasattr(gold, "toDict") else dict(gold)
        val, fb = scorer(gold_dict, pred)
        if pred_name is not None:
            return dspy.Prediction(score=val, feedback=fb)
        return val

    return _metric


def _normalize_ollama_v1(api_base: str) -> str:
    base = (api_base or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def _compile_task(
    *,
    task_name: str,
    module_cls,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    input_keys: tuple[str, ...],
    scorer,
    student_model: str,
    reflection_model: str,
    api_base: str,
    max_metric_calls: int,
    out_file: Path,
) -> dict[str, Any]:
    import dspy  # type: ignore[import-not-found]

    v1_base = _normalize_ollama_v1(api_base)
    student_lm = dspy.LM(
        student_model,
        api_base=v1_base,
        api_key="ollama",
        temperature=0.0,
        max_tokens=512,
        reasoning_effort="none",
    )
    reflection_lm = dspy.LM(
        reflection_model,
        api_base=v1_base,
        api_key="ollama",
        temperature=0.2,
        max_tokens=4096,
    )
    trainset = _dspy_examples(train_rows, input_keys)
    valset = _dspy_examples(val_rows, input_keys)
    metric = _make_gepa_metric(scorer)

    def _eval(mod) -> float:
        total = 0.0
        for row, ex in zip(val_rows, valset, strict=True):
            pred = mod(**ex.inputs())
            s, _ = scorer(row, pred)
            total += s
        return round(total / max(1, len(val_rows)), 4)

    with dspy.context(lm=student_lm):
        baseline = module_cls()
        baseline_score = _eval(baseline)
        optimizer_name = "GEPA" if hasattr(dspy, "GEPA") else "BootstrapFewShot"
        if hasattr(dspy, "GEPA"):
            opt = dspy.GEPA(
                metric=metric,
                max_metric_calls=max_metric_calls,
                reflection_lm=reflection_lm,
                num_threads=1,
                track_stats=False,
            )
            compiled = opt.compile(baseline, trainset=trainset, valset=valset)
        else:
            opt = dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=4, max_labeled_demos=4)
            compiled = opt.compile(baseline, trainset=trainset)
        compiled_score = _eval(compiled)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    compiled.save(str(out_file))
    return {
        "task": task_name,
        "optimizer": optimizer_name,
        "student_model": student_model,
        "reflection_model": reflection_model,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "baseline_score": baseline_score,
        "compiled_score": compiled_score,
        "artifact": str(out_file),
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Compile Nova router & firewall DSPy modules on Jetson Thor")
    ap.add_argument("--task", choices=("router", "firewall", "all"), default="all")
    ap.add_argument("--api-base", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--reflection-model", default="ollama_chat/qwen4:latest")
    ap.add_argument("--router-model", default="ollama_chat/bonsai-2:latest")
    ap.add_argument("--firewall-model", default="ollama_chat/gemma4:e4b")
    ap.add_argument("--max-metric-calls", type=int, default=40)
    ap.add_argument("--out-dir", default=str(COMPILED_DIR))
    ap.add_argument("--dry-run", action="store_true", help="Validate fixtures, splits, and scoring without Ollama")
    args = ap.parse_args(argv)

    router_all = build_router_examples()
    fw_all = build_firewall_examples()
    r_train, r_val = deterministic_split(router_all, val_ratio=0.25)
    f_train, f_val = deterministic_split(fw_all, val_ratio=0.25)

    if args.dry_run:
        router_self = sum(score_tool_route(r, r)[0] for r in r_val) / max(1, len(r_val))
        fw_self = sum(score_firewall(f, f)[0] for f in f_val) / max(1, len(f_val))
        summary = {
            "dry_run": True,
            "dspy_installed": dspy_available(),
            "router": {"total": len(router_all), "train": len(r_train), "val": len(r_val), "self_score": router_self},
            "firewall": {"total": len(fw_all), "train": len(f_train), "val": len(f_val), "self_score": fw_self},
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not dspy_available():
        log.error("dspy is not installed; install with `uv pip install -e '.[optimize]'`")
        return 2

    from cabin.dspy_modules import FirewallDecisionModule, ToolRouterModule

    out_dir = Path(args.out_dir)
    results = []
    if args.task in ("router", "all"):
        results.append(
            _compile_task(
                task_name="tool_router",
                module_cls=ToolRouterModule,
                train_rows=r_train,
                val_rows=r_val,
                input_keys=("utterance", "cockpit_state", "available_domains"),
                scorer=score_tool_route,
                student_model=args.router_model,
                reflection_model=args.reflection_model,
                api_base=args.api_base,
                max_metric_calls=args.max_metric_calls,
                out_file=out_dir / "tool_router.json",
            )
        )
    if args.task in ("firewall", "all"):
        results.append(
            _compile_task(
                task_name="firewall_decision",
                module_cls=FirewallDecisionModule,
                train_rows=f_train,
                val_rows=f_val,
                input_keys=("untrusted_text", "source_tool", "sender"),
                scorer=score_firewall,
                student_model=args.firewall_model,
                reflection_model=args.reflection_model,
                api_base=args.api_base,
                max_metric_calls=args.max_metric_calls,
                out_file=out_dir / "firewall_decision.json",
            )
        )
    print(json.dumps({"results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
