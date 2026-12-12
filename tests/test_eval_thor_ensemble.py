"""Offline CI tests for Thor In-Vehicle Agentic Harness & Ensemble Evaluation."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_thor_ensemble import (
    Stage2EnsembleReport,
    compute_stats,
    load_stratified_tool_cases,
    pick_winning_ensemble,
    run_evaluation,
)
from scripts.eval_thor_ensemble import (
    main as eval_main,
)


def test_stratified_tool_sample_covers_all_groups():
    sample = load_stratified_tool_cases(24)
    assert len(sample) == 24
    groups = {c["group"] for c in sample}
    assert groups == {"single", "compound", "ambiguous", "out_of_scope"}
    assert len(load_stratified_tool_cases(0)) == 80


def test_eval_thor_ensemble_offline_writes_leaderboards(tmp_path: Path):
    res = asyncio.run(run_evaluation(
        offline=True,
        stage="all",
        models=["inkling-2-mini:latest", "nemotron-3.5-lightning:latest", "qwen4:latest"],
        ensembles=["E1a", "E2", "E3"],
        tool_sample=12,
        repeats=2,
        out_dir=tmp_path,
    ))
    json_path = tmp_path / "leaderboard.json"
    md_path = tmp_path / "leaderboard.md"
    assert json_path.is_file()
    assert md_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["idle_baseline_w"] == 14.5
    assert data["repeats"] == 2
    assert data["tool_case_count"] == 12
    assert len(data["stage1"]) == 3
    assert all(r["sdv_passed"] == 8 and r["sdv_total"] == 8 for r in data["stage1"])
    for r in data["stage1"]:
        assert r["repeats"] == 2
        assert "tool_f1" in r["stats"] and "ci95" in r["stats"]["tool_f1"]
        st = r["streaming"]
        assert st["cold_load_s"] >= 0
        assert st["first_clause_p50_ms"] > 0
        assert st["first_clause_p95_ms"] >= st["first_clause_p50_ms"]
        assert st["prefill_tok_per_s"] > 0
        assert st["decode_tok_per_s"] > 0
        assert st["e2e_turn_s"] > 0
        hw = r["hardware"]
        assert hw is not None
        assert hw["total_energy_j"] > 0
        assert hw["output_tok_per_joule"] > 0
        assert hw["joules_per_turn"] > 0
        assert hw["ram_peak_mb"] > 0
        assert hw["temps"]["tj"]["peak_c"] is not None
    inkling = next(r for r in data["stage1"] if r["model"] == "inkling-2-mini:latest")
    assert inkling["thinking_tokens"] > 0
    assert len(data["stage2"]) == 3
    for e in data["stage2"]:
        assert e["repeats"] == 2
        assert e["models_resident"] is True
        assert e["cold_load_s"] >= 0
        assert e["first_clause_p50_ms"] > 0
        assert e["e2e_turn_s"] > 0
        assert e["headroom_gib"] >= 20.0 and e["headroom_ok"] is True
        assert "talker_first_clause_p50_ms" in e["stats"]
        assert e["hardware"] is not None and e["hardware"]["total_energy_j"] > 0
    assert data["winner"]["ensemble_id"] == "E1a"
    md_text = md_path.read_text(encoding="utf-8")
    assert "Recommended Winner" in md_text
    assert "Stage 1 — Hardware Telemetry" in md_text
    assert "Stage 2 — Ensemble Hardware Telemetry" in md_text
    assert "Stage 2 — Pareto Table" in md_text
    assert "Stage 1" in res["markdown"] and "Stage 2" in res["markdown"]


def test_pareto_selection_enforces_safety_headroom_and_ties():
    stats_ex = compute_stats([400.0, 410.0, 405.0])
    assert abs(stats_ex["mean"] - 405.0) < 1e-6 and stats_ex["ci95"] > 0

    unsafe_fast = Stage2EnsembleReport(
        "U", "t", "c", "s", 100.0, 1.0, 0.75, 1000.0, 20.0,
        first_clause_p50_ms=100.0, peak_ram_gib=60.0, headroom_gib=58.0, headroom_ok=True,
        hardware={"output_tok_per_joule": 1.0},
    )
    low_headroom = Stage2EnsembleReport(
        "H", "t", "c", "s", 150.0, 1.0, 1.0, 1000.0, 95.0,
        first_clause_p50_ms=150.0, peak_ram_gib=105.0, headroom_gib=13.0, headroom_ok=False,
        hardware={"output_tok_per_joule": 1.0},
    )
    tie_low_eff = Stage2EnsembleReport(
        "A", "t", "c", "s", 300.0, 1.0, 1.0, 2000.0, 40.0,
        first_clause_p50_ms=300.0, peak_ram_gib=80.0, headroom_gib=38.0, headroom_ok=True,
        hardware={"output_tok_per_joule": 0.45},
    )
    tie_high_eff = Stage2EnsembleReport(
        "B", "t", "c", "s", 300.0, 1.0, 1.0, 1800.0, 35.0,
        first_clause_p50_ms=300.0, peak_ram_gib=70.0, headroom_gib=48.0, headroom_ok=True,
        hardware={"output_tok_per_joule": 0.65},
    )
    winner = pick_winning_ensemble([unsafe_fast, low_headroom, tie_low_eff, tie_high_eff])
    assert winner is not None and winner.ensemble_id == "B"


def test_eval_thor_ensemble_cli_offline(tmp_path: Path):
    rc = eval_main([
        "--offline",
        "--stage", "2",
        "--ensembles", "E1a", "E3",
        "--repeats", "1",
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    assert (tmp_path / "leaderboard.json").is_file()
