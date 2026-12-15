import contextlib
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.thor_hw import HwSummary, TempStats
from scripts import bench_trt_omnistack as bench


class FakeSampler:
    """Records what happened inside each window; reports a fixed summary."""

    def __init__(self, summary=None):
        self.summary = summary
        self.windows = []
        self.on_enter = None
        self.on_exit = None

    def measure_idle_baseline(self, duration_s=1.0):
        return 10.0

    @contextlib.contextmanager
    def window(self, *, idle_baseline_w=None):
        state = {"output_tokens": 0, "turns": 1, "summary": None}
        self.windows.append(state)
        if self.on_enter:
            self.on_enter()
        try:
            yield state
        finally:
            if self.on_exit:
                self.on_exit()
            state["summary"] = self.summary


def powered_summary(energy_j=50.0):
    return HwSummary(
        sample_count=10,
        total_energy_j=energy_j,
        avg_power_w=25.0,
        ram_delta_mb=128.0,
        temps={"tj": TempStats(start_c=40.0, peak_c=71.5), "gpu": TempStats(start_c=39.0, peak_c=66.0)},
    )


@pytest.fixture
def patched(monkeypatch):
    sampler = FakeSampler(powered_summary())
    monkeypatch.setattr(bench, "make_sampler", lambda fake: sampler)
    monkeypatch.setattr(bench, "hw_state", lambda *a, **k: {"nvpmodel": None, "jetson_clocks": None})
    return sampler


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def only(out: Path, suffix: str) -> Path:
    (path,) = out.glob(f"*{suffix}")
    return path


def test_fake_run_writes_incremental_jsonl_md_and_summary(tmp_path, patched):
    rc = bench.main(["--suite", "llm", "--fake", "--reps", "3", "--warmup", "1", "--out-dir", str(tmp_path)])
    assert rc == 0
    rows = read_rows(only(tmp_path, ".jsonl"))
    assert len(rows) == 4 * len(bench.SUITES["llm"].default_models)
    assert {r["model"] for r in rows} == set(bench.SUITES["llm"].default_models)
    for r in rows:
        assert r["provenance"] == "Fake" and r["suite"] == "llm" and r["status"] == "ok"
    native = [r for r in rows if r["case"] == "native"]
    for r in native:
        assert r["ttft_s"]["n"] == 3
        assert r["tok_per_joule"] == pytest.approx(96 / 50.0)
        assert r["ram_delta_mb"] == 128.0 and r["tj_peak_c"] == 71.5 and r["gpu_peak_c"] == 66.0
    md = only(tmp_path, ".md").read_text()
    assert "## llm" in md and "Qwen/Qwen3.5-0.8B" in md and "Fake" in md
    summary = json.loads(only(tmp_path, ".json").read_text())
    assert summary["provenance"] == "Fake" and summary["rows"] == len(rows)
    assert summary["status_counts"] == {"ok": len(rows)}
    assert summary["hw"]["nvpmodel"] is None
    assert summary["args"]["cache_max_gb"] == 250.0


def test_jsonl_row_is_on_disk_before_next_model_runs(tmp_path, patched):
    seen = []

    class Probe(bench.Suite):
        name = "probe"
        default_models = ("a", "b")

        def create_backend(self, ctx, model):
            seen.append((model, len(read_rows(ctx.writer.jsonl_path)) if ctx.writer.jsonl_path.exists() else 0))
            return bench.FakeBackend(model)

        def run_model(self, ctx, model, backend, loaded):
            yield "c", {"x": 1}

    args = bench.build_parser().parse_args(["--fake", "--out-dir", str(tmp_path)])
    writer = bench.Writer(tmp_path, "r1", "Fake")
    ctx = bench.RunContext("Fake", args, "r1", {}, writer, None)
    bench.run_suite(Probe(), ctx)
    assert seen == [("a", 0), ("b", 1)]
    assert (tmp_path / "r1.md").exists()


def test_provenance_fake_vs_real(tmp_path, patched):
    assert bench.provenance(True) == "Fake"
    assert bench.provenance(False) == "Thor-Measured"
    assert bench.provenance(False) != bench.provenance(True)
    # A real run goes through the real backend path, which is unavailable here and recorded as an error.
    rc = bench.main(["--suite", "llm", "--out-dir", str(tmp_path), "--reps", "1", "--warmup", "0"])
    assert rc == 1
    rows = read_rows(only(tmp_path, ".jsonl"))
    assert rows and {r["provenance"] for r in rows} == {"Thor-Measured"}
    assert {r["status"] for r in rows} == {"error"}
    assert json.loads(only(tmp_path, ".json").read_text())["provenance"] == "Thor-Measured"


def test_warmup_excluded_from_percentiles():
    calls = []

    def fn():
        calls.append(1)
        n = len(calls)
        return {"latency_ms": 9999.0 if n <= 5 else float(n), "tokens": 1}

    m = bench.measure(fn, warmup=5, reps=4, sampler=None)
    assert len(calls) == 9 and m["reps"] == 4 and m["warmup"] == 5
    stats = bench.percentiles(r["latency_ms"] for r in m["results"])
    assert stats["n"] == 4 and stats["p95"] < 9999.0
    assert min(r["latency_ms"] for r in m["results"]) == 6.0


def test_measure_window_covers_only_measured_calls():
    sampler = FakeSampler(powered_summary())
    calls = []
    marks = {}
    sampler.on_enter = lambda: marks.setdefault("enter", len(calls))
    sampler.on_exit = lambda: marks.setdefault("exit", len(calls))

    def fn():
        calls.append(1)
        return {"tokens": 10}

    m = bench.measure(fn, warmup=3, reps=5, sampler=sampler)
    assert marks == {"enter": 3, "exit": 8}
    assert len(sampler.windows) == 1
    assert sampler.windows[0]["output_tokens"] == 50 and sampler.windows[0]["turns"] == 5
    assert m["energy_j"] == 50.0 and m["mean_power_w"] == 25.0
    assert m["tok_per_joule"] == pytest.approx(1.0)


@pytest.mark.parametrize("energy", [None, 0.0])
def test_tok_per_joule_none_without_power(energy):
    sampler = FakeSampler(HwSummary(sample_count=3, total_energy_j=energy))
    m = bench.measure(lambda: {"tokens": 10}, warmup=0, reps=2, sampler=sampler)
    assert m["tok_per_joule"] is None
    assert m["energy_j"] == energy
    assert m["tj_peak_c"] is None and m["gpu_peak_c"] is None and m["ram_delta_mb"] is None


def test_tok_per_joule_none_without_tokens_or_sampler():
    m = bench.measure(lambda: {"latency_ms": 1.0}, warmup=0, reps=2, sampler=FakeSampler(powered_summary()))
    assert m["tok_per_joule"] is None
    m = bench.measure(lambda: {"tokens": 5}, warmup=0, reps=2, sampler=None)
    assert m["tok_per_joule"] is None and m["energy_j"] is None


def test_failed_model_recorded_and_next_runs_and_closed(tmp_path, patched):
    backends = {}

    class Flaky(bench.Suite):
        name = "flaky"
        default_models = ("A", "B")

        def create_backend(self, ctx, model):
            backends[model] = bench.FakeBackend(model, fail_on_load=(model == "A"))
            return backends[model]

        def run_model(self, ctx, model, backend, loaded):
            m = ctx.measure(backend.call)
            yield "decode", {"latency_ms": bench.percentiles(r["latency_ms"] for r in m["results"])}

    args = bench.build_parser().parse_args(["--fake", "--reps", "2", "--warmup", "0", "--out-dir", str(tmp_path)])
    writer = bench.Writer(tmp_path, "r2", "Fake")
    ctx = bench.RunContext("Fake", args, "r2", {}, writer, patched)
    bench.run_suite(Flaky(), ctx)

    rows = read_rows(writer.jsonl_path)
    assert [(r["model"], r["status"]) for r in rows] == [("A", "error"), ("B", "ok")]
    assert "fake load failure" in rows[0]["error"] and rows[0]["case"] == "model"
    assert backends["A"].closed and backends["B"].closed


def test_mid_run_failure_keeps_earlier_cases_and_closes(tmp_path):
    class Boom(bench.Suite):
        name = "boom"
        default_models = ("A", "B")

        def create_backend(self, ctx, model):
            return bench.FakeBackend(model)

        def run_model(self, ctx, model, backend, loaded):
            yield "first", {"v": 1}
            if model == "A":
                raise MemoryError("oom")
            yield "second", {"v": 2}

    args = bench.build_parser().parse_args(["--fake", "--out-dir", str(tmp_path)])
    writer = bench.Writer(tmp_path, "r3", "Fake")
    ctx = bench.RunContext("Fake", args, "r3", {}, writer, None)
    bench.run_suite(Boom(), ctx)
    got = [(r["model"], r["case"], r["status"]) for r in read_rows(writer.jsonl_path)]
    assert got == [("A", "first", "ok"), ("A", "model", "error"), ("B", "first", "ok"), ("B", "second", "ok")]


def test_close_and_gc_called_between_models(monkeypatch):
    events = []
    monkeypatch.setattr(gc, "collect", lambda *a: events.append("gc") or 0)

    def load():
        events.append("load")
        return "handle"

    with bench.model_lifecycle(load, lambda: events.append("close")) as handle:
        assert handle == "handle"
        events.append("body")
    assert events == ["load", "body", "close", "gc"]

    events.clear()
    with pytest.raises(ValueError), bench.model_lifecycle(load, lambda: events.append("close")):
        raise ValueError("boom")
    assert events == ["load", "close", "gc"]

    events.clear()

    def bad_load():
        raise RuntimeError("no load")

    with pytest.raises(RuntimeError), bench.model_lifecycle(bad_load, lambda: events.append("close")):
        pass
    assert events == ["close", "gc"]


def test_gc_collected_after_each_model_in_a_run(tmp_path, patched, monkeypatch):
    count = []
    monkeypatch.setattr(gc, "collect", lambda *a: count.append(1) or 0)
    bench.main(["--suite", "llm", "--fake", "--reps", "1", "--warmup", "0", "--out-dir", str(tmp_path)])
    assert len(count) >= len(bench.SUITES["llm"].default_models)


def test_hw_state_none_when_tools_missing(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("no such tool")

    monkeypatch.setattr(subprocess, "run", missing)
    assert bench.hw_state() == {"nvpmodel": None, "jetson_clocks": None}


def test_hw_state_none_on_failure_and_timeout_and_values_on_success(monkeypatch):
    def failing(cmd, **k):
        return subprocess.CompletedProcess(cmd, 1, stdout="x", stderr="")

    monkeypatch.setattr(subprocess, "run", failing)
    assert bench.hw_state() == {"nvpmodel": None, "jetson_clocks": None}

    def timing_out(cmd, **k):
        raise subprocess.TimeoutExpired(cmd, k["timeout"])

    monkeypatch.setattr(subprocess, "run", timing_out)
    assert bench.hw_state() == {"nvpmodel": None, "jetson_clocks": None}

    def ok(cmd, **k):
        assert k["timeout"] > 0
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{cmd[0]} out\n", stderr="")

    monkeypatch.setattr(subprocess, "run", ok)
    assert bench.hw_state() == {"nvpmodel": "nvpmodel out", "jetson_clocks": "jetson_clocks out"}


def test_percentiles():
    assert bench.percentiles([]) == {"p50": None, "p95": None, "mean": None, "n": 0}
    assert bench.percentiles([4.0]) == {"p50": 4.0, "p95": 4.0, "mean": 4.0, "n": 1}
    stats = bench.percentiles([1, 2, 3, 4, 5, None])
    assert stats["p50"] == 3.0 and stats["mean"] == 3.0 and stats["n"] == 5
    assert stats["p95"] == pytest.approx(4.8)


def test_script_imports_are_stdlib_only():
    code = (
        "import sys, importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('b', r'{ROOT / 'scripts' / 'bench_trt_omnistack.py'}')\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['b'] = m; spec.loader.exec_module(m)\n"
        "bad = [n for n in ('numpy', 'PIL', 'httpx', 'tensorrt_edgellm', 'cabin') if n in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == ""


def test_cache_max_gb_default_250_and_flag():
    parser = bench.build_parser()
    assert parser.parse_args([]).cache_max_gb == 250.0
    assert parser.parse_args(["--cache-max-gb", "64"]).cache_max_gb == 64.0
    args = parser.parse_args([])
    assert (args.warmup, args.reps, args.seed, args.suite, args.fake) == (5, 20, 42, "all", False)
    assert str(args.out_dir) == "benchmarks/trt_omnistack"
    ctx = bench.RunContext("Fake", args, "r", {}, None, None)
    assert ctx.engine_kwargs() == {"engine_cache_max_size_gb": 250.0}
    assert ctx.sampling() == {"temperature": 0, "seed": 42}


def test_unregistered_suite_is_skipped_not_aborted(tmp_path, patched, monkeypatch):
    monkeypatch.delitem(bench.SUITES, "tts")
    rc = bench.main(["--suite", "tts", "--fake", "--out-dir", str(tmp_path)])
    assert rc == 1
    rows = read_rows(only(tmp_path, ".jsonl"))
    assert [(r["suite"], r["status"]) for r in rows] == [("tts", "skipped")]


def test_models_flag_overrides_roster(tmp_path, patched):
    bench.main(["--suite", "llm", "--fake", "--models", "only-one", "--reps", "1", "--warmup", "0",
                "--out-dir", str(tmp_path)])
    assert {r["model"] for r in read_rows(only(tmp_path, ".jsonl"))} == {"only-one"}


def test_suite_flags_are_added_to_cli():
    class WithFlag(bench.Suite):
        name = "withflag"

        def add_arguments(self, parser):
            parser.add_argument("--withflag-x", default="d")

    bench.SUITES["withflag"] = WithFlag()
    try:
        assert bench.build_parser().parse_args(["--withflag-x", "v"]).withflag_x == "v"
    finally:
        del bench.SUITES["withflag"]


# --------------------------------------------------------------------------- harness hardening


def make_ctx(tmp_path, *argv, sampler=None, run_id="rx"):
    args = bench.build_parser().parse_args(["--out-dir", str(tmp_path), *argv])
    writer = bench.Writer(tmp_path, run_id, bench.provenance(args.fake))
    return bench.RunContext(bench.provenance(args.fake), args, run_id, {}, writer, sampler)


def test_metrics_cannot_override_harness_fields(tmp_path):
    writer = bench.Writer(tmp_path, "r", "Fake")
    for key in ("status", "model", "suite", "provenance", "run_id", "case", "error"):
        with pytest.raises(ValueError, match=key):
            writer.add_row("s", "m", "c", {key: "spoofed"})
    assert writer.rows == []

    class Spoof(bench.Suite):
        name = "spoof"
        default_models = ("A",)

        def create_backend(self, ctx, model):
            return bench.FakeBackend(model)

        def run_model(self, ctx, model, backend, loaded):
            yield "c", {"provenance": "Thor-Measured"}

    ctx = make_ctx(tmp_path, "--fake")
    bench.run_suite(Spoof(), ctx)
    (row,) = ctx.writer.rows
    assert row["status"] == "error" and row["provenance"] == "Fake" and "provenance" in row["error"]


@pytest.mark.parametrize(("fake_flag", "backend_fake"), [(True, False), (False, True)])
def test_backend_kind_must_match_run_provenance(tmp_path, fake_flag, backend_fake):
    class Mixed(bench.Suite):
        name = "mixed"
        default_models = ("A",)

        def create_backend(self, ctx, model):
            if backend_fake:
                return bench.FakeBackend(model)
            return bench.Backend()

        def run_model(self, ctx, model, backend, loaded):
            yield "c", {"v": 1}

    ctx = make_ctx(tmp_path, *(["--fake"] if fake_flag else []))
    bench.run_suite(Mixed(), ctx)
    (row,) = ctx.writer.rows
    assert row["status"] == "error" and row["case"] == "model"
    assert "mislabelled" in row["error"]


def test_exit_code_one_when_no_row_ok(tmp_path, patched):
    rc = bench.main(["--suite", "llm", "--out-dir", str(tmp_path), "--reps", "1", "--warmup", "0"])
    assert rc == 1
    assert json.loads(only(tmp_path, ".json").read_text())["status_counts"].get("ok") is None


def test_exit_code_zero_when_some_row_ok(tmp_path, patched, monkeypatch):
    class Half(bench.Suite):
        name = "llm"
        default_models = ("A", "B")

        def create_backend(self, ctx, model):
            return bench.FakeBackend(model, fail_on_load=(model == "A"))

        def run_model(self, ctx, model, backend, loaded):
            yield "c", {"v": 1}

    monkeypatch.setitem(bench.SUITES, "llm", Half())
    assert bench.main(["--suite", "llm", "--fake", "--out-dir", str(tmp_path)]) == 0


def test_exit_code_zero_when_no_rows_written(tmp_path, patched, monkeypatch):
    monkeypatch.setattr(bench, "SUITE_ORDER", ())
    assert bench.main(["--suite", "all", "--fake", "--out-dir", str(tmp_path)]) == 0


@pytest.mark.parametrize("which", ["make_sampler", "hw_state", "idle"])
def test_setup_failure_is_recorded_and_summary_written(tmp_path, monkeypatch, which):
    sampler = FakeSampler(powered_summary())
    monkeypatch.setattr(bench, "hw_state", lambda *a, **k: {"nvpmodel": None, "jetson_clocks": None})
    monkeypatch.setattr(bench, "make_sampler", lambda fake: sampler)

    def boom(*a, **k):
        raise RuntimeError(f"{which} broke")

    if which == "idle":
        sampler.measure_idle_baseline = boom
    else:
        monkeypatch.setattr(bench, which, boom)
    rc = bench.main(["--suite", "llm", "--out-dir", str(tmp_path), "--reps", "1", "--warmup", "0"])
    assert rc == 1
    summary = json.loads(only(tmp_path, ".json").read_text())
    assert summary["status_counts"] == {"error": 1}
    assert f"{which} broke" in summary["errors"][0]["error"]
    assert summary["errors"][0]["case"] == "setup"


def test_measure_passes_idle_baseline_to_window():
    seen = {}

    class Spy(FakeSampler):
        @contextlib.contextmanager
        def window(self, *, idle_baseline_w=None):
            seen["idle"] = idle_baseline_w
            with super().window(idle_baseline_w=idle_baseline_w) as state:
                yield state

    bench.measure(lambda: {"tokens": 1}, warmup=0, reps=1, sampler=Spy(powered_summary()), idle_baseline_w=12.5)
    assert seen["idle"] == 12.5
    ctx = bench.RunContext("Fake", bench.build_parser().parse_args(["--reps", "1", "--warmup", "0"]), "r",
                           {"idle_baseline_w": 9.0}, None, Spy(powered_summary()))
    ctx.measure(lambda: {"tokens": 1})
    assert seen["idle"] == 9.0


def test_wall_time_excludes_sampler_start_and_stop():
    class SlowSampler(FakeSampler):
        @contextlib.contextmanager
        def window(self, *, idle_baseline_w=None):
            time.sleep(0.15)
            with super().window(idle_baseline_w=idle_baseline_w) as state:
                yield state
            time.sleep(0.15)

    m = bench.measure(lambda: {"tokens": 1}, warmup=0, reps=2, sampler=SlowSampler(powered_summary()))
    assert m["wall_s"] < 0.1


def test_models_with_suite_all_warns(tmp_path, patched, capsys):
    bench.main(["--suite", "all", "--fake", "--models", "m1", "--reps", "1", "--warmup", "0", "--out-dir", str(tmp_path)])
    assert "--models" in capsys.readouterr().err
    bench.main(["--suite", "llm", "--fake", "--models", "m1", "--reps", "1", "--warmup", "0", "--out-dir", str(tmp_path)])
    assert capsys.readouterr().err == ""


# --------------------------------------------------------------------------- llm suite

EXPECTED_ROSTER = (
    "Qwen/Qwen3.5-0.8B",
    "RadixArk/Qwen4-35B-A3B-NVFP4@dflash2-linear",
    "RadixArk/Qwen4-35B-A3B-NVFP4@dflash2-ddtree",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    "centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf@mtp",
    "RadixArk/Qwen3.8-27B-NVFP4@dflash2",
)


def test_llm_default_roster_and_kwargs():
    assert bench.SUITES["llm"].default_models == EXPECTED_ROSTER
    kw = {label: bench.llm_kwargs(bench.llm_entry(label), {"engine_cache_max_size_gb": 250.0}, cache_dir="")
          for label in EXPECTED_ROSTER}
    for k in kw.values():
        assert k["engine_cache_max_size_gb"] == 250.0
        assert k["context_cache_config"] == {"enabled": True}
    entries = {label: bench.llm_entry(label) for label in EXPECTED_ROSTER}
    assert [e.model for e in entries.values()] == [
        "Qwen/Qwen3.5-0.8B", "RadixArk/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf",
        "RadixArk/Qwen3.8-27B-NVFP4"]
    small = kw[EXPECTED_ROSTER[0]]
    assert small["max_batch_size"] == 1 and "speculative_config" not in small
    assert "enable_in_flight_batching" not in small
    lin, tree = kw[EXPECTED_ROSTER[1]], kw[EXPECTED_ROSTER[2]]
    assert lin["speculative_config"] == {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "draft_top_k": 1}
    assert tree["speculative_config"] == {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2",
                                          "draft_top_k": 4, "verify_tokens": 16}
    for k in (lin, tree):
        assert k["enable_in_flight_batching"] is True and k["max_batch_size"] == 4
    assert "speculative_config" not in kw[EXPECTED_ROSTER[3]]
    assert kw[EXPECTED_ROSTER[4]]["speculative_config"] == {"method": "mtp"}
    assert kw[EXPECTED_ROSTER[5]]["speculative_config"] == {
        "method": "dflash", "model": "z-lab/Qwen3.8-27B-DFlash2"}


def test_llm_unknown_model_is_a_plain_entry():
    e = bench.llm_entry("some/other-model")
    assert e.model == "some/other-model" and e.speculative_config() is None


def test_llm_fake_run_report_shape(tmp_path, patched):
    rc = bench.main(["--suite", "llm", "--fake", "--reps", "3", "--warmup", "2", "--out-dir", str(tmp_path)])
    assert rc == 0
    rows = read_rows(only(tmp_path, ".jsonl"))
    assert {r["model"] for r in rows} == set(EXPECTED_ROSTER)
    assert any("dflash2-linear" in r["model"] for r in rows) and any("dflash2-ddtree" in r["model"] for r in rows)
    for model in EXPECTED_ROSTER:
        by_case = {r["case"]: r for r in rows if r["model"] == model}
        assert set(by_case) == {"native", "served", "kv_reuse", "tool_f1"}
        assert all(r["status"] == "ok" and r["provenance"] == "Fake" for r in by_case.values())
        native = by_case["native"]
        for key in ("ttft_s", "prompt_time_s", "decode_tps", "generated_tokens", "decoded_tokens"):
            assert set(native[key]) == {"p50", "p95", "mean", "n"} and native[key]["n"] == 3
        assert native["tok_per_joule"] is not None
        assert "scheduling_delta" in native and "acceptance_length" in native
        served = by_case["served"]
        assert served["ttft_s"]["n"] == 3 and served["decode_tps"]["n"] == 3
        kv = by_case["kv_reuse"]
        assert set(kv) >= {"turns", "matched_tokens", "reused_tokens", "reuse_ratio", "counters_before", "counters_after",
                           "scheduling_delta"}
        f1 = by_case["tool_f1"]
        assert f1["n_cases"] == 12 and 0.0 <= f1["f1_macro"] <= 1.0 and 0.0 <= f1["f1_micro"] <= 1.0
        assert len(f1["case_ids"]) == 12 and set(f1["by_group"]) == {"single", "compound", "ambiguous", "out_of_scope"}
    ifb = {r["model"]: r for r in rows if r["case"] == "native"}
    assert ifb[EXPECTED_ROSTER[1]]["acceptance_length"] == pytest.approx(3.0)
    assert ifb[EXPECTED_ROSTER[0]]["acceptance_length"] is None
    assert {r["model"]: r for r in rows if r["case"] == "kv_reuse"}[EXPECTED_ROSTER[0]]["reuse_ratio"] is None


def test_stratified_selection_deterministic_and_covers_groups():
    cases = bench.load_tool_cases(bench.DEFAULT_TOOL_CASES)
    a = bench.stratified_cases(cases, 12, seed=42)
    b = bench.stratified_cases(cases, 12, seed=42)
    assert [c["id"] for c in a] == [c["id"] for c in b]
    assert len(a) == 12 and len({c["id"] for c in a}) == 12
    assert {c["group"] for c in a} == {c["group"] for c in cases}
    assert [c["id"] for c in bench.stratified_cases(cases, 12, seed=7)] != [c["id"] for c in a]
    counts = {}
    for c in a:
        counts[c["group"]] = counts.get(c["group"], 0) + 1
    assert counts == {"single": 4, "compound": 4, "ambiguous": 2, "out_of_scope": 2}


def test_stratified_selection_small_inputs():
    cases = [{"id": "a1", "group": "a"}, {"id": "b1", "group": "b"}]
    assert len(bench.stratified_cases(cases, 12, seed=1)) == 2
    assert bench.stratified_cases([], 12, seed=1) == []


def test_load_tool_cases_reads_jsonl(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"id": "x", "group": "g", "phrase": "p", "expected_calls": []}\n\n')
    assert bench.load_tool_cases(p) == [{"id": "x", "group": "g", "phrase": "p", "expected_calls": []}]


def test_tool_f1_scorer_known_cases():
    case = {"expected_calls": [{"tool": "find_places"}, {"tool": "navigate_to"}],
            "alternatives": [[{"tool": "shop_find_places"}, {"tool": "navigate_to"}]]}
    assert bench.score_tool_case(case, ["find_places", "navigate_to"])["f1"] == 1.0
    assert bench.score_tool_case(case, ["navigate_to", "find_places"])["f1"] == 1.0
    assert bench.score_tool_case(case, ["shop_find_places", "navigate_to"])["f1"] == 1.0
    half = bench.score_tool_case(case, ["navigate_to"])
    assert (half["tp"], half["fp"], half["fn"]) == (1, 0, 1) and half["f1"] == pytest.approx(2 / 3)
    extra = bench.score_tool_case(case, ["find_places", "navigate_to", "get_weather"])
    assert (extra["tp"], extra["fp"], extra["fn"]) == (2, 1, 0) and extra["f1"] == pytest.approx(0.8)
    assert bench.score_tool_case(case, [])["f1"] == 0.0
    none_case = {"expected_calls": []}
    assert bench.score_tool_case(none_case, [])["f1"] == 1.0
    assert bench.score_tool_case(none_case, ["get_weather"])["f1"] == 0.0


def test_aggregate_f1():
    scores = [{"tp": 1, "fp": 0, "fn": 1, "f1": 2 / 3, "group": "g"}, {"tp": 0, "fp": 0, "fn": 0, "f1": 1.0, "group": "g"}]
    agg = bench.aggregate_f1(scores)
    assert agg["f1_macro"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert agg["f1_micro"] == pytest.approx(2 / 3)
    assert bench.aggregate_f1([])["f1_macro"] is None


def test_kv_reuse_ratio_none_when_matched_zero():
    zero = {"matched_tokens": 5, "reused_tokens": 0, "hit_sequences": 1, "admitted_sequences": 1}
    out = bench.kv_reuse_delta(zero, dict(zero))
    assert out["matched_tokens"] == 0 and out["reuse_ratio"] is None
    after = {"matched_tokens": 105, "reused_tokens": 80, "hit_sequences": 4, "admitted_sequences": 5}
    out = bench.kv_reuse_delta(zero, after)
    assert out["matched_tokens"] == 100 and out["reused_tokens"] == 80 and out["reuse_ratio"] == pytest.approx(0.8)
    assert out["hit_sequences"] == 3 and out["admitted_sequences"] == 4
    assert bench.kv_reuse_delta(None, after)["reuse_ratio"] is None
    assert bench.kv_reuse_delta(zero, None)["matched_tokens"] is None


def test_acceptance_length_from_step_deltas():
    before = {"decode_steps": 10, "step_tokens": 20, "queued": 3, "queue_latency_max_us": 5}
    after = {"decode_steps": 20, "step_tokens": 50, "queued": 1, "queue_latency_max_us": 9}
    delta = bench.scheduling_delta(before, after)
    assert delta == {"decode_steps": 10, "step_tokens": 30}
    assert bench.acceptance_length(delta) == pytest.approx(3.0)
    assert bench.acceptance_length({"decode_steps": 0, "step_tokens": 4}) is None
    assert bench.acceptance_length({"decode_steps": 4}) is None
    assert bench.acceptance_length(None) is None
    assert bench.scheduling_delta(None, after) is None and bench.scheduling_delta(before, None) is None


def test_every_llm_request_carries_temperature_zero_and_seed_42(tmp_path, patched, monkeypatch):
    seen = []

    class Spy(bench.FakeLLMBackend):
        def served_chat(self, body):
            seen.append(("served", body))
            return super().served_chat(body)

        def native_generate(self, messages, max_tokens, sampling):
            seen.append(("native", sampling))
            return super().native_generate(messages, max_tokens, sampling)

    monkeypatch.setattr(bench, "FakeLLMBackend", Spy)
    bench.main(["--suite", "llm", "--fake", "--models", "Qwen/Qwen3.5-0.8B", "--reps", "2", "--warmup", "1",
                "--out-dir", str(tmp_path)])
    kinds = {k for k, _ in seen}
    assert kinds == {"served", "native"}
    for _kind, payload in seen:
        assert payload["temperature"] == 0 and payload["seed"] == 42


class _Line:
    @staticmethod
    def sse(obj):
        return "data: " + json.dumps(obj) + "\n\n"


def _chunk(delta, finish=None):
    return _Line.sse({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


def test_edge_backend_served_chat_parses_sse_and_builds_request():
    captured = {}

    class Req:
        def __init__(self, **payload):
            captured.update(payload)

    class Serving:
        async def stream_chat_completion(self, request):
            yield _chunk({"role": "assistant", "content": ""})
            yield _chunk({"tool_calls": [{"index": 0, "id": "c0", "type": "function",
                                          "function": {"name": "set_climate", "arguments": ""}}]})
            yield _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]})
            yield _chunk({"tool_calls": [{"index": 1, "id": "c1", "type": "function",
                                          "function": {"name": "navigate_to", "arguments": "{}"}}]})
            yield _chunk({}, "tool_calls")
            yield _Line.sse({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 5}})
            yield "data: [DONE]\n\n"

    backend = bench.EdgeLlmBackend(bench.llm_entry("Qwen/Qwen3.5-0.8B"), {"engine_cache_max_size_gb": 250.0})
    backend._serving, backend._request_cls = Serving(), Req
    try:
        out = backend.served_chat({"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "seed": 42})
    finally:
        backend._loop.close()
    assert out["tool_names"] == ["set_climate", "navigate_to"]
    assert out["completion_tokens"] == 5 and out["ttft_s"] is not None
    assert captured["stream"] is True and captured["stream_options"] == {"include_usage": True}
    assert captured["temperature"] == 0 and captured["seed"] == 42


def test_edge_backend_native_generate_uses_on_metrics():
    class Metrics:
        time_to_first_token = 0.05
        prompt_time = 0.04
        decode_tokens_per_second = 120.0
        generated_tokens = 33
        decoded_tokens = 32
        processed_prompt_tokens = 10

    class Delta:
        text = "x"

    class Llm:
        def __init__(self):
            self.kwargs = None

        def generate_stream(self, messages, params, *, on_metrics=None, **kw):
            self.kwargs = (messages, params, kw)
            yield Delta()
            on_metrics(Metrics())

    backend = bench.EdgeLlmBackend(bench.llm_entry("Qwen/Qwen3.5-0.8B"), {"engine_cache_max_size_gb": 250.0})
    llm = Llm()
    backend._llm = llm
    made = {}

    class Params:
        def __init__(self, **kw):
            made.update(kw)

    backend._sampling_cls = Params
    try:
        out = backend.native_generate([{"role": "user", "content": "x"}], 64, {"temperature": 0, "seed": 42})
    finally:
        backend._loop.close()
    assert made == {"temperature": 0, "seed": 42, "max_tokens": 64}
    assert out == {"ttft_s": 0.05, "prompt_time_s": 0.04, "decode_tps": 120.0, "generated_tokens": 33,
                   "decoded_tokens": 32, "tokens": 33}


def test_edge_backend_load_fails_cleanly_without_runtime_and_close_is_safe():
    backend = bench.EdgeLlmBackend(bench.llm_entry("Qwen/Qwen3.5-0.8B"), {"engine_cache_max_size_gb": 250.0})
    with pytest.raises(ImportError):
        backend.load()
    backend.close()
    backend.close()


# --------------------------------------------------------------------------- llm suite review fixes


def test_measure_after_warmup_hook_runs_between_warmup_and_window():
    order = []

    class Sampler:
        @contextlib.contextmanager
        def window(self, **kw):
            order.append("window_open")
            yield {}

    bench.measure(lambda: order.append("call"), warmup=2, reps=2, sampler=Sampler(),
                  after_warmup=lambda: order.append("hook"))
    assert order == ["call", "call", "hook", "window_open", "call", "call"]


def test_native_scheduling_delta_and_acceptance_exclude_warmup(tmp_path):
    ctx = make_ctx(tmp_path, "--fake", "--llm-ifb", "--warmup", "4", "--reps", "3")
    backend = bench.FakeLLMBackend("m", bench.llm_entry("Qwen/Qwen3.5-0.8B"), force_ifb=True)
    row = bench.LlmSuite._native(ctx, backend)
    assert row["scheduling_delta"]["decode_steps"] == 3 * 8
    assert row["scheduling_delta"]["step_tokens"] == 3 * 24
    assert row["acceptance_length"] == pytest.approx(3.0)


def test_served_path_disables_thinking_on_every_request(tmp_path, patched, monkeypatch):
    seen = []

    class Spy(bench.FakeLLMBackend):
        def served_chat(self, body):
            seen.append(body)
            return super().served_chat(body)

    monkeypatch.setattr(bench, "FakeLLMBackend", Spy)
    bench.main(["--suite", "llm", "--fake", "--models", "Qwen/Qwen3.5-0.8B", "--reps", "1", "--warmup", "0",
                "--out-dir", str(tmp_path)])
    assert seen
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in seen)
    assert any(b.get("tools") for b in seen)


# --------------------------------------------------------------------------- vlm suite

VLM_ROSTER = ["google/gemma-4-E4B-it", "google/gemma-4-12B-it", "nvidia/Nemotron-3.5-Bolt-E4B-BF16",
              "Qwen/Qwen3.5-4B"]


def _png_chunks(data: bytes):
    import struct
    import zlib

    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(tag + body) & 0xFFFFFFFF
        chunks.append((tag, body))
        pos += 12 + length
    return chunks


@pytest.mark.parametrize("maker", ["cabin_png", "qr_png"])
def test_synthetic_png_is_valid_672x960(maker):
    import struct
    import zlib

    data = getattr(bench, maker)()
    chunks = _png_chunks(data)
    assert chunks[0][0] == b"IHDR" and chunks[-1][0] == b"IEND"
    width, height, depth, color, _c, _f, _i = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (width, height, depth, color) == (672, 960, 8, 2)
    raw = zlib.decompress(b"".join(b for t, b in chunks if t == b"IDAT"))
    assert len(raw) == height * (1 + 3 * width)
    assert data == getattr(bench, maker)()
    assert len(set(raw[1 + 3 * width * 400:1 + 3 * width * 401])) >= 2 or len(set(raw)) >= 3


def test_cabin_and_qr_images_differ():
    assert bench.cabin_png() != bench.qr_png()


def test_vlm_output_validity_checker():
    pat = bench.VLM_REGEX
    good = '{"kind": "cabin", "count": 7}'
    assert bench.check_vlm_output(good, pat) == {"json_valid": True, "regex_match": True}
    fenced = "```json\n" + good + "\n```"
    assert bench.check_vlm_output(fenced, pat) == {"json_valid": True, "regex_match": False}
    assert bench.check_vlm_output('{"kind": "boat", "count": 7}', pat) == {"json_valid": True, "regex_match": False}
    assert bench.check_vlm_output("two seats", pat) == {"json_valid": False, "regex_match": False}
    assert bench.check_vlm_output("[1, 2]", pat)["json_valid"] is False
    assert bench.check_vlm_output("", pat) == {"json_valid": False, "regex_match": False}
    assert bench.check_vlm_output(None, pat) == {"json_valid": False, "regex_match": False}


def test_vlm_default_roster_and_flags():
    suite = bench.SUITES["vlm"]
    assert list(suite.default_models) == VLM_ROSTER
    args = bench.build_parser().parse_args(["--suite", "vlm"])
    assert args.image_dir is None and args.vlm_cache_dir == ""


def test_vlm_fake_run_report_shape_both_modes(tmp_path, patched):
    rc = bench.main(["--suite", "vlm", "--fake", "--reps", "4", "--warmup", "2", "--out-dir", str(tmp_path)])
    assert rc == 0
    rows = read_rows(only(tmp_path, ".jsonl"))
    assert {r["model"] for r in rows} == set(VLM_ROSTER)
    for model in VLM_ROSTER:
        mine = [r for r in rows if r["model"] == model]
        assert {r["mode"] for r in mine} == {"json_unconstrained", "regex_guided"}
        assert {r["image"] for r in mine} == {"cabin", "qr"}
        assert len(mine) == 4
        for r in mine:
            assert r["status"] == "ok" and r["provenance"] == "Fake" and r["suite"] == "vlm"
            assert r["case"] == f"{r['mode']}/{r['image']}"
            assert set(r["total_ms"]) == {"p50", "p95", "mean", "n"} and r["total_ms"]["n"] == 4
            assert r["total_ms"]["p50"] is not None
            assert r["vit_ms"]["n"] == 0 and r["vit_ms"]["p50"] is None
            assert r["forced_token_ratio"] is None
            assert set(r["validity"]) == {"n", "json_valid_rate", "regex_match_rate"} and r["validity"]["n"] == 4
            assert r["tok_per_joule"] is not None
        guided = [r for r in mine if r["mode"] == "regex_guided"]
        assert all(r["validity"]["regex_match_rate"] == 1.0 and r["validity"]["json_valid_rate"] == 1.0
                   for r in guided)
        free = [r for r in mine if r["mode"] == "json_unconstrained"]
        assert all(0.0 < r["validity"]["regex_match_rate"] < 1.0 for r in free)


def test_vlm_requests_carry_image_regex_jump_forward_and_fixed_sampling(tmp_path, patched, monkeypatch):
    seen = []

    class Spy(bench.FakeVlmBackend):
        def served_chat(self, body):
            seen.append(body)
            return super().served_chat(body)

    monkeypatch.setattr(bench, "FakeVlmBackend", Spy)
    bench.main(["--suite", "vlm", "--fake", "--models", VLM_ROSTER[0], "--reps", "1", "--warmup", "1",
                "--out-dir", str(tmp_path)])
    assert seen
    for body in seen:
        assert body["temperature"] == 0 and body["seed"] == 42
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        content = body["messages"][-1]["content"]
        image = next(c for c in content if c["type"] == "image_url")
        assert image["image_url"]["url"].startswith("data:image/png;base64,")
        assert any(c["type"] == "text" for c in content)
    guided = [b for b in seen if "guided_decoding" in b]
    free = [b for b in seen if "guided_decoding" not in b]
    assert guided and free and len(guided) == len(free)
    assert all(b["guided_decoding"] == {"regex": bench.VLM_REGEX, "jump_forward": True} for b in guided)
    assert all("response_format" not in b for b in seen)


def test_vlm_image_dir_uses_fixtures(tmp_path, patched, monkeypatch):
    images = tmp_path / "imgs"
    images.mkdir()
    (images / "front.png").write_bytes(bench.qr_png())
    (images / "ignore.txt").write_text("x")
    seen = []

    class Spy(bench.FakeVlmBackend):
        def served_chat(self, body):
            seen.append(body)
            return super().served_chat(body)

    monkeypatch.setattr(bench, "FakeVlmBackend", Spy)
    out = tmp_path / "out"
    bench.main(["--suite", "vlm", "--fake", "--models", VLM_ROSTER[0], "--reps", "1", "--warmup", "0",
                "--image-dir", str(images), "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert {r["image"] for r in rows} == {"front"}
    assert len(seen) == 2


def test_vlm_empty_image_dir_is_a_model_error(tmp_path, patched):
    empty = tmp_path / "none"
    empty.mkdir()
    rc = bench.main(["--suite", "vlm", "--fake", "--models", VLM_ROSTER[0], "--image-dir", str(empty),
                     "--out-dir", str(tmp_path / "o")])
    rows = read_rows(only(tmp_path / "o", ".jsonl"))
    assert rc == 1 and rows[0]["status"] == "error" and "image" in rows[0]["error"]


def test_vlm_aggregates_vit_and_forced_tokens_when_backend_exposes_them(tmp_path):
    ctx = make_ctx(tmp_path, "--fake", "--warmup", "1", "--reps", "3")

    class Exposing(bench.FakeVlmBackend):
        def served_chat(self, body):
            out = super().served_chat(body)
            out.update(vit_ms=12.0, forced_tokens=4, completion_tokens=16)
            return out

    suite = bench.SUITES["vlm"]
    image = bench.VlmImage("cabin", "image/png", bench.cabin_png())
    row = suite._case(ctx, Exposing("m"), image, "regex_guided")
    assert row["vit_ms"]["p50"] == 12.0 and row["vit_ms"]["n"] == 3
    assert row["forced_token_ratio"] == pytest.approx(0.25)


def test_edge_vlm_backend_kwargs_and_close_safe():
    backend = bench.EdgeVlmBackend("google/gemma-4-E4B-it", {"engine_cache_max_size_gb": 250.0}, cache_dir="")
    kw = backend._kwargs
    assert kw["engine_cache_max_size_gb"] == 250.0
    assert kw["max_image_tokens"] > 0 and kw["max_image_tokens_per_image"] > 0
    assert "context_cache_config" not in kw
    with pytest.raises(ImportError):
        backend.load()
    backend.close()
    backend.close()


# --------------------------------------------------------------------------- vlm image loading (before engines)


def test_vlm_bad_image_dir_fails_before_any_backend_is_built(tmp_path, patched, monkeypatch):
    built = []

    class Counting(bench.FakeVlmBackend):
        def __init__(self, *a, **kw):
            built.append(a)
            super().__init__(*a, **kw)

    monkeypatch.setattr(bench, "FakeVlmBackend", Counting)
    out = tmp_path / "out"
    rc = bench.main(["--suite", "vlm", "--fake", "--models", VLM_ROSTER[0], VLM_ROSTER[1],
                     "--image-dir", str(tmp_path / "missing"), "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert built == []
    assert rc == 1 and len(rows) == 1
    assert rows[0]["status"] == "error" and rows[0]["case"] == "setup"


def test_vlm_images_are_loaded_once_for_several_models(tmp_path, patched, monkeypatch):
    calls = []
    real = bench.load_vlm_images
    monkeypatch.setattr(bench, "load_vlm_images", lambda d: calls.append(d) or real(d))
    bench.main(["--suite", "vlm", "--fake", "--models", *VLM_ROSTER[:3], "--reps", "1", "--warmup", "0",
                "--out-dir", str(tmp_path / "out")])
    assert len(calls) == 1


# --------------------------------------------------------------------------- audio helpers


def test_rtfx_math():
    assert bench.rtfx(3.0, 1.5) == pytest.approx(2.0)
    assert bench.rtfx(1.0, 4.0) == pytest.approx(0.25)
    assert bench.rtfx(1.0, 0.0) is None
    assert bench.rtfx(None, 1.0) is None
    assert bench.rtfx(1.0, None) is None


def test_pcm_seconds_is_24khz_pcm16_mono():
    assert bench.OMNI_SAMPLE_RATE == 24000
    assert bench.pcm_seconds(24000 * 2 * 2) == pytest.approx(2.0)
    assert bench.pcm_seconds(0) == 0.0


def test_levenshtein_known_values():
    assert bench.levenshtein("kitten", "sitting") == 3
    assert bench.levenshtein([], ["a", "b"]) == 2
    assert bench.levenshtein(["a", "b"], ["a", "b"]) == 0


def test_wer_and_cer_known_strings():
    assert bench.wer("the cat sat", "the cat sat down") == pytest.approx(1 / 3)
    assert bench.wer("Turn on the AC.", "turn on the ac") == 0.0
    assert bench.wer("one two three four", "one three four five") == pytest.approx(0.5)
    assert bench.cer("kitten", "sitting") == pytest.approx(3 / 6)
    assert bench.cer("abc", "abc") == 0.0
    assert bench.wer("", "anything") is None
    assert bench.cer("", "anything") is None
    assert bench.wer("hello", "") == 1.0


def test_wav_writer_reader_round_trip(tmp_path):
    pcm = b"".join(int(v).to_bytes(2, "little", signed=True) for v in (0, 1000, -1000, 32767, -32768, 5))
    path = tmp_path / "x.wav"
    bench.write_wav(path, pcm, 16000)
    clip = bench.read_wav(path)
    assert clip.pcm == pcm and clip.rate == 16000 and clip.channels == 1 and clip.width == 2
    assert clip.duration_s == pytest.approx(6 / 16000)
    assert bench.read_wav_bytes(bench.wav_bytes(pcm, 24000)).rate == 24000


def test_wav_round_trip_stereo(tmp_path):
    pcm = bytes(range(16))
    path = tmp_path / "s.wav"
    bench.write_wav(path, pcm, 8000, channels=2)
    clip = bench.read_wav(path)
    assert clip.channels == 2 and clip.pcm == pcm and clip.duration_s == pytest.approx(4 / 8000)


def test_synthetic_clips_have_no_reference():
    clips = bench.synthetic_clips()
    assert {c.name for c in clips} == {"synthetic_tone", "synthetic_silence"}
    assert all(c.reference is None and c.duration_s == pytest.approx(2.0) for c in clips)
    tone = bench.read_wav_bytes(next(c for c in clips if c.name == "synthetic_tone").data)
    silence = bench.read_wav_bytes(next(c for c in clips if c.name == "synthetic_silence").data)
    assert tone.rate == 16000 and set(silence.pcm) == {0} and set(tone.pcm) != {0}


def test_load_wav_dir_reads_optional_references(tmp_path):
    bench.write_wav(tmp_path / "a.wav", bytes(3200), 16000)
    bench.write_wav(tmp_path / "b.wav", bytes(6400), 16000)
    (tmp_path / "a.txt").write_text("turn on the heater\n")
    (tmp_path / "ignored.txt").write_text("x")
    clips = {c.name: c for c in bench.load_wav_dir(tmp_path)}
    assert set(clips) == {"a", "b"}
    assert clips["a"].reference == "turn on the heater" and clips["b"].reference is None
    assert clips["a"].duration_s == pytest.approx(0.1) and clips["b"].duration_s == pytest.approx(0.2)


def test_load_wav_dir_errors(tmp_path):
    with pytest.raises(ValueError, match="wav"):
        bench.load_wav_dir(tmp_path)
    with pytest.raises(OSError):
        bench.load_wav_dir(tmp_path / "missing")


def test_measure_reports_ram_peak():
    sampler = FakeSampler(HwSummary(sample_count=3, total_energy_j=1.0, ram_peak_mb=4096.0, ram_delta_mb=10.0))
    m = bench.measure(lambda: {"tokens": 1}, warmup=0, reps=1, sampler=sampler)
    assert m["ram_peak_mb"] == 4096.0 and bench.hw_fields(m)["ram_peak_mb"] == 4096.0
    assert bench.measure(lambda: None, warmup=0, reps=1, sampler=None)["ram_peak_mb"] is None


# --------------------------------------------------------------------------- omni suite


def test_omni_default_roster_and_flag(tmp_path):
    ctx = make_ctx(tmp_path, "--fake")
    assert bench.OMNI_DEFAULT_MODEL == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert bench.SUITES["omni"].roster(ctx) == [bench.OMNI_DEFAULT_MODEL]
    ctx = make_ctx(tmp_path, "--fake", "--omni-model", "/local/omni")
    assert bench.SUITES["omni"].roster(ctx) == ["/local/omni"]
    ctx = make_ctx(tmp_path, "--fake", "--models", "a", "b")
    assert bench.SUITES["omni"].roster(ctx) == ["a", "b"]


def test_omni_fake_run_report_shape(tmp_path, patched):
    out = tmp_path / "out"
    rc = bench.main(["--suite", "omni", "--fake", "--warmup", "1", "--reps", "3", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert rc == 0 and len(rows) == 1
    row = rows[0]
    assert row["suite"] == "omni" and row["case"] == "stream" and row["provenance"] == "Fake"
    assert row["model"] == bench.OMNI_DEFAULT_MODEL and row["status"] == "ok"
    for key in ("ttfa_ms", "ttft_ms", "rtfx", "text_tps", "audio_s"):
        assert row[key]["n"] == 3 and row[key]["p50"] is not None
    assert row["sample_rate"] == 24000 and row["sample_format"] == "pcm_s16le" and row["pcm_aligned"] is True
    assert row["reps"] == 3 and row["warmup"] == 1
    assert "ram_peak_mb" in row and "tok_per_joule" in row


class _OmniDelta:
    def __init__(self, text="", token_ids=(), audio_bytes=None):
        self.text = text
        self.token_ids = list(token_ids)
        self.audio_bytes = audio_bytes


def test_edge_omni_backend_measures_ttfa_rtfx_and_text_rate():
    seen = {}
    ticks = iter([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])

    class Llm:
        closed = 0

        def generate_stream_with_audio(self, messages, params, *, audio_params=None):
            seen.update(messages=messages, params=params, audio=audio_params)
            yield _OmniDelta(text="Hi", token_ids=[1])
            yield _OmniDelta(audio_bytes=bytes(24000 * 2))
            yield _OmniDelta(text=" there", token_ids=[2, 3])
            yield _OmniDelta(audio_bytes=bytes(24000 * 2))

        def close(self):
            self.closed += 1

    class Params:
        def __init__(self, **kw):
            self.kw = kw

    backend = bench.EdgeOmniBackend("m", {"engine_cache_max_size_gb": 250.0})
    backend._llm = Llm()
    backend._sampling_cls = Params
    backend._audio_cls = Params
    backend._clock = lambda: next(ticks)
    out = backend.generate("hello", 32, {"temperature": 0, "seed": 42})
    # clock: start=0, Hi=0.5, audio1=1.0, text2=1.5, audio2=2.0, end=3.0
    assert out["ttfa_s"] == pytest.approx(1.0)
    assert out["ttft_s"] == pytest.approx(0.5)
    assert out["total_s"] == pytest.approx(3.0)
    assert out["audio_s"] == pytest.approx(2.0) and out["pcm_bytes"] == 2 * 24000 * 2
    assert out["text_tokens"] == 3 and out["tokens"] == 3 and out["text"] == "Hi there"
    assert out["text_tps"] == pytest.approx(2 / 1.0)
    assert seen["params"].kw == {"temperature": 0, "seed": 42, "max_tokens": 32}
    assert seen["audio"].kw == {"talker_temperature": 0.0, "talker_top_k": 1}
    assert seen["messages"][-1]["role"] == "user"
    backend.close()
    backend.close()


def test_edge_omni_backend_kwargs_load_failure_and_close_safe():
    backend = bench.EdgeOmniBackend("m", {"engine_cache_max_size_gb": 250.0}, cache_dir="/c")
    assert backend._kwargs["engine_cache_max_size_gb"] == 250.0
    assert backend._kwargs["cache_dir"] == "/c" and backend._kwargs["max_batch_size"] == 1
    with pytest.raises(ImportError):
        backend.load()
    backend.close()


def test_omni_real_run_without_runtime_is_an_error_row(tmp_path, patched):
    out = tmp_path / "out"
    rc = bench.main(["--suite", "omni", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert rc == 1 and rows[0]["status"] == "error" and rows[0]["provenance"] == "Thor-Measured"


# --------------------------------------------------------------------------- asr suite


def test_asr_default_roster_and_flags(tmp_path):
    assert bench.ASR_MODELS == ("Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B")
    args = bench.build_parser().parse_args([])
    assert args.wav_dir is None and args.nemotron_asr_bundle is None and args.cuda_stt_url is None
    assert bench.SUITES["asr"].roster(make_ctx(tmp_path, "--fake")) == list(bench.ASR_MODELS)


def test_asr_fake_run_report_shape_with_and_without_references(tmp_path, patched):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    bench.write_wav(wavs / "ref.wav", bytes(32000), 16000)
    (wavs / "ref.txt").write_text("set the temperature to twenty two degrees")
    bench.write_wav(wavs / "noref.wav", bytes(16000), 16000)
    out = tmp_path / "out"
    rc = bench.main(["--suite", "asr", "--fake", "--warmup", "1", "--reps", "3", "--wav-dir", str(wavs),
                     "--out-dir", str(out)])
    rows = [r for r in read_rows(only(out, ".jsonl")) if r["model"] in bench.ASR_MODELS]
    assert rc == 0 and len(rows) == 4
    by = {(r["model"], r["case"]): r for r in rows}
    for model in bench.ASR_MODELS:
        ref, noref = by[(model, "ref")], by[(model, "noref")]
        assert ref["provenance"] == "Fake" and ref["duration_s"] == pytest.approx(1.0)
        assert ref["latency_ms"]["n"] == 3 and ref["rtfx"]["p50"] > 0
        assert ref["wer"] is not None and ref["cer"] is not None and ref["has_reference"] is True
        assert noref["wer"] is None and noref["cer"] is None and noref["has_reference"] is False
        assert "ram_peak_mb" in ref and "hypothesis" in ref


def test_asr_synthetic_inputs_have_none_wer(tmp_path, patched):
    out = tmp_path / "out"
    bench.main(["--suite", "asr", "--fake", "--models", bench.ASR_MODELS[0], "--reps", "1", "--warmup", "0",
                "--out-dir", str(out)])
    rows = [r for r in read_rows(only(out, ".jsonl")) if r["model"] == bench.ASR_MODELS[0]]
    assert {r["case"] for r in rows} == {"synthetic_tone", "synthetic_silence"}
    assert all(r["wer"] is None and r["cer"] is None for r in rows)


def test_asr_absent_optional_flags_are_recorded_as_skipped(tmp_path, patched, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("optional step must not run")

    monkeypatch.setattr(bench.subprocess, "run", boom)
    monkeypatch.setattr("urllib.request.urlopen", boom)
    out = tmp_path / "out"
    bench.main(["--suite", "asr", "--fake", "--reps", "1", "--warmup", "0", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    skipped = {r["model"]: r for r in rows if r["status"] == "skipped"}
    assert set(skipped) == {"nemotron-asr-bundle", "cuda-stt"}
    assert "--nemotron-asr-bundle" in skipped["nemotron-asr-bundle"]["error"]
    assert "--cuda-stt-url" in skipped["cuda-stt"]["error"]


def test_asr_optional_steps_in_fake_mode_never_touch_process_or_network(tmp_path, patched, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fake run must not spawn or connect")

    monkeypatch.setattr(bench.subprocess, "run", boom)
    monkeypatch.setattr("urllib.request.urlopen", boom)
    out = tmp_path / "out"
    bench.main(["--suite", "asr", "--fake", "--reps", "1", "--warmup", "0", "--models", bench.ASR_MODELS[0],
                "--nemotron-asr-bundle", "/bundle", "--cuda-stt-url", "http://stt.invalid/x",
                "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert {r["provenance"] for r in rows} == {"Fake"}
    nem = [r for r in rows if r["model"] == "nemotron-asr-bundle"]
    cuda = [r for r in rows if r["model"] == "cuda-stt"]
    assert len(nem) == 1 and nem[0]["status"] == "ok" and len(cuda) == 2 and all(r["status"] == "ok" for r in cuda)


def test_parse_nemotron_output_json_and_text():
    assert bench.parse_nemotron_output('{"latency_ms": 12.5, "rtfx": 40, "name": "x"}') == {
        "latency_ms": 12.5, "rtfx": 40.0}
    assert bench.parse_nemotron_output('log line\n{"stats": {"rtfx": 7.5}, "n": 3}\n') == {
        "stats.rtfx": 7.5, "n": 3.0}
    parsed = bench.parse_nemotron_output("loading...\nAvg latency: 15.25 ms\nRTFx = 30\n")
    assert parsed == {"avg_latency": 15.25, "rtfx": 30.0}
    assert bench.parse_nemotron_output("nothing numeric here") is None
    assert bench.parse_nemotron_output("") is None


def _completed(stdout, returncode=0, stderr=""):
    return subprocess.CompletedProcess(["x"], returncode, stdout, stderr)


def test_nemotron_real_run_parses_output_and_keeps_raw_when_unparsable(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return _completed(seen["stdout"])

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    ctx = make_ctx(tmp_path, "--nemotron-asr-bundle", str(tmp_path))
    suite = bench.SUITES["asr"]

    seen["stdout"] = "rtfx: 55.5\n"
    suite.finish(ctx)
    row = next(r for r in ctx.writer.rows if r["model"] == "nemotron-asr-bundle")
    assert row["status"] == "ok" and row["parsed"] == {"rtfx": 55.5} and row["raw_output"] == "rtfx: 55.5"
    assert seen["cmd"][-1] == "--benchmark" and seen["cmd"][0].endswith("nemotron_asr_inference")
    assert seen["kw"]["cwd"] == str(tmp_path) and seen["kw"]["timeout"] > 0

    ctx = make_ctx(tmp_path, "--nemotron-asr-bundle", str(tmp_path), run_id="r2")
    seen["stdout"] = "garbled output without numbers"
    suite.finish(ctx)
    row = next(r for r in ctx.writer.rows if r["model"] == "nemotron-asr-bundle")
    assert row["status"] == "ok" and row["parsed"] is None
    assert row["raw_output"] == "garbled output without numbers"


def test_nemotron_failure_modes_become_error_rows_with_raw_output(tmp_path, monkeypatch):
    suite = bench.SUITES["asr"]
    monkeypatch.setattr(bench.subprocess, "run", lambda cmd, **kw: _completed("partial", 3, "bad"))
    ctx = make_ctx(tmp_path, "--nemotron-asr-bundle", str(tmp_path))
    suite.finish(ctx)
    row = next(r for r in ctx.writer.rows if r["model"] == "nemotron-asr-bundle")
    assert row["status"] == "error" and "3" in row["error"] and "partial" in row["raw_output"]

    def missing(cmd, **kw):
        raise FileNotFoundError("nemotron_asr_inference")

    monkeypatch.setattr(bench.subprocess, "run", missing)
    ctx = make_ctx(tmp_path, "--nemotron-asr-bundle", str(tmp_path), run_id="r2")
    suite.finish(ctx)
    row = next(r for r in ctx.writer.rows if r["model"] == "nemotron-asr-bundle")
    assert row["status"] == "error" and "FileNotFoundError" in row["error"]


class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_post_wav_uses_urllib_post_and_parses_json_or_text(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["req"], seen["timeout"] = req, timeout
        return _Resp(seen["body"])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    seen["body"] = b'{"text": "hello there"}'
    assert bench.post_wav("http://stt.invalid/transcribe", b"RIFFdata") == "hello there"
    assert seen["req"].get_method() == "POST" and seen["req"].data == b"RIFFdata"
    assert seen["req"].get_header("Content-type") == "audio/wav" and seen["timeout"] > 0
    seen["body"] = b"plain words\n"
    assert bench.post_wav("http://stt.invalid/transcribe", b"x") == "plain words"
    with pytest.raises(ValueError, match="http"):
        bench.post_wav("file:///etc/passwd", b"x")


def test_cuda_stt_real_run_posts_each_clip(tmp_path, monkeypatch):
    posts = []

    def fake_urlopen(req, timeout=None):
        posts.append(req.data)
        return _Resp(b'{"text": "ok"}')

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ctx = make_ctx(tmp_path, "--cuda-stt-url", "http://stt.invalid/x", "--warmup", "1", "--reps", "2")
    suite = bench.SUITES["asr"]
    suite.prepare(ctx)
    suite.finish(ctx)
    rows = [r for r in ctx.writer.rows if r["model"] == "cuda-stt"]
    assert {r["case"] for r in rows} == {"synthetic_tone", "synthetic_silence"} and all(r["status"] == "ok" for r in rows)
    assert len(posts) == 2 * 3 and all(r["provenance"] == "Thor-Measured" for r in rows)
    assert all(r["wer"] is None and r["hypothesis"] == "ok" for r in rows)


def test_asr_real_run_without_runtime_errors_models_and_still_records_skipped(tmp_path, patched):
    out = tmp_path / "out"
    rc = bench.main(["--suite", "asr", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    errors = [r for r in rows if r["status"] == "error"]
    assert rc == 1 and {r["model"] for r in errors} == set(bench.ASR_MODELS)
    assert {r["model"] for r in rows if r["status"] == "skipped"} == {"nemotron-asr-bundle", "cuda-stt"}


def test_asr_bad_wav_dir_fails_before_any_backend(tmp_path, patched, monkeypatch):
    built = []
    monkeypatch.setattr(bench, "FakeAsrBackend", type("C", (bench.FakeAsrBackend,), {
        "__init__": lambda self, *a, **k: (built.append(a), bench.FakeBackend.__init__(self, *a, **k))[1]}))
    out = tmp_path / "out"
    rc = bench.main(["--suite", "asr", "--fake", "--wav-dir", str(tmp_path / "missing"), "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert built == [] and rc == 1
    assert rows[0]["status"] == "error" and rows[0]["case"] == "setup"
    assert {r["model"] for r in rows if r["status"] == "skipped"} == {"nemotron-asr-bundle", "cuda-stt"}


def test_edge_asr_backend_calls_transcription_with_an_upload_object():
    seen = {}

    class Serving:
        async def transcribe(self, file, *, model="", prompt="", language="", temperature=0.0):
            seen["raw"] = await file.read(1 << 20)
            seen["name"] = file.filename
            seen["kw"] = {"model": model, "prompt": prompt, "language": language, "temperature": temperature}
            return type("R", (), {"text": "turn on the heater", "language": "English"})()

    backend = bench.EdgeAsrBackend("Qwen/Qwen3-ASR-0.6B", {"engine_cache_max_size_gb": 250.0})
    backend._serving = Serving()
    clip = bench.WavClip("c", b"RIFFwav", 1.5, None)
    try:
        out = backend.transcribe(clip, {"temperature": 0, "seed": 42})
    finally:
        backend._loop.close()
    assert seen["raw"] == b"RIFFwav" and seen["name"] == "c.wav"
    assert seen["kw"]["temperature"] == 0.0
    assert out["text"] == "turn on the heater" and out["language"] == "English" and out["latency_s"] > 0


def test_edge_asr_backend_load_failure_and_close_safe():
    backend = bench.EdgeAsrBackend("m", {"engine_cache_max_size_gb": 250.0}, cache_dir="")
    assert backend._kwargs["engine_cache_max_size_gb"] == 250.0
    with pytest.raises(ImportError):
        backend.load()
    backend.close()
    backend.close()


# --------------------------------------------------------------------------- tts suite


def test_tts_roster_and_prompts():
    assert bench.TTS_MODELS == ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                                "UrocyonF/Qwen3-TTS-12Hz-1.7B-NVFP4")
    assert len(bench.TTS_PROMPTS) == 10 and len(set(bench.TTS_PROMPTS)) == 10
    assert all(isinstance(p, str) and p.strip() for p in bench.TTS_PROMPTS)


def test_tts_fake_run_report_shape(tmp_path, patched):
    out = tmp_path / "out"
    rc = bench.main(["--suite", "tts", "--fake", "--warmup", "2", "--reps", "20", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert rc == 0 and len(rows) == 3 * 11
    for model in bench.TTS_MODELS:
        mine = [r for r in rows if r["model"] == model]
        overall = next(r for r in mine if r["case"] == "all")
        assert overall["provenance"] == "Fake" and overall["reps"] == 20 and overall["warmup"] == 2
        assert overall["ttfa_ms"]["n"] == 20 and overall["rtfx"]["p50"] > 0
        assert overall["sample_rate"] == 24000 and "ram_peak_mb" in overall
        per = [r for r in mine if r["case"].startswith("prompt_")]
        assert [r["case"] for r in per] == [f"prompt_{i:02d}" for i in range(1, 11)]
        assert all(r["n"] == 2 and r["prompt"] in bench.TTS_PROMPTS and r["ttfa_ms"] > 0 for r in per)


def test_tts_prompt_cycle_restarts_after_warmup(tmp_path, patched, monkeypatch):
    spoken = []

    class Spy(bench.FakeTtsBackend):
        def speak(self, text, sampling):
            spoken.append(text)
            return super().speak(text, sampling)

    monkeypatch.setattr(bench, "FakeTtsBackend", Spy)
    bench.main(["--suite", "tts", "--fake", "--models", bench.TTS_MODELS[0], "--warmup", "3", "--reps", "10",
                "--out-dir", str(tmp_path / "out")])
    assert spoken[3:] == list(bench.TTS_PROMPTS)


class _AudioDelta:
    def __init__(self, audio_bytes):
        self.audio_bytes = audio_bytes


def test_edge_tts_backend_measures_ttfa_and_audio_seconds():
    ticks = iter([0.0, 0.25, 2.0])
    seen = {}

    class Tts:
        closed = 0

        def generate_speech_stream(self, text, audio_params=None):
            seen["text"], seen["audio"] = text, audio_params
            yield _AudioDelta(bytes(24000 * 2))
            yield _AudioDelta(bytes(24000 * 2))

        def close(self):
            self.closed += 1

    class Params:
        def __init__(self, **kw):
            self.kw = kw

    backend = bench.EdgeTtsBackend("m", {"engine_cache_max_size_gb": 250.0})
    backend._tts = Tts()
    backend._audio_cls = Params
    backend._clock = lambda: next(ticks)
    out = backend.speak("say this", {"temperature": 0, "seed": 42})
    assert out["ttfa_s"] == pytest.approx(0.25) and out["total_s"] == pytest.approx(2.0)
    assert out["audio_s"] == pytest.approx(2.0) and out["pcm_bytes"] == 96000
    assert seen["text"] == "say this" and seen["audio"].kw == {"talker_temperature": 0.0, "talker_top_k": 1}
    backend.close()
    backend.close()


def test_edge_tts_backend_load_failure_and_close_safe():
    backend = bench.EdgeTtsBackend("m", {"engine_cache_max_size_gb": 250.0}, cache_dir="/c")
    assert backend._kwargs["engine_cache_max_size_gb"] == 250.0 and backend._kwargs["cache_dir"] == "/c"
    with pytest.raises(ImportError):
        backend.load()
    backend.close()


def test_tts_failing_model_does_not_stop_the_roster(tmp_path, patched, monkeypatch):
    class Failing(bench.FakeTtsBackend):
        def __init__(self, model):
            super().__init__(model, fail_on_load=model == bench.TTS_MODELS[0])

    monkeypatch.setattr(bench, "FakeTtsBackend", Failing)
    out = tmp_path / "out"
    rc = bench.main(["--suite", "tts", "--fake", "--reps", "10", "--warmup", "0", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert rc == 0
    assert [r["status"] for r in rows if r["model"] == bench.TTS_MODELS[0]] == ["error"]
    assert sum(1 for r in rows if r["status"] == "ok") == 2 * 11


def test_all_audio_suites_run_in_fake_all(tmp_path, patched):
    out = tmp_path / "out"
    rc = bench.main(["--suite", "all", "--fake", "--reps", "1", "--warmup", "0", "--out-dir", str(out)])
    rows = read_rows(only(out, ".jsonl"))
    assert rc == 0 and {r["suite"] for r in rows} == {"llm", "vlm", "omni", "asr", "tts"}
    assert {r["provenance"] for r in rows} == {"Fake"}
    assert not any(r["status"] == "error" for r in rows)


# --------------------------------------------------------------------------- fix round 1


@pytest.mark.parametrize("text", ["Version: 1.2.3", "time 12:30:45", "Version: 1.2.3\nclock: 12:30:45\nbuild = 1e-3x9"])
def test_nemotron_text_parser_rejects_partial_numbers(text):
    assert bench.parse_nemotron_output(text) is None


def test_nemotron_text_parser_accepts_units_and_scientific():
    parsed = bench.parse_nemotron_output("latency_ms: 12.5 ms\nrtfx: 1e3\nspeed = 2.5x\nutil: 80%\nlat: -1.5E-3 s\n")
    assert parsed == {"latency_ms": 12.5, "rtfx": 1000.0, "speed": 2.5, "util": 80.0, "lat": -0.0015}


def test_nemotron_raw_output_is_kept_truncated_even_when_parsed(tmp_path, monkeypatch):
    big = "rtfx: 5\n" + "x" * 10000
    monkeypatch.setattr(bench.subprocess, "run", lambda cmd, **kw: _completed(big))
    ctx = make_ctx(tmp_path, "--nemotron-asr-bundle", str(tmp_path))
    bench.SUITES["asr"].finish(ctx)
    row = next(r for r in ctx.writer.rows if r["model"] == "nemotron-asr-bundle")
    assert row["parsed"] == {"rtfx": 5.0} and 0 < len(row["raw_output"]) <= bench.RAW_OUTPUT_LIMIT


def test_nemotron_run_replaces_undecodable_bytes(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return _completed("rtfx: 1")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    bench.run_nemotron_benchmark(tmp_path)
    assert seen["errors"] == "replace"


def test_nemotron_crash_does_not_stop_cuda_stt_step(tmp_path, monkeypatch):
    def crash(cmd, **kw):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")

    monkeypatch.setattr(bench.subprocess, "run", crash)
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: _Resp(b'{"text": "ok"}'))
    ctx = make_ctx(tmp_path, "--nemotron-asr-bundle", str(tmp_path), "--cuda-stt-url", "http://stt.invalid/x",
                   "--warmup", "0", "--reps", "1")
    suite = bench.SUITES["asr"]
    suite.prepare(ctx)
    suite.finish(ctx)
    nem = [r for r in ctx.writer.rows if r["model"] == "nemotron-asr-bundle"]
    cuda = [r for r in ctx.writer.rows if r["model"] == "cuda-stt"]
    assert nem[0]["status"] == "error" and cuda and all(r["status"] == "ok" for r in cuda)


def test_asr_failing_clip_gets_error_row_and_remaining_clips_run(tmp_path, patched, monkeypatch):
    class Flaky(bench.FakeAsrBackend):
        def transcribe(self, clip, sampling):
            if clip.name == "synthetic_tone":
                raise RuntimeError("decode failed")
            return super().transcribe(clip, sampling)

    monkeypatch.setattr(bench, "FakeAsrBackend", Flaky)
    out = tmp_path / "out"
    bench.main(["--suite", "asr", "--fake", "--models", bench.ASR_MODELS[0], "--reps", "1", "--warmup", "0",
                "--out-dir", str(out)])
    rows = [r for r in read_rows(only(out, ".jsonl")) if r["model"] == bench.ASR_MODELS[0]]
    by = {r["case"]: r for r in rows}
    assert by["synthetic_tone"]["status"] == "error" and "decode failed" in by["synthetic_tone"]["error"]
    assert by["synthetic_silence"]["status"] == "ok"


def test_native_generate_maps_engine_unavailable_zeros_to_none():
    class Metrics:
        time_to_first_token = 0.05
        prompt_time = 0.0
        generation_time = 0.0
        decode_tokens_per_second = 0.0
        generated_tokens = 0
        decoded_tokens = 0

    class Llm:
        def generate_stream(self, messages, params, *, on_metrics=None, **kw):
            yield object()
            on_metrics(Metrics())

    backend = bench.EdgeLlmBackend(bench.llm_entry("Qwen/Qwen3.5-0.8B"), {"engine_cache_max_size_gb": 250.0})
    backend._llm = Llm()
    backend._sampling_cls = lambda **kw: kw
    try:
        out = backend.native_generate([{"role": "user", "content": "x"}], 8, {"temperature": 0})
    finally:
        backend._loop.close()
    assert out["ttft_s"] == 0.05
    assert out["prompt_time_s"] is None and out["decode_tps"] is None
    assert out["generated_tokens"] is None and out["decoded_tokens"] is None
    assert out["tokens"] == 0


def test_llm_native_row_has_none_percentiles_when_engine_reports_zeros(tmp_path, patched, monkeypatch):
    class Zeros(bench.FakeLLMBackend):
        def native_generate(self, messages, max_tokens, sampling):
            return {"ttft_s": 0.05, "prompt_time_s": None, "decode_tps": None,
                    "generated_tokens": None, "decoded_tokens": None, "tokens": 0}

    monkeypatch.setattr(bench, "FakeLLMBackend", Zeros)
    bench.main(["--suite", "llm", "--fake", "--models", bench.SUITES["llm"].default_models[0],
                "--reps", "3", "--warmup", "0", "--out-dir", str(tmp_path)])
    native = next(r for r in read_rows(only(tmp_path, ".jsonl")) if r["case"] == "native")
    assert native["status"] == "ok"
    for key in ("prompt_time_s", "decode_tps", "generated_tokens", "decoded_tokens"):
        assert native[key] == {"p50": None, "p95": None, "mean": None, "n": 0}


def test_vlm_failing_case_gets_named_error_row_and_other_cases_run(tmp_path, patched, monkeypatch):
    class FlakyGuided(bench.FakeVlmBackend):
        def served_chat(self, body):
            if "guided_decoding" in body:
                raise RuntimeError("regex unsupported")
            return super().served_chat(body)

    monkeypatch.setattr(bench, "FakeVlmBackend", FlakyGuided)
    model = bench.SUITES["vlm"].default_models[0]
    bench.main(["--suite", "vlm", "--fake", "--models", model, "--reps", "2", "--warmup", "0",
                "--out-dir", str(tmp_path)])
    rows = read_rows(only(tmp_path, ".jsonl"))
    by = {r["case"]: r for r in rows}
    assert set(by) == {"json_unconstrained/cabin", "regex_guided/cabin",
                       "json_unconstrained/qr", "regex_guided/qr"}
    assert by["json_unconstrained/cabin"]["status"] == "ok" and by["json_unconstrained/qr"]["status"] == "ok"
    for case in ("regex_guided/cabin", "regex_guided/qr"):
        assert by[case]["status"] == "error" and "regex unsupported" in by[case]["error"]
    assert not any(r["case"] == "model" for r in rows)


def test_llm_failing_case_gets_named_error_row_and_other_cases_run(tmp_path, patched, monkeypatch):
    class Flaky(bench.FakeLLMBackend):
        def native_generate(self, messages, max_tokens, sampling):
            raise RuntimeError("native broke")

    monkeypatch.setattr(bench, "FakeLLMBackend", Flaky)
    model = bench.SUITES["llm"].default_models[0]
    bench.main(["--suite", "llm", "--fake", "--models", model, "--reps", "2", "--warmup", "0",
                "--out-dir", str(tmp_path)])
    rows = read_rows(only(tmp_path, ".jsonl"))
    by = {r["case"]: r for r in rows}
    assert list(by) == ["native", "served", "kv_reuse", "tool_f1"]
    assert by["native"]["status"] == "error" and "native broke" in by["native"]["error"]
    assert all(by[c]["status"] == "ok" for c in ("served", "kv_reuse", "tool_f1"))


def test_summary_is_written_when_a_suite_raises_mid_run(tmp_path, patched, monkeypatch):
    class Interrupted(bench.Suite):
        name = "boom"
        default_models = ("A",)

        def create_backend(self, ctx, model):
            return bench.FakeBackend(model)

        def run_model(self, ctx, model, backend, loaded):
            yield "first", {"v": 1}
            raise KeyboardInterrupt

    monkeypatch.setitem(bench.SUITES, "boom", Interrupted())
    monkeypatch.setattr(bench, "SUITE_ORDER", ("boom",))
    monkeypatch.setattr(bench, "SUITE_CHOICES", ("boom", "all"))
    with pytest.raises(KeyboardInterrupt):
        bench.main(["--suite", "boom", "--fake", "--out-dir", str(tmp_path)])
    summary = json.loads(only(tmp_path, ".json").read_text())
    assert summary["rows"] == 1 and summary["provenance"] == "Fake"
    assert not list(tmp_path.glob("*.tmp"))


def test_summary_write_is_atomic(tmp_path, monkeypatch):
    writer = bench.Writer(tmp_path, "r", "Fake")
    seen = []
    real = bench.os.replace
    monkeypatch.setattr(bench.os, "replace", lambda a, b: (seen.append(Path(b).name), real(a, b))[1])
    writer.write_summary()
    assert "r.json" in seen and json.loads(writer.summary_path.read_text())["run_id"] == "r"


def test_run_ids_generated_back_to_back_differ():
    ids = {bench.new_run_id() for _ in range(50)}
    assert len(ids) == 50


def test_audio_rows_are_labelled_non_deterministic(tmp_path, patched):
    bench.main(["--suite", "omni", "--fake", "--reps", "2", "--warmup", "0", "--out-dir", str(tmp_path / "o")])
    bench.main(["--suite", "tts", "--fake", "--reps", "10", "--warmup", "0", "--out-dir", str(tmp_path / "t")])
    omni = read_rows(only(tmp_path / "o", ".jsonl"))
    tts = read_rows(only(tmp_path / "t", ".jsonl"))
    for r in omni + [r for r in tts if r["case"] == "all"]:
        assert r["audio_deterministic"] is False


def test_unavailable_backend_stub_is_gone():
    assert not hasattr(bench, "_UnavailableBackend")
