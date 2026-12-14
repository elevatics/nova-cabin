import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import bench_trt_m1a as bench


def test_ttft_report_shape(tmp_path):
    rc = bench.main(["ttft", "--fake", "--reps", "5", "--out", str(tmp_path / "t.json")])
    rep = json.loads((tmp_path / "t.json").read_text())
    assert rc == 0 and rep["provenance"] == "Fake"
    assert {"ttft_p50_ms", "ttft_p95_ms", "decode_tok_s_p50", "engine_stats"} <= rep["metrics"].keys()
    assert rep["timestamp"] and "ttft" in rep["command"]


def test_pause_report(tmp_path):
    rc = bench.main(["pause", "--fake", "--out", str(tmp_path / "p.json")])
    rep = json.loads((tmp_path / "p.json").read_text())
    assert rc == 0 and rep["provenance"] == "Fake"
    assert {"last_bg_token_after_voice_ms", "bg_resumed", "voice_ttft_ms"} <= rep["metrics"].keys()


def test_memory_report(tmp_path):
    rc = bench.main(["memory", "--fake", "--baseline-mb", "100", "--out", str(tmp_path / "m.json")])
    rep = json.loads((tmp_path / "m.json").read_text())
    assert rc == 0 and rep["provenance"] == "Fake"
    assert {"ram_used_mb", "delta_mb"} <= rep["metrics"].keys()


def test_provenance_label():
    assert bench.provenance(False) == "Thor-Measured"
    assert bench.provenance(True) == "Fake"


def test_pause_metrics_chunks_after_submit():
    m = bench.pause_metrics([0.5, 1.2, 1.5, 3.0], submit=1.0, voice_first=1.1, voice_end=2.0, bg_end=3.0, bg_error=None)
    assert m["last_bg_token_after_voice_ms"] == 500.0
    assert m["bg_resumed"] is True
    assert m["bg_finished_before_voice"] is False
    assert round(m["voice_ttft_ms"]) == 100


def test_pause_metrics_no_chunks_after_submit():
    m = bench.pause_metrics([0.5, 0.9], submit=1.0, voice_first=1.1, voice_end=2.0, bg_end=2.5, bg_error=None)
    assert m["last_bg_token_after_voice_ms"] is None
    assert m["bg_resumed"] is False
    assert m["bg_finished_before_voice"] is False


def test_pause_metrics_bg_finished_early():
    m = bench.pause_metrics([0.2, 0.4], submit=1.0, voice_first=1.1, voice_end=2.0, bg_end=0.5, bg_error="preempted")
    assert m["bg_finished_before_voice"] is True
    assert m["last_bg_token_after_voice_ms"] is None
