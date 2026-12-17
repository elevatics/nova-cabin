import itertools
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


def test_ttft_lane_is_reported_and_sent(tmp_path, monkeypatch):
    lanes: list[str] = []
    real = bench.TrtClient.chat_completions

    def spy(self, body, *, lane="voice_rt", **kw):
        lanes.append(lane)
        return real(self, body, lane=lane, **kw)

    monkeypatch.setattr(bench.TrtClient, "chat_completions", spy)
    rc = bench.main(["ttft", "--fake", "--reps", "2", "--lane", "bg_bot", "--out", str(tmp_path / "t.json")])
    rep = json.loads((tmp_path / "t.json").read_text())
    assert rc == 0
    assert rep["metrics"]["lane"] == "bg_bot"
    assert lanes and set(lanes) == {"bg_bot"}


def test_ttft_lane_defaults_to_voice_rt(tmp_path):
    bench.main(["ttft", "--fake", "--reps", "1", "--out", str(tmp_path / "t.json")])
    assert json.loads((tmp_path / "t.json").read_text())["metrics"]["lane"] == "voice_rt"


def test_warm_prefix_fixture_is_realistic():
    system, tools, queries = bench.load_warm_prefix()
    assert 6000 <= len(system) + len(json.dumps(tools)) <= 9500
    assert len(tools) >= 15
    assert all(t["type"] == "function" and isinstance(t["function"]["parameters"], dict) for t in tools)
    assert len(queries) == 10


def test_warm_prefix_fake_reports_per_turn_and_reuse(tmp_path):
    rc = bench.main(["warm-prefix", "--fake", "--out", str(tmp_path / "w.json")])
    rep = json.loads((tmp_path / "w.json").read_text())
    m = rep["metrics"]
    assert rc == 0 and rep["provenance"] == "Fake"
    assert m["turns"] == 10 and m["lane"] == "voice_rt"
    assert {"ttft_p50_ms", "ttft_p95_ms"} <= m.keys()
    assert len(m["per_turn"]) == 10
    assert all({"ttft_ms", "prompt_tokens"} <= t.keys() for t in m["per_turn"])
    assert set(m["context_cache"]) == {
        "reused_tokens", "matched_tokens", "hit_sequences", "admitted_sequences", "reuse_ratio"}


def test_warm_prefix_history_grows_each_turn(monkeypatch, tmp_path):
    sizes: list[int] = []
    real = bench.TrtClient.chat_completions

    def spy(self, body, *, lane="voice_rt", **kw):
        sizes.append(len(body["messages"]))
        assert body["tools"] and body["temperature"] == 0 and body["max_tokens"] == 48
        return real(self, body, lane=lane, **kw)

    monkeypatch.setattr(bench.TrtClient, "chat_completions", spy)
    bench.main(["warm-prefix", "--fake", "--out", str(tmp_path / "w.json")])
    assert sizes == [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]


def test_cache_reuse_ratio():
    full = {"reused_tokens": 900, "matched_tokens": 1000, "hit_sequences": 9, "admitted_sequences": 10}
    assert bench.cache_reuse(full)["reuse_ratio"] == 0.9
    assert bench.cache_reuse({**full, "matched_tokens": 0})["reuse_ratio"] is None
    empty = bench.cache_reuse({})
    assert empty == {"reused_tokens": 0, "matched_tokens": 0, "hit_sequences": 0,
                     "admitted_sequences": 0, "reuse_ratio": None}


def _spy_bodies(monkeypatch) -> list[dict]:
    import copy

    bodies: list[dict] = []
    real = bench.TrtClient.chat_completions

    def spy(self, body, *, lane="voice_rt", **kw):
        bodies.append(copy.deepcopy(body))
        return real(self, body, lane=lane, **kw)

    monkeypatch.setattr(bench.TrtClient, "chat_completions", spy)
    return bodies


def test_warm_prefix_is_a_stable_prefix(monkeypatch, tmp_path):
    bodies = _spy_bodies(monkeypatch)
    bench.main(["warm-prefix", "--fake", "--out", str(tmp_path / "w.json")])
    assert len(bodies) == 10
    assert len({json.dumps(b["messages"][0]) for b in bodies}) == 1
    assert len({json.dumps(b["tools"]) for b in bodies}) == 1
    for prev, nxt in itertools.pairwise(bodies):
        assert nxt["messages"][: len(prev["messages"])] == prev["messages"]


def test_warm_prefix_survives_tool_call_only_replies(monkeypatch):
    import asyncio

    calls = [{"index": 0, "id": "call_a", "type": "function",
              "function": {"name": "navigate_to", "arguments": "{\"destination\": \"x\"}"}}]
    bodies = _spy_bodies(monkeypatch)

    async def go():
        async with bench.fake_daemon(tokens=0, delay_s=0.0, tool_calls=calls) as sock:
            return await bench.run_warm_prefix(sock, "main")

    m = asyncio.run(go())
    assert m["turns"] == 10 and len(m["per_turn"]) == 10
    assert all(t["ttft_ms"] >= 0 for t in m["per_turn"])
    second = bodies[1]["messages"]
    assert second[2]["role"] == "assistant" and second[2]["tool_calls"][0]["id"] == "call_a"
    assert second[2]["tool_calls"][0]["function"]["name"] == "navigate_to"
    assert second[3] == {"role": "tool", "tool_call_id": "call_a", "content": '{"ok": true}'}
    assert second[4]["role"] == "user"


def _spy_hints(monkeypatch) -> list[bool]:
    calls: list[bool] = []

    async def record(self, active):
        calls.append(active)

    monkeypatch.setattr(bench.TrtClient, "voice_hint", record)
    return calls


def test_ttft_realistic_mode_reports_and_hints(tmp_path, monkeypatch):
    calls = _spy_hints(monkeypatch)
    out = tmp_path / "t.json"
    rc = bench.main(["ttft", "--fake", "--reps", "3", "--hint-lead-ms", "5", "--gap-ms", "5", "--out", str(out)])
    m = json.loads(out.read_text())["metrics"]
    assert rc == 0
    assert m["hint_lead_ms"] == 5 and m["gap_ms"] == 5
    assert calls == [True, True, True]


def test_ttft_default_mode_sends_no_hint(tmp_path, monkeypatch):
    calls = _spy_hints(monkeypatch)
    out = tmp_path / "t.json"
    rc = bench.main(["ttft", "--fake", "--reps", "3", "--out", str(out)])
    m = json.loads(out.read_text())["metrics"]
    assert rc == 0
    assert calls == []
    assert m["hint_lead_ms"] == 0 and m["gap_ms"] == 0


def _preempt_once(monkeypatch):
    real = bench._timed_request
    state = {"raised": 0, "calls": 0}

    async def flaky(client, model, *, lane="voice_rt"):
        state["calls"] += 1
        if state["raised"] == 0 and state["calls"] == 2:
            state["raised"] += 1
            raise bench.TrtError("preempted", "yielded to voice")
        return await real(client, model, lane=lane)

    monkeypatch.setattr(bench, "_timed_request", flaky)
    return state


def test_ttft_background_lane_retries_preempted_reps(tmp_path, monkeypatch):
    state = _preempt_once(monkeypatch)
    rc = bench.main(["ttft", "--fake", "--reps", "3", "--lane", "bg_bot", "--out", str(tmp_path / "t.json")])
    m = json.loads((tmp_path / "t.json").read_text())["metrics"]
    assert rc == 0 and state["raised"] == 1
    assert m["preempted"] == 1 and m["reps"] == 3


def test_ttft_voice_lane_reports_zero_preempted_and_propagates_errors(tmp_path, monkeypatch):
    bench.main(["ttft", "--fake", "--reps", "1", "--out", str(tmp_path / "t.json")])
    assert json.loads((tmp_path / "t.json").read_text())["metrics"]["preempted"] == 0
    _preempt_once(monkeypatch)
    rc = bench.main(["ttft", "--fake", "--reps", "3", "--out", str(tmp_path / "v.json")])
    assert rc != 0 and not (tmp_path / "v.json").exists()


def test_ttft_preemption_on_a_measured_rep_keeps_rep_count(tmp_path, monkeypatch):
    real = bench._timed_request
    state = {"calls": 0, "raised": 0}
    samples: list[tuple] = []

    async def flaky(client, model, *, lane="voice_rt"):
        state["calls"] += 1
        if state["calls"] == bench.WARM_REQUESTS + 2 and not state["raised"]:
            state["raised"] += 1
            raise bench.TrtError("preempted", "yielded to voice")
        r = await real(client, model, lane=lane)
        if state["calls"] > bench.WARM_REQUESTS:
            samples.append(r)
        return r

    monkeypatch.setattr(bench, "_timed_request", flaky)
    rc = bench.main(["ttft", "--fake", "--reps", "3", "--lane", "bg_bot", "--out", str(tmp_path / "t.json")])
    m = json.loads((tmp_path / "t.json").read_text())["metrics"]
    assert rc == 0 and state["raised"] == 1
    assert m["preempted"] == 1 and m["reps"] == 3 and len(samples) == 3
