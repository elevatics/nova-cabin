import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from aio_helper import aio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.trt_broker.daemon import TrtDaemon
from cabin.trt_broker.engines import FakeEngine
from cabin.trt_broker.scheduler import LaneScheduler
from scripts import eval_thor_ensemble as ev

TOOL = [{"index": 0, "id": "c1", "function": {"name": "set_climate", "arguments": "{\"fan\": 5}"}}]
RESULT_KEYS = {
    "text", "raw_text", "tool_calls", "ttft_ms", "first_clause_ms", "total_ms", "tok_per_s",
    "decode_tok_per_s", "prefill_tok_per_s", "output_tokens", "thinking_tokens", "thinking_seen",
    "prompt_tokens", "thinking_leaked",
}


@aio
async def test_trt_eval_client_contract(tmp_path):
    sock = str(tmp_path / "d.sock")
    daemon = TrtDaemon({"main": FakeEngine("main", tokens=["Hello", " there."], tool_calls=TOOL)}, LaneScheduler(), sock)
    await daemon.start()
    try:
        client = ev.TrtEvalClient(sock)
        async with httpx.AsyncClient() as http:
            assert await client.warmup(http, "main") >= 0.0
            res = await client.chat_stream(
                http, "main", [{"role": "user", "content": "hi"}],
                tools=[], think=False, keep_alive="5m", max_tokens=32,
            )
        assert RESULT_KEYS <= res.keys()
        assert res["text"] == "Hello there."
        assert res["tool_calls"] == [{"id": "c1", "name": "set_climate", "args": {"fan": 5}}]
        assert res["output_tokens"] == 3
        assert res["ttft_ms"] <= res["total_ms"]
    finally:
        await daemon.close()


@pytest.fixture
def hermetic_settings(monkeypatch):
    for key in [k for k in os.environ if k.startswith(("TRT_", "OLLAMA_", "LLM_"))]:
        monkeypatch.delenv(key)
    monkeypatch.setattr(ev.Settings, "load", classmethod(lambda cls, env_file=None: cls({})))


def test_eval_backend_flag_offline(tmp_path, monkeypatch, hermetic_settings):
    def boom(*a, **k):
        raise AssertionError("ollama-only helper called for trt")

    for name in ("unload_all_loaded", "unload_ollama_model", "verify_models_resident",
                 "get_loaded_vram_gb", "get_loaded_models"):
        monkeypatch.setattr(ev, name, boom)
    rc = ev.main(["--offline", "--backend", "trt", "--stage", "1", "--models", "main",
                  "--tool-sample", "4", "--repeats", "1", "--out-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "leaderboard.json").read_text())
    assert [r["model"] for r in data["stage1"]] == ["main"]
    assert data["stage1"][0]["error"] == ""


def test_trt_backend_defaults_to_stage_one(tmp_path, hermetic_settings):
    rc = ev.main(["--offline", "--backend", "trt", "--tool-sample", "4", "--repeats", "1",
                  "--out-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "leaderboard.json").read_text())
    assert data["stage1"] and data["stage2"] == []


@pytest.mark.parametrize("extra", [["--stage", "2"], ["--ensembles", "E1a"], ["--stage", "1", "--models", "qwen4:latest"]])
def test_trt_backend_rejects_non_trt_roles(tmp_path, hermetic_settings, extra):
    with pytest.raises(ValueError, match="main"):
        ev.main(["--offline", "--backend", "trt", "--out-dir", str(tmp_path), *extra])


@aio
async def test_trt_eval_client_times_out_on_stuck_daemon(tmp_path):
    sock = str(tmp_path / "d.sock")
    daemon = TrtDaemon({"main": FakeEngine("main", first_delay_s=30.0)}, LaneScheduler(), sock)
    await daemon.start()
    try:
        client = ev.TrtEvalClient(sock, timeout_s=0.2)
        async with httpx.AsyncClient() as http:
            with pytest.raises(asyncio.TimeoutError):
                await client.warmup(http, "main")
            with pytest.raises(asyncio.TimeoutError):
                await client.chat_stream(http, "main", [{"role": "user", "content": "hi"}])
    finally:
        await daemon.close()
