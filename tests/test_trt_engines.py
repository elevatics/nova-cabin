import json
import subprocess
import sys
import types
from pathlib import Path

import pydantic
import pytest
from aio_helper import aio
from cabin.config import Settings
from cabin.trt_broker.engines import (
    EdgeLLMEngine,
    EngineSpec,
    FakeEngine,
    llm_kwargs,
    specs_from_settings,
)
from cabin.trt_broker.protocol import ProtocolError

ROOT = Path(__file__).resolve().parent.parent
_PKG = "tensorrt_edgellm"


def settings_with(tmp_path, monkeypatch, **env):
    for key in list(__import__("os").environ):
        if key.startswith(("TRT_", "LLM_")):
            monkeypatch.delenv(key)
    return Settings(dict(env))


class ServerError(Exception):
    def __init__(self, status_code, message="boom"):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = "server_error"


class StubState:
    def __init__(self) -> None:
        self.llm_calls: list[tuple] = []
        self.requests: list = []
        self.engine_status: dict | None = {"preemption": "pause"}
        self.sse: list[str] = []
        self.raises: Exception | None = None
        self.closed = 0
        self.stream_closed = 0
        self.cache_counters = {"hits": 3}
        self.unavailable: str | None = None


def _sse(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def _chunk(content="hi") -> dict:
    return {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "main",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}


@pytest.fixture
def stub_edgellm(monkeypatch):
    state = StubState()
    state.sse = [_sse(_chunk("Hel")), _sse(_chunk("lo")), "data: [DONE]\n\n"]

    class LLM:
        def __init__(self, model, **kw):
            state.llm_calls.append((model, kw))

        def get_engine_status(self):
            return state.engine_status

        def get_scheduling_metrics(self):
            return {"queued": 0}

        def get_context_cache_counters(self):
            return state.cache_counters

        def engine_unavailable_reason(self):
            return state.unavailable

    class EngineClient:
        def __init__(self, llm, api_config):
            self.llm = llm

        async def close(self):
            state.closed += 1

    class ApiConfig:
        def __init__(self, **kw):
            self.kw = kw

    class ChatCompletionRequest(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="forbid")
        model: str
        messages: list
        stream: bool = False
        stream_options: dict | None = None
        chat_template_kwargs: dict | None = None
        priority: int = 0

    class OpenAIServingChat:
        def __init__(self, engine_client, api_config):
            pass

        async def stream_chat_completion(self, request):
            state.requests.append(request)
            if state.raises is not None:
                raise state.raises
            try:
                for line in state.sse:
                    yield line
            finally:
                state.stream_closed += 1

    leaves = {
        f"{_PKG}.server.runtime.engine": {"LLM": LLM},
        f"{_PKG}.server.runtime.engine_client": {"EngineClient": EngineClient},
        f"{_PKG}.server.api.serving_chat": {"OpenAIServingChat": OpenAIServingChat},
        f"{_PKG}.server.config": {"ApiConfig": ApiConfig},
        f"{_PKG}.server.api.protocol": {"ChatCompletionRequest": ChatCompletionRequest},
    }
    names = set(leaves)
    for name in leaves:
        parts = name.split(".")
        names.update(".".join(parts[:i]) for i in range(1, len(parts)))
    for name in names:
        mod = types.ModuleType(name)
        mod.__path__ = []
        for attr, value in leaves.get(name, {}).items():
            setattr(mod, attr, value)
        monkeypatch.setitem(sys.modules, name, mod)
    return state


def test_llm_kwargs_main():
    spec = EngineSpec("main", "RadixArk/Qwen4-35B-A3B-NVFP4", draft_model="RadixArk/Qwen4-35B-A3B-Dflash2",
                      max_batch_size=4, ifb=True, draft_top_k=4, verify_tokens=16)
    kw = llm_kwargs(spec, "/c")
    assert kw["enable_in_flight_batching"] is True and kw["scheduling_policy"] == "priority"
    assert kw["preemption"] == "pause" and kw["priority_reserved_slots"] == 1 and kw["max_batch_size"] == 4
    assert kw["context_cache_config"] == {"enabled": True} and kw["cache_dir"] == "/c"
    assert kw["speculative_config"] == {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2",
                                        "draft_top_k": 4, "verify_tokens": 16}


def test_llm_kwargs_spec_methods():
    mtp = EngineSpec("main", "centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf", spec_method="mtp", max_batch_size=4, ifb=True)
    assert llm_kwargs(mtp, "/c")["speculative_config"] == {"method": "mtp"}
    single = llm_kwargs(EngineSpec("main", "m", spec_method="mtp", max_batch_size=1, ifb=True), "/c")
    assert single["priority_reserved_slots"] == 0 and single["scheduling_policy"] == "priority"
    assert "speculative_config" not in llm_kwargs(EngineSpec("main", "m", spec_method="dflash"), "/c")
    off = EngineSpec("main", "m", draft_model="d", spec_method="none")
    assert "speculative_config" not in llm_kwargs(off, "/c")


def test_llm_kwargs_preemption_none():
    kw = llm_kwargs(EngineSpec("main", "m", max_batch_size=4, ifb=True, preemption="none"), "/c")
    assert kw["preemption"] == "none" and kw["scheduling_policy"] == "priority"


def test_llm_kwargs_batch1_no_ifb_options():
    kw = llm_kwargs(EngineSpec("router", "Qwen/Qwen3.5-0.8B"), "/c")
    assert "scheduling_policy" not in kw and "speculative_config" not in kw and kw["max_batch_size"] == 1


def test_llm_kwargs_context_cache_off():
    assert "context_cache_config" not in llm_kwargs(EngineSpec("vlm", "m", context_cache=False), "/c")


def test_native_pause_reads_applied_preemption(stub_edgellm):
    e = EdgeLLMEngine(EngineSpec("main", "m", ifb=True), cache_dir="/c")
    assert e.native_pause is False
    stub_edgellm.engine_status = {"preemption": "pause"}
    e.load()
    assert e.native_pause is True
    stub_edgellm.engine_status = {"preemption": "none"}
    assert e.native_pause is False
    stub_edgellm.engine_status = None
    assert e.native_pause is False
    v = EdgeLLMEngine(EngineSpec("vlm", "m"), cache_dir="/c")
    v.load()
    assert v.native_pause is False


def test_load_builds_llm_with_kwargs_and_health(stub_edgellm):
    e = EdgeLLMEngine(EngineSpec("router", "r-model"), cache_dir="/c")
    assert e.health() == {"ready": False, "model": "r-model"}
    e.load()
    model, kw = stub_edgellm.llm_calls[0]
    assert model == "r-model" and kw == llm_kwargs(EngineSpec("router", "r-model"), "/c")
    assert e.ready and e.health() == {"ready": True, "model": "r-model"}
    assert e.stats() == {"scheduling": {"queued": 0}, "context_cache": {"hits": 3}}


def test_stats_survives_attribute_object_and_failing_getter(stub_edgellm):
    class Counters:
        hits = 5
        pool = types.SimpleNamespace(free=1, capacity=2)

        def reset(self):
            return None

    e = EdgeLLMEngine(EngineSpec("main", "m", ifb=True), cache_dir="/c")
    e.load()
    stub_edgellm.cache_counters = Counters()
    assert e.stats() == {"scheduling": {"queued": 0},
                         "context_cache": {"hits": 5, "pool": {"free": 1, "capacity": 2}}}
    e._llm.get_scheduling_metrics = lambda: (_ for _ in ()).throw(RuntimeError("native"))
    assert e.stats() == {"context_cache": {"hits": 5, "pool": {"free": 1, "capacity": 2}}}
    e._llm.get_context_cache_counters = lambda: None
    assert e.stats() == {}


def test_native_failure_makes_engine_not_ready(stub_edgellm):
    e = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    e.load()
    assert e.ready
    stub_edgellm.unavailable = "cuda error"
    assert not e.ready
    assert e.health() == {"ready": False, "model": "m", "error": "cuda error"}


def test_load_failure_is_recorded(monkeypatch):
    monkeypatch.setitem(sys.modules, _PKG, None)
    e = EdgeLLMEngine(EngineSpec("router", "r"), cache_dir="/c")
    with pytest.raises(ImportError):
        e.load()
    assert not e.ready and e.health()["error"]


def test_daemon_import_closure_is_light():
    code = ("import sys, cabin.trt_broker.daemon, cabin.trt_broker.engines, cabin.trt_broker.__main__; "
            "bad = [m for m in ('pipecat','langchain','openai','torch','tensorrt_edgellm','cabin.cli') "
            "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT).returncode == 0


def test_specs_from_settings_defaults_and_roles(tmp_path, monkeypatch):
    specs = specs_from_settings(settings_with(tmp_path, monkeypatch))
    assert [s.role for s in specs] == ["router", "vlm", "main"]
    main = specs[-1]
    assert main.model == "centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf"
    assert main.spec_method == "mtp" and main.draft_model == ""
    assert main.ifb and main.max_batch_size == 4 and main.preemption == "pause"
    kw = llm_kwargs(main, "c")
    assert kw["speculative_config"] == {"method": "mtp"} and kw["priority_reserved_slots"] == 1
    assert not specs[0].ifb and specs[0].max_batch_size == 1
    assert [s.role for s in specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_ROLES="router"))] == ["router"]
    none = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_MAIN_PREEMPTION="none"))
    assert none[-1].preemption == "none"
    tuned = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_MAIN_DRAFT_TOP_K="4",
                                              TRT_MAIN_VERIFY_TOKENS="16"))[-1]
    assert tuned.draft_top_k == 4 and tuned.verify_tokens == 16
    mtp = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_MAIN_SPEC_METHOD="MTP"))[-1]
    assert mtp.spec_method == "mtp" and mtp.draft_model == ""


def test_main_context_lengths_default_and_override(tmp_path, monkeypatch):
    specs = specs_from_settings(settings_with(tmp_path, monkeypatch))
    main = specs[-1]
    assert main.max_input_len == 8192 and main.max_kv_cache_capacity == 12288
    kw = llm_kwargs(main, "c")
    assert kw["max_input_len"] == 8192 and kw["max_kv_cache_capacity"] == 12288
    assert all(s.max_input_len == 4096 and s.max_kv_cache_capacity == 8192 for s in specs[:-1])
    tuned = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_MAIN_MAX_INPUT_LEN="6144",
                                              TRT_MAIN_MAX_KV="10240"))[-1]
    assert tuned.max_input_len == 6144 and tuned.max_kv_cache_capacity == 10240


def test_main_kv_must_exceed_input(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="TRT_MAIN_MAX_KV"):
        specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_MAIN_MAX_INPUT_LEN="8192",
                                          TRT_MAIN_MAX_KV="8192"))


def test_dflash_opt_in_keeps_qwen4_draft(tmp_path, monkeypatch):
    main = specs_from_settings(settings_with(
        tmp_path, monkeypatch, TRT_MAIN_SPEC_METHOD="dflash", TRT_MAIN_MODEL="RadixArk/Qwen4-35B-A3B-NVFP4"))[-1]
    assert main.spec_method == "dflash" and main.draft_model == "RadixArk/Qwen4-35B-A3B-Dflash2"


@aio
async def test_edge_engine_strips_nova_fields_and_sets_priority(stub_edgellm):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    eng.load()
    out = [c async for c in eng.stream_chat({"model": "main", "messages": [], "nova_lane": "bg_bot"}, priority=1)]
    req = stub_edgellm.requests[-1]
    assert req.priority == 1 and req.stream is True and not hasattr(req, "nova_lane")
    assert req.stream_options == {"include_usage": True}
    assert out[0]["object"] == "chat.completion.chunk" and len(out) == 2
    assert stub_edgellm.stream_closed == 1


@aio
async def test_edge_engine_closes_serving_stream_on_early_exit(stub_edgellm):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    eng.load()
    gen = eng.stream_chat({"model": "main", "messages": []}, priority=0)
    await gen.__anext__()
    await gen.aclose()
    assert stub_edgellm.stream_closed == 1


@aio
async def test_edge_engine_validation_error_is_bad_request(stub_edgellm):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    eng.load()
    with pytest.raises(ProtocolError) as ei:
        [c async for c in eng.stream_chat({"model": "main", "messages": [], "bogus": 1}, priority=0)]
    assert ei.value.code == "bad_request"


@aio
@pytest.mark.parametrize("status,code", [(400, "bad_request"), (404, "unknown_model"), (413, "bad_request"),
                                         (429, "overloaded"), (501, "unsupported"), (503, "not_ready"),
                                         (500, "engine_error")])
async def test_edge_engine_maps_raised_server_error(stub_edgellm, status, code):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    eng.load()
    stub_edgellm.raises = ServerError(status)
    with pytest.raises(ProtocolError) as ei:
        [c async for c in eng.stream_chat({"model": "main", "messages": []}, priority=0)]
    assert ei.value.code == code


@aio
async def test_edge_engine_maps_in_band_error(stub_edgellm):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    eng.load()
    stub_edgellm.sse = [_sse(_chunk("a")), _sse({"error": {"message": "full", "type": "x", "code": 429}}),
                        "data: [DONE]\n\n"]
    got = []
    with pytest.raises(ProtocolError) as ei:
        async for c in eng.stream_chat({"model": "main", "messages": []}, priority=0):
            got.append(c)
    assert ei.value.code == "overloaded" and "full" in ei.value.message and len(got) == 1


@aio
async def test_edge_engine_not_loaded_is_not_ready():
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    with pytest.raises(ProtocolError) as ei:
        [c async for c in eng.stream_chat({"model": "main", "messages": []}, priority=0)]
    assert ei.value.code == "not_ready"


@aio
async def test_edge_engine_close_closes_client(stub_edgellm):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    await eng.close()
    eng.load()
    await eng.close()
    assert stub_edgellm.closed == 1 and not eng.ready


@aio
async def test_fake_engine_scripted_stream_and_cancel():
    eng = FakeEngine("main", tokens=["a", "b"], tool_calls=[{"index": 0, "id": "c", "function": {"name": "f"}}])
    out = [c async for c in eng.stream_chat({}, priority=-1)]
    assert eng.priorities == [-1] and eng.started == 1 and eng.cancelled == 0
    deltas = [c["choices"][0]["delta"] for c in out if c["choices"]]
    assert [d.get("content") for d in deltas[:2]] == ["a", "b"] and "tool_calls" in deltas[2]
    assert out[-1]["usage"]["completion_tokens"] == 3
    slow = FakeEngine("vlm", tokens=["x"] * 5, delay_s=0.01)
    gen = slow.stream_chat({}, priority=0)
    await gen.__anext__()
    await gen.aclose()
    assert slow.cancelled == 1


def test_no_tensorrt_import_at_module_import():
    import importlib

    import cabin.trt_broker.engines as m
    importlib.reload(m)
    assert "tensorrt_edgellm" not in sys.modules


def test_engine_cache_cap_defaults_high_and_follows_env(tmp_path, monkeypatch):
    assert llm_kwargs(EngineSpec("router", "r"), "/c")["engine_cache_max_size_gb"] == 150.0
    for spec in specs_from_settings(settings_with(tmp_path, monkeypatch)):
        assert spec.cache_max_gb == 150.0
    capped = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_CACHE_MAX_GB="220"))
    assert {llm_kwargs(s, "/c")["engine_cache_max_size_gb"] for s in capped} == {220.0}


@aio
async def test_edge_engine_disables_thinking_by_default_and_honors_overrides(stub_edgellm, tmp_path, monkeypatch):
    eng = EdgeLLMEngine(EngineSpec("main", "m"), cache_dir="/c")
    eng.load()
    [c async for c in eng.stream_chat({"model": "main", "messages": []}, priority=0)]
    assert stub_edgellm.requests[-1].chat_template_kwargs == {"enable_thinking": False}

    [c async for c in eng.stream_chat(
        {"model": "main", "messages": [], "chat_template_kwargs": {"enable_thinking": True}},
        priority=1,
    )]
    assert stub_edgellm.requests[-1].chat_template_kwargs == {"enable_thinking": True}

    specs = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_THINK="true"))
    assert {s.enable_thinking for s in specs} == {True}
    thinking_eng = EdgeLLMEngine(specs[-1], cache_dir="/c")
    thinking_eng.load()
    [c async for c in thinking_eng.stream_chat({"model": "main", "messages": []}, priority=0)]
    assert stub_edgellm.requests[-1].chat_template_kwargs == {"enable_thinking": True}


def test_old_main_model_without_spec_method_warns(tmp_path, monkeypatch, caplog):
    import logging

    from cabin.trt_broker.engines import warn_spec_method_defaulted

    with caplog.at_level(logging.WARNING, logger="nova.trt"):
        warn_spec_method_defaulted(settings_with(tmp_path, monkeypatch, TRT_MAIN_MODEL="old/main-model"))
    text = caplog.text
    assert "old/main-model" in text and "TRT_MAIN_SPEC_METHOD" in text and "mtp" in text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nova.trt"):
        warn_spec_method_defaulted(settings_with(tmp_path, monkeypatch, TRT_MAIN_MODEL="old/m",
                                                 TRT_MAIN_SPEC_METHOD="dflash"))
        warn_spec_method_defaulted(settings_with(tmp_path, monkeypatch))
    assert not caplog.records


def test_daemon_build_warns_for_old_main_model(tmp_path, monkeypatch, caplog):
    import logging

    from cabin.trt_broker import daemon as daemon_mod

    cfg = settings_with(tmp_path, monkeypatch, TRT_MAIN_MODEL="old/main-model", TRT_ROLES="main")
    with caplog.at_level(logging.WARNING, logger="nova.trt"):
        daemon_mod._build_engines(cfg, False, None)
    assert "old/main-model" in caplog.text


def test_llm_kwargs_snapshot_budget_only_for_main():
    main = EngineSpec("main", "m", max_batch_size=4, ifb=True, cache_snapshots=24)
    assert llm_kwargs(main, "/c")["context_cache_config"] == {"enabled": True, "max_snapshots": 24}
    unset = EngineSpec("main", "m", max_batch_size=4, ifb=True)
    assert llm_kwargs(unset, "/c")["context_cache_config"] == {"enabled": True}
    side = EngineSpec("vlm", "m", cache_snapshots=24)
    assert llm_kwargs(side, "/c")["context_cache_config"] == {"enabled": True}


def test_main_snapshot_budget_from_settings(tmp_path, monkeypatch):
    main = specs_from_settings(settings_with(tmp_path, monkeypatch))[-1]
    assert main.cache_snapshots == 24
    off = specs_from_settings(settings_with(tmp_path, monkeypatch, TRT_MAIN_CACHE_SNAPSHOTS="0"))[-1]
    assert llm_kwargs(off, "/c")["context_cache_config"] == {"enabled": True}
