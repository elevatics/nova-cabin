"""Nova's LLM consumers on the ``trt_edgellm`` provider: Pipecat service, ChatClient, LangChain models, VLM."""
import json

import httpx
import numpy as np
import pytest
from aio_helper import aio
from pipecat.processors.aggregators.llm_context import LLMContext

from cabin.agents.lc.models import chat_model, lane_for_role, trt_model_for_role
from cabin.config import Settings
from cabin.llm import ChatClient
from cabin.pipeline.llm_service import (
    CabinOllamaLLMService,
    CabinTrtLLMService,
    make_llm_service,
)
from cabin.trt_broker.daemon import TrtDaemon
from cabin.trt_broker.engines import FakeEngine
from cabin.trt_broker.openai_transport import (
    shared_trt_async_http_client,
    shared_trt_http_client,
)
from cabin.trt_broker.scheduler import LaneScheduler
from cabin.vision.vlm import OllamaVlm, TrtVlm, make_vlm

TOOL = [{"index": 0, "id": "c1", "function": {"name": "set_climate", "arguments": "{\"fan\": 5}"}}]
CLIMATE = {"type": "function", "function": {"name": "set_climate", "description": "Set the fan level.",
                                            "parameters": {"type": "object", "properties": {"fan": {"type": "integer"}}}}}


class RecordingEngine(FakeEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bodies: list[dict] = []

    async def stream_chat(self, body, *, priority):
        self.bodies.append(body)
        async for chunk in super().stream_chat(body, priority=priority):
            yield chunk


class Rig:
    def __init__(self, sock: str) -> None:
        self.sock = sock
        self.main = RecordingEngine("main", tokens=["Hel", "lo"], tool_calls=TOOL)
        self.vlm = RecordingEngine("vlm", tokens=["  Two ", "people<|im_end|>"])
        self.daemon = TrtDaemon({"main": self.main, "vlm": self.vlm}, LaneScheduler(), sock)

    def settings(self) -> Settings:
        return Settings({"LLM_PROVIDER": "trt_edgellm", "TRT_DAEMON_SOCK": self.sock})

    async def start(self) -> None:
        await self.daemon.start()

    async def close(self) -> None:
        await self.daemon.close()


@pytest.fixture
def fake_daemon(tmp_path, monkeypatch):
    sock = str(tmp_path / "d.sock")
    monkeypatch.setenv("TRT_DAEMON_SOCK", sock)
    return Rig(sock)


def settings_with(tmp_path, **env):
    return Settings(dict(env))


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "TRT_MODEL", "VLM_BACKEND", "OLLAMA_VLM_MODEL", "OLLAMA_BASE_URL",
                "OLLAMA_MODEL", "OLLAMA_API_KEY", "DEEP_RESEARCH_MODEL", "RESEARCH_WORKER_MODEL"):
        monkeypatch.delenv(key, raising=False)


def test_role_lanes_and_models(tmp_path):
    assert lane_for_role("research") == "bg_bot" and lane_for_role("subagent") == "bg_bot"
    assert lane_for_role("worker") == "bg_bot" and lane_for_role("vision") == "omni_interactive"
    assert lane_for_role("planner") == "voice_rt"
    cfg = settings_with(tmp_path, LLM_PROVIDER="trt_edgellm")
    assert trt_model_for_role(cfg, "vision") == "vlm" and trt_model_for_role(cfg, "decision") == "router"
    assert trt_model_for_role(cfg, "planner") == "main"


def test_chat_model_trt_is_chatopenai_on_socket(tmp_path):
    m = chat_model(settings_with(tmp_path, LLM_PROVIDER="trt_edgellm"), "planner")
    assert type(m).__name__ == "ChatOpenAI" and m.openai_api_base == "http://nova-trt/v1"   # not the redacting subclass
    assert type(m).__module__.startswith("langchain_openai")


def test_pipecat_service_for_trt(tmp_path):
    svc = make_llm_service(settings_with(tmp_path, LLM_PROVIDER="trt_edgellm"))
    assert isinstance(svc, CabinTrtLLMService) and svc._bypass_pii is True
    assert svc.send_usage is True and svc._strip_think is True


@aio
async def test_chatclient_streams_text_and_tools_from_fake_daemon(fake_daemon):
    cfg = fake_daemon.settings()
    await fake_daemon.start()
    try:
        client = ChatClient(httpx.AsyncClient(), cfg.llm(), cfg)
        events = [e async for e in client.stream([{"role": "user", "content": "hi"}], [CLIMATE])]
    finally:
        await fake_daemon.close()
    kinds = [e[0] for e in events]
    assert "".join(e[1] for e in events if e[0] == "text") == "Hello"
    call = next(e[1] for e in events if e[0] == "tool_calls")[0]
    assert call["name"] == "set_climate" and json.loads(call["arguments"]) == {"fan": 5}
    assert kinds[-1] == "done"
    assert fake_daemon.main.priorities == [-1]


@aio
async def test_pipecat_service_streams_from_fake_daemon(fake_daemon):
    svc = make_llm_service(fake_daemon.settings())
    await fake_daemon.start()
    try:
        stream = await svc.get_chat_completions(LLMContext([{"role": "user", "content": "hi"}]))
        text = ""
        async for chunk in stream:
            for ch in chunk.choices:
                text += ch.delta.content or ""
    finally:
        await fake_daemon.close()
    assert text == "Hello"
    assert fake_daemon.main.bodies[0]["model"] == "main"


@aio
async def test_langchain_ainvoke_and_tools_from_fake_daemon(fake_daemon):
    model = chat_model(fake_daemon.settings(), "planner")
    await fake_daemon.start()
    try:
        msg = await model.bind_tools([CLIMATE]).ainvoke("hi")
    finally:
        await fake_daemon.close()
    assert msg.tool_calls[0]["name"] == "set_climate" and msg.tool_calls[0]["args"] == {"fan": 5}
    assert fake_daemon.main.priorities == [-1]


@aio
async def test_trt_vlm_sends_image_on_omni_lane(fake_daemon):
    await fake_daemon.start()
    vlm = TrtVlm(sock_path=fake_daemon.sock)
    try:
        answer = await vlm.ask(np.zeros((48, 64, 3), dtype=np.uint8), "rear_occupied")
        assert vlm.loaded is True
    finally:
        await vlm.close()
        await fake_daemon.close()
    body = fake_daemon.vlm.bodies[0]
    parts = body["messages"][-1]["content"]
    image = next(p for p in parts if p["type"] == "image_url")
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["model"] == "vlm" and fake_daemon.vlm.priorities == [0]
    assert answer == "Two people"


@aio
async def test_trt_vlm_structured_request_is_guided_and_plain_reply_has_no_boxes(fake_daemon):
    await fake_daemon.start()
    vlm = TrtVlm(sock_path=fake_daemon.sock)
    try:
        out = await vlm.ask_structured(np.zeros((48, 64, 3), dtype=np.uint8), "rear_occupied")
    finally:
        await vlm.close()
        await fake_daemon.close()
    body = fake_daemon.vlm.bodies[0]
    schema = body["guided_decoding"]["json_schema"]
    assert set(schema["required"]) == {"summary", "objects"}
    assert body["model"] == "vlm" and fake_daemon.vlm.priorities == [0]
    assert out == {"summary": "Two people", "objects": []}


def test_make_vlm_picks_trt(tmp_path, monkeypatch):
    monkeypatch.setenv("TRT_DAEMON_SOCK", str(tmp_path / "d.sock"))
    monkeypatch.setenv("VLM_BACKEND", "trt_edgellm")
    assert isinstance(make_vlm(settings_with(tmp_path)), TrtVlm)
    monkeypatch.setenv("VLM_BACKEND", "auto")
    monkeypatch.setenv("LLM_PROVIDER", "trt_edgellm")
    assert isinstance(make_vlm(settings_with(tmp_path, LLM_PROVIDER="trt_edgellm")), TrtVlm)


def test_ollama_paths_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    cfg = settings_with(tmp_path, LLM_PROVIDER="ollama", OLLAMA_BASE_URL="http://127.0.0.1:9")
    assert isinstance(make_llm_service(cfg), CabinOllamaLLMService)
    assert isinstance(make_vlm(cfg), OllamaVlm)
    try:
        from langchain_ollama import ChatOllama as expected
    except ImportError:
        from langchain_openai import ChatOpenAI as expected
    for role in ("planner", "decision"):
        assert type(chat_model(cfg, role)) is expected


def test_shared_clients_are_cached_per_socket_and_lane(tmp_path):
    sock = str(tmp_path / "d.sock")
    assert shared_trt_async_http_client(sock, "voice_rt") is shared_trt_async_http_client(sock, "voice_rt")
    assert shared_trt_http_client(sock, "voice_rt") is shared_trt_http_client(sock, "voice_rt")
    assert shared_trt_async_http_client(sock, "bg_bot") is not shared_trt_async_http_client(sock, "voice_rt")
    assert shared_trt_async_http_client(str(tmp_path / "e.sock"), "voice_rt") is not shared_trt_async_http_client(sock, "voice_rt")


def test_chat_model_reuses_shared_http_clients(tmp_path):
    cfg = settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", TRT_DAEMON_SOCK=str(tmp_path / "d.sock"))
    a, b = chat_model(cfg, "decision"), chat_model(cfg, "decision")
    assert a.http_client is b.http_client and a.http_async_client is b.http_async_client
    assert a.root_client._client is b.root_client._client
    assert a.root_async_client._client is b.root_async_client._client
    other = chat_model(cfg, "worker")
    assert other.http_client is not a.http_client and other.http_async_client is not a.http_async_client


def test_pipecat_service_uses_the_shared_client(tmp_path):
    cfg = settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", TRT_DAEMON_SOCK=str(tmp_path / "d.sock"))
    svc = make_llm_service(cfg)
    assert svc._client._client is shared_trt_async_http_client(cfg.trt_daemon_sock(), "voice_rt")
    assert make_llm_service(cfg)._client._client is svc._client._client


def test_shared_client_survives_separate_event_loops(fake_daemon):
    import asyncio

    async def one_call():
        await fake_daemon.start()
        try:
            client = shared_trt_async_http_client(fake_daemon.sock, "voice_rt")
            r = await client.post("/chat/completions", json={"model": "main", "messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "Hello"
        finally:
            await fake_daemon.close()

    asyncio.run(one_call())
    fake_daemon.__init__(fake_daemon.sock)               # a fresh daemon on the same socket for the second loop
    asyncio.run(one_call())


@aio
async def test_chatclient_leaves_the_callers_http_client_alone(fake_daemon):
    cfg = fake_daemon.settings()
    mine = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    await fake_daemon.start()
    try:
        client = ChatClient(mine, cfg.llm(), cfg)
        events = [e async for e in client.stream([{"role": "user", "content": "hi"}])]
        assert client.http is mine and not mine.is_closed
    finally:
        await fake_daemon.close()
        await mine.aclose()
    assert "".join(e[1] for e in events if e[0] == "text") == "Hello"


@aio
async def test_langchain_requests_are_greedy_by_default_and_follow_llm_temperature(fake_daemon):
    await fake_daemon.start()
    try:
        await chat_model(fake_daemon.settings(), "planner").ainvoke("hi")
        warm = Settings({"LLM_PROVIDER": "trt_edgellm", "TRT_DAEMON_SOCK": fake_daemon.sock, "LLM_TEMPERATURE": "0.4"})
        await chat_model(warm, "planner").ainvoke("hi")
    finally:
        await fake_daemon.close()
    assert [b["temperature"] for b in fake_daemon.main.bodies] == [0.0, 0.4]


def test_pipecat_think_stripping_survives_reasoning_effort_none(tmp_path):
    for effort in ("none", "None", "off", "OFF", ""):
        cfg = settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", LLM_REASONING_EFFORT=effort)
        assert make_llm_service(cfg)._strip_think is True, effort
    cfg = settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", LLM_REASONING_EFFORT="high")
    assert make_llm_service(cfg)._strip_think is False


@aio
async def test_every_consumer_gets_a_clear_error_when_the_daemon_is_down(tmp_path):
    import openai

    sock = str(tmp_path / "none.sock")
    cfg = Settings({"LLM_PROVIDER": "trt_edgellm", "TRT_DAEMON_SOCK": sock})
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="not running"):
        [e async for e in ChatClient(httpx.AsyncClient(), cfg.llm(), cfg).stream(msgs)]
    with pytest.raises(openai.APIStatusError, match="not running"):
        await chat_model(cfg, "planner").ainvoke("hi")
    with pytest.raises(openai.APIStatusError, match="not running"):
        stream = await make_llm_service(cfg).get_chat_completions(LLMContext(msgs))
        async for _ in stream:
            pass
    vlm = TrtVlm(sock_path=sock)
    try:
        with pytest.raises(httpx.HTTPStatusError) as ei:
            await vlm.ask(np.zeros((8, 8, 3), dtype=np.uint8), "rear_occupied")
        assert ei.value.response.status_code == 503 and "not running" in ei.value.response.text
    finally:
        await vlm.close()


def test_trt_temperature_defaults_to_greedy(tmp_path):
    assert settings_with(tmp_path, LLM_PROVIDER="trt_edgellm").llm()["temperature"] == "0"
    assert settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", LLM_TEMPERATURE="0.4").llm()["temperature"] == "0.4"


@aio
async def test_every_trt_consumer_sends_greedy_temperature_when_unset(fake_daemon):
    cfg = fake_daemon.settings()
    await fake_daemon.start()
    vlm = TrtVlm(sock_path=fake_daemon.sock)
    try:
        client = ChatClient(httpx.AsyncClient(), cfg.llm(), cfg)
        [e async for e in client.stream([{"role": "user", "content": "hi"}], [])]
        stream = await make_llm_service(cfg).get_chat_completions(LLMContext([{"role": "user", "content": "hi"}]))
        async for _ in stream:
            pass
        await chat_model(cfg, "planner").ainvoke("hi")
        await vlm.ask(np.zeros((48, 64, 3), dtype=np.uint8), "rear_occupied")
    finally:
        await vlm.close()
        await fake_daemon.close()
    assert [b.get("temperature") for b in fake_daemon.main.bodies] == [0.0, 0.0, 0.0]
    assert fake_daemon.vlm.bodies[0].get("temperature") == 0.0


def test_research_planning_uses_background_client_only(fake_daemon):
    from types import SimpleNamespace
    from cabin.agents.lc.pipeline import ResearchPipeline

    cfg = fake_daemon.settings()
    research = ResearchPipeline(SimpleNamespace(cfg=cfg), gate=object())._model("planner")
    voice = chat_model(cfg, "planner")
    assert research.http_async_client is shared_trt_async_http_client(fake_daemon.sock, "bg_bot")
    assert voice.http_async_client is shared_trt_async_http_client(fake_daemon.sock, "voice_rt")
    assert research.request_timeout == 90
