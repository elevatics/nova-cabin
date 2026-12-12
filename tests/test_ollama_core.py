"""Tests for the local Ollama inference core (config, PII bypass, think filter, ChatOllama, d3:4b, gemma4 VLM)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)

sys.path.insert(0, str(Path(__file__).parent))

from cabin.agents.lc.models import chat_model, embeddings_model
from cabin.config import DEFAULT_OLLAMA_MODEL, Settings
from cabin.events import EventBus
from cabin.events import install as install_events
from cabin.guard import (
    bypass_pii_for_endpoint,
    get_redactor,
    is_local_url,
    is_loopback_host,
)
from cabin.llm import ChatClient
from cabin.pipeline.llm_service import CabinOllamaLLMService, make_llm_service
from cabin.think_filter import ThinkStripper, strip_think_tags
from cabin.typesafe import TypeSafe, noul
from cabin.vision.vlm import (
    MAX_ANSWER_CHARS,
    HailoVlm,
    OllamaVlm,
    make_vlm,
    sanitize_answer,
)


# ── ThinkStripper / strip_think_tags ────────────────────────────────────────
def test_think_stripper_handles_chunk_boundaries_and_leading_whitespace():
    s = ThinkStripper()
    chunks = ["<thi", "nk>internal", " chain of thought</th", "ink>\n\n  Hello driver!"]
    out = "".join(s(c) for c in chunks) + s.flush()
    assert out == "Hello driver!"


def test_think_stripper_passes_plain_less_than_and_discards_unclosed_think():
    s = ThinkStripper()
    assert s("a < b") == "a < b"
    assert s(" and x<y") == " and x<y"
    assert s.flush() == ""

    s2 = ThinkStripper()
    assert s2("<think>never closed") == ""
    assert s2(" still thinking") == ""
    assert s2.flush() == ""


def test_strip_think_tags_single_shot():
    assert strip_think_tags("<think>secret</think>\nYes, ready.") == "Yes, ready."
    assert strip_think_tags("Before <THINK>mid</THINK> after") == "Before  after"
    assert strip_think_tags("Plain reply") == "Plain reply"


# ── Settings + loopback PII bypass ──────────────────────────────────────────
def test_settings_llm_ollama_defaults_and_unset_remains_none():
    assert Settings({}).llm() is None

    conf = Settings({"LLM_PROVIDER": "ollama"}).llm()
    assert conf is not None
    assert conf["provider"] == "ollama"
    assert conf["base_url"] == "http://127.0.0.1:11434/v1"
    assert conf["ollama_base_url"] == "http://127.0.0.1:11434"
    assert conf["model"] == DEFAULT_OLLAMA_MODEL
    assert conf["keep_alive"] == -1
    assert conf["think"] is False

    custom = Settings({
        "LLM_PROVIDER": "ollama",
        "OLLAMA_BASE_URL": "http://localhost:11434/v1/",
        "OLLAMA_MODEL": "bonsai-2:latest",
        "OLLAMA_KEEP_ALIVE": "10m",
        "OLLAMA_THINK": "medium",
    }).llm()
    assert custom["base_url"] == "http://localhost:11434/v1"
    assert custom["ollama_base_url"] == "http://localhost:11434"
    assert custom["model"] == "bonsai-2:latest"
    assert custom["keep_alive"] == "10m"
    assert custom["think"] == "medium"


def test_loopback_and_pii_bypass_helpers():
    assert is_loopback_host("localhost")
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    assert is_loopback_host("[::1]")
    assert not is_loopback_host("192.168.1.50")

    assert is_local_url("http://127.0.0.1:11434/v1")
    assert is_local_url("http://localhost:11434")
    assert not is_local_url("https://thor.local:11434/v1")

    assert bypass_pii_for_endpoint("ollama", "http://127.0.0.1:11434/v1") is True
    assert bypass_pii_for_endpoint("ollama", "http://10.0.0.5:11434/v1") is False
    assert bypass_pii_for_endpoint("openai", "http://127.0.0.1:9/v1") is False


# ── ChatClient (legacy streaming path) ──────────────────────────────────────
def test_chat_client_ollama_local_bypasses_pii_sets_think_and_strips_tags():
    get_redactor().reset()
    get_redactor().enabled = True
    seen = []
    sse = (
        b'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"nk>secret</think>\\nMail a@b.co"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=sse)

    cfg = Settings({"LLM_PROVIDER": "ollama"})
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = ChatClient(http, cfg.llm(), cfg=cfg)

    async def go():
        return [ev async for ev in client.stream([{"role": "user", "content": "mail a@b.co"}])]

    evs = asyncio.run(go())
    assert seen[0]["messages"][0]["content"] == "mail a@b.co"
    assert seen[0]["reasoning_effort"] == "none"
    assert seen[0]["keep_alive"] == -1
    assert "".join(v for k, v in evs if k == "text") == "Mail a@b.co"


def test_chat_client_ollama_remote_still_redacts_pii():
    get_redactor().reset()
    get_redactor().enabled = True
    seen = []
    sse = (
        b'data: {"choices":[{"delta":{"content":"Sure <EMAIL_1>"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=sse)

    cfg = Settings({"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://192.168.1.40:11434"})
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = ChatClient(http, cfg.llm(), cfg=cfg)

    async def go():
        return [ev async for ev in client.stream([{"role": "user", "content": "mail a@b.co"}])]

    evs = asyncio.run(go())
    assert seen[0]["messages"][0]["content"] == "mail <EMAIL_1>"
    assert "".join(v for k, v in evs if k == "text") == "Sure a@b.co"
    get_redactor().reset()


# ── Pipecat CabinOllamaLLMService ───────────────────────────────────────────
def test_pipecat_ollama_service_params_pii_bypass_and_think_filter():
    from openai._types import NOT_GIVEN

    get_redactor().reset()
    get_redactor().enabled = True
    cfg = Settings({"LLM_PROVIDER": "ollama", "OLLAMA_NUM_CTX": "16384"})
    svc = make_llm_service(cfg, system=lambda: {"role": "system", "content": "owner a@b.co"})
    assert isinstance(svc, CabinOllamaLLMService)
    assert svc._settings.model == DEFAULT_OLLAMA_MODEL

    params = svc.build_chat_completion_params({
        "messages": [{"role": "user", "content": "call 415-555-0199"}],
        "tools": NOT_GIVEN,
        "tool_choice": NOT_GIVEN,
    })
    assert params["messages"][0]["content"] == "owner a@b.co"
    assert params["messages"][1]["content"] == "call 415-555-0199"
    assert params["extra_body"]["keep_alive"] == -1
    assert params["extra_body"]["reasoning_effort"] == "none"
    assert params["extra_body"]["options"]["num_ctx"] == 16384

    emitted: list = []

    async def capture(frame, _direction=None):
        emitted.append(frame)

    async def run_frames():
        # Bypass Pipecat's FrameProcessor downstream push to inspect filtered LLMTextFrames directly.
        from pipecat.processors.frame_processor import FrameProcessor
        orig = FrameProcessor.push_frame
        async def fake_push(self, frame, direction=None):
            emitted.append(frame)
        FrameProcessor.push_frame = fake_push
        try:
            await svc.push_frame(LLMFullResponseStartFrame())
            await svc.push_frame(LLMTextFrame(text="<think>hidden"))
            await svc.push_frame(LLMTextFrame(text=" reasoning</think> "))
            await svc.push_frame(LLMTextFrame(text="Visible reply."))
            await svc.push_frame(LLMFullResponseEndFrame())
        finally:
            FrameProcessor.push_frame = orig

    asyncio.run(run_frames())
    texts = [f.text for f in emitted if isinstance(f, LLMTextFrame)]
    assert texts == ["Visible reply."]


# ── LangChain ChatOllama + OllamaEmbeddings ─────────────────────────────────
def test_lc_models_ollama_roles_and_embeddings(monkeypatch):
    cfg = Settings({"LLM_PROVIDER": "ollama"})
    coord = chat_model(cfg, "coordinator")
    assert isinstance(coord, ChatOllama)
    assert coord.model == "inkling-2-mini:latest"
    assert coord.reasoning is True
    assert coord.keep_alive == -1

    sub = chat_model(cfg, "subagent")
    assert isinstance(sub, ChatOllama)
    assert sub.model == "qwen3.8:latest"
    assert sub.reasoning is False

    dec = chat_model(cfg, "decision")
    assert isinstance(dec, ChatOllama)
    assert dec.model == "d3:4b"
    assert dec.reasoning is False

    vis = chat_model(cfg, "vision")
    assert isinstance(vis, ChatOllama)
    assert vis.model == "gemma4:e4b"

    assert chat_model(cfg, "fallback") is None
    fb = chat_model(Settings({"LLM_PROVIDER": "ollama", "DEEP_FALLBACK_MODEL": "qwen3.8:latest"}), "fallback")
    assert isinstance(fb, ChatOllama) and fb.model == "qwen3.8:latest"

    emb = embeddings_model(cfg)
    assert isinstance(emb, OllamaEmbeddings)
    assert emb.model == "embeddinggemma-2:latest"

    # Remote Ollama wraps ChatOllama with Redacting
    remote_coord = chat_model(Settings({"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://192.168.1.9:11434"}), "coordinator")
    assert isinstance(remote_coord, ChatOllama)
    assert type(remote_coord) is not ChatOllama

    # Fallback to ChatOpenAI when langchain_ollama is absent
    monkeypatch.setitem(sys.modules, "langchain_ollama", None)
    assert isinstance(chat_model(cfg, "subagent"), ChatOpenAI)


# ── Local d3:4b Decision Engine (/v1/systemone) ─────────────────────────────
def test_typesafe_local_ollama_systemone_and_cloud_fallback():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), dict(req.headers), json.loads(req.content)))
        return httpx.Response(200, json={"answers": {"car": {"type": "noul", "noul": 0.92}}})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            ts = TypeSafe(http, None, ollama_base_url="http://127.0.0.1:11434", ollama_model="d3:4b")
            assert ts.available is True
            return await ts.ask("mail a@b.co and set temp to 72", {"car": noul("car control?")})

    out = asyncio.run(go())
    assert out == {"car": {"type": "noul", "noul": 0.92}}
    url, headers, body = seen[0]
    assert url == "http://127.0.0.1:11434/v1/systemone"
    assert "authorization" not in headers
    assert body["model"] == "d3:4b"
    assert body["state"] == "mail a@b.co and set temp to 72"

    # Error on local Ollama falls back to cloud TypeSafe if configured
    calls = []

    def fallback_handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if "127.0.0.1" in str(req.url):
            return httpx.Response(503, json={"error": "restarting"})
        return httpx.Response(200, json={"answers": {"car": {"type": "noul", "noul": 0.8}}})

    async def go_fb():
        async with httpx.AsyncClient(transport=httpx.MockTransport(fallback_handler)) as http:
            ts = TypeSafe(http, "ts-k", ollama_base_url="http://127.0.0.1:11434", ollama_model="d3:4b")
            return await ts.ask("test", {"car": noul("car?")})

    assert asyncio.run(go_fb())["car"]["noul"] == 0.8
    assert calls == ["http://127.0.0.1:11434/v1/systemone", "https://api.typesafe.ai/v1/systemone"]


def test_events_install_wires_ollama_decision_when_configured():
    eng = SimpleNamespace(
        cfg=Settings({"LLM_PROVIDER": "ollama", "OLLAMA_DECISION_MODEL": "d3:4b"}),
        emit=lambda *_a: None,
        closers=[],
    )
    install_events(eng)
    assert eng.typesafe.available is True
    assert eng.typesafe._ollama_url == "http://127.0.0.1:11434/v1/systemone"
    assert eng.typesafe._ollama_model == "d3:4b"


# ── Local gemma4:e4b VLM ────────────────────────────────────────────────────
def test_ollama_vlm_asks_strips_think_publishes_and_enforces_parked():
    seen = []
    bus = EventBus()

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), json.loads(req.content)))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "<think>look</think> No one."}})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            vlm = OllamaVlm(model="gemma4:e4b", bus=bus, speed_kmh=lambda: 0.0, http=http)
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            ans = await vlm.ask(frame, "rear_occupied")
            assert vlm.loaded is True
            await vlm.close()
            assert vlm.loaded is False
            return ans

    ans = asyncio.run(go())
    assert ans == "No one."
    assert bus.last("vlm.answer").data == {"question_id": "rear_occupied", "label": "No one."}
    url, body = seen[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["model"] == "gemma4:e4b"
    assert body["think"] is False
    assert body["keep_alive"] == -1
    assert len(body["messages"][1]["images"]) == 1

    # Parked check for free text
    vlm_moving = OllamaVlm(speed_kmh=lambda: 12.0)
    with pytest.raises(ValueError):
        asyncio.run(vlm_moving.ask(np.zeros((16, 16, 3), dtype=np.uint8), "free", free_text="What is on the seat?"))

    # sanitize_answer strips think and caps length
    assert len(sanitize_answer("<think>x</think> " + ("a" * 120))) <= MAX_ANSWER_CHARS

    # make_vlm selection
    assert isinstance(make_vlm(Settings({"LLM_PROVIDER": "ollama"})), OllamaVlm)
    assert isinstance(make_vlm(Settings({"VLM_BACKEND": "hailo"})), HailoVlm)
