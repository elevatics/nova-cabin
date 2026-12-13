"""Tests for scoped subagents, AsyncSubAgent conditional registration, harness compile, and plugin flag."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from cabin.agents.base import AgentRequest
from cabin.agents.deep.harness import NovaDeepHarness
from cabin.agents.deep.subagents import build_subagents
from cabin.agents.plugin import install
from cabin.tools import Vehicle


class _FakeTools:
    def __init__(self) -> None:
        self.schemas = []
        self.methods = {}
        self.captions = {}

    def extend(self, schemas, methods, captions=None):
        self.schemas.extend(schemas)
        self.methods.update(methods)
        if captions:
            self.captions.update(captions)

    async def run(self, name, args):
        return {"ok": True, "tool": name, "args": args}, None, None


class _FakeToolChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def _make_cfg(**overrides):
    data = {
        "AGENT_HARNESS": "deep",
        "LLM_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "sk-test-fake",
        "OPENROUTER_MODEL": "liquid/lfm-2.5-24b-a2b",
    }
    data.update(overrides)
    return SimpleNamespace(
        get=lambda k, d="": str(data.get(k, d)),
        num=lambda k, d: float(data.get(k, d)),
        flag=lambda k, d=False: bool(data.get(k, d)),
        llm=lambda: {"provider": "openrouter", "model": data["OPENROUTER_MODEL"], "api_key": "sk-test-fake", "base_url": "https://openrouter.ai/api/v1"},
        metric=True,
    )


def _make_engine(cfg):
    return SimpleNamespace(
        cfg=cfg,
        vehicle=Vehicle("Sedan", 37.3, -122.0, "Palo Alto", 80.0, 300.0, 72.0),
        tools=_FakeTools(),
        action_handlers={},
        intercepts=[],
        closers=[],
        system_extra=[],
        emit=lambda _k, _v: None,
        events=SimpleNamespace(subscribe=lambda _t: None, publish=lambda _t, _p: None),
        google=None,
        google_toolkit=None,
        shop=None,
        payment=None,
    )


def test_subagents_least_privilege_and_conditional_mda(tmp_path):
    cfg_no_mda = _make_cfg()
    engine = _make_engine(cfg_no_mda)
    fake_m = _FakeToolChatModel(messages=iter([AIMessage(content="ok")]))
    specs = asyncio.run(build_subagents(engine, cfg_no_mda, pid="driver1", subagent_model=fake_m))
    names = [s["name"] for s in specs]
    assert names == ["vss-vehicle", "navigation-mapbox", "sales-wallet", "google-workspace", "research-local"]

    sales = next(s for s in specs if s["name"] == "sales-wallet")
    sales_tool_names = {t.name for t in sales["tools"]}
    assert "shop_request_checkout" in sales_tool_names
    assert "pay_list_cards" in sales_tool_names
    assert not any("balance" in n or "limit" in n for n in sales_tool_names)
    assert "shop_request_checkout" in sales["interrupt_on"]

    cfg_with_mda = _make_cfg(MDA_RESEARCH_URL="https://mda.example.invalid")
    specs2 = asyncio.run(build_subagents(engine, cfg_with_mda, pid="driver1", subagent_model=fake_m))
    assert "research-mda" in [s["name"] for s in specs2]


def test_research_local_compiled_subagent_delegates(tmp_path):
    cfg = _make_cfg()
    engine = _make_engine(cfg)

    class _FakeResearch:
        async def run(self, req):
            return SimpleNamespace(summary=f"Grounded brief for: {req.request}", data={"brief": {"title": "Test"}})

    engine.agents = SimpleNamespace(get=lambda n: _FakeResearch() if n == "research" else None)
    fake_m = _FakeToolChatModel(messages=iter([AIMessage(content="ok")]))
    specs = asyncio.run(build_subagents(engine, cfg, subagent_model=fake_m))
    local = next(s for s in specs if s["name"] == "research-local")
    out = asyncio.run(local["runnable"].ainvoke({"messages": [{"role": "user", "content": "Compare Porsche 800V"}]}))
    assert "Grounded brief for: Compare Porsche 800V" in out["messages"][0].content


def test_harness_compiles_and_runs_end_to_end(tmp_path):
    cfg = _make_cfg()
    engine = _make_engine(cfg)
    coord_m = _FakeToolChatModel(messages=iter([AIMessage(content="Cabin battery is 82% and route is clear.")]))
    sub_m = _FakeToolChatModel(messages=iter([AIMessage(content="subagent ok")]))

    harness = NovaDeepHarness(engine, cfg, model=coord_m, subagent_model=sub_m, briefs_dir=tmp_path / "briefs")
    res = asyncio.run(harness.run("Check cabin battery", pid="alex", profile_text="Prefers C"))
    assert res.interrupted is False
    assert "82%" in res.text


def test_plugin_agent_harness_flag_gates_deep_coordinator():
    cfg_legacy = _make_cfg(AGENT_HARNESS="legacy")
    eng_legacy = _make_engine(cfg_legacy)
    install(eng_legacy)
    assert eng_legacy.agents.get("deep") is None
    assert eng_legacy.agent_jobs.mode("deep") == "sync"

    cfg_deep = _make_cfg(AGENT_HARNESS="deep")
    eng_deep = _make_engine(cfg_deep)
    install(eng_deep)
    deep = eng_deep.agents.get("deep")
    assert deep is not None
    assert eng_deep.agent_jobs.mode("deep") == "job"
    assert deep.wants_job(AgentRequest("Check tires and route to charger")) is True
    assert "approval_respond" in eng_deep.action_handlers
    assert "deep_cancel" in eng_deep.action_handlers
