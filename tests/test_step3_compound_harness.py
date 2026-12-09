"""Tests for Step 3: durable SqliteSaver harness, stuck-loop breaker, 3-layer MRL memory, DSPy GEPA scaffold."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.agents.deep.harness import NovaDeepHarness, ThreadSafeSqliteSaver
from cabin.agents.deep.middleware import build_middleware, make_stuck_loop_middleware
from cabin.dspy_modules import load_compiled_artifact
from cabin.guard.classes import Guard
from cabin.guard.policy import ResponseObligations, TurnOutcomes
from cabin.memory import Memory
from cabin.memory.store import EMBED_DIM, SessionStore, truncate_normalize_mrl
from cabin.tools import Vehicle
from scripts.optimize_dspy_thor import (
    build_firewall_examples,
    build_router_examples,
    deterministic_split,
    score_firewall,
    score_tool_route,
)
from scripts.optimize_dspy_thor import (
    main as optimize_main,
)


class _FakeToolChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class _FakeTools:
    def __init__(self) -> None:
        self.schemas = []
        self.methods = {}
        self.captions = {}

    def extend(self, schemas, methods, captions=None):
        return None

    async def run(self, name, args):
        return {"ok": True, "tool": name, "args": args}, None, None


def _make_cfg():
    data = {
        "AGENT_HARNESS": "deep",
        "LLM_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "sk-test-fake",
        "OPENROUTER_MODEL": "liquid/lfm-2.5-24b-a2b",
    }
    return SimpleNamespace(
        get=lambda k, d="": str(data.get(k, d)),
        num=lambda k, d: float(data.get(k, d)),
        flag=lambda k, d=False: bool(data.get(k, d)),
        llm=lambda: {
            "provider": "openrouter",
            "model": data["OPENROUTER_MODEL"],
            "api_key": "sk-test-fake",
            "base_url": "https://openrouter.ai/api/v1",
        },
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


def test_durable_sqlite_checkpointer_persists_across_harness_instances(tmp_path):
    cp_path = tmp_path / "checkpoints.db"
    cfg = _make_cfg()
    engine = _make_engine(cfg)

    coord1 = _FakeToolChatModel(messages=iter([AIMessage(content="Cabin temp set to 70F.")]))
    sub1 = _FakeToolChatModel(messages=iter([AIMessage(content="ok")]))
    h1 = NovaDeepHarness(
        engine,
        cfg,
        model=coord1,
        subagent_model=sub1,
        checkpoint_path=cp_path,
        briefs_dir=tmp_path / "briefs",
    )
    assert isinstance(h1.checkpointer, ThreadSafeSqliteSaver)
    res = asyncio.run(h1.run("Set cabin temp to 70F", thread_id="thread-persist"))
    assert "70F" in res.text
    h1.close()

    coord2 = _FakeToolChatModel(messages=iter([AIMessage(content="ok")]))
    sub2 = _FakeToolChatModel(messages=iter([AIMessage(content="ok")]))
    h2 = NovaDeepHarness(
        engine,
        cfg,
        model=coord2,
        subagent_model=sub2,
        checkpoint_path=cp_path,
        briefs_dir=tmp_path / "briefs",
    )
    saved = asyncio.run(h2.checkpointer.aget_tuple({"configurable": {"thread_id": "thread-persist"}}))
    assert saved is not None
    h2.close()

    h_mem = NovaDeepHarness(engine, cfg, model=coord2, subagent_model=sub2, checkpointer=MemorySaver())
    assert isinstance(h_mem.checkpointer, MemorySaver)


def test_stuck_loop_breaker_identical_calls_and_errors():
    mw = make_stuck_loop_middleware(max_repeats=3)
    seen_calls = 0

    async def ok_handler(req):
        nonlocal seen_calls
        seen_calls += 1
        call = req.tool_call
        return ToolMessage(content="ok", tool_call_id=call["id"], name=call["name"])

    async def run_calls():
        req_same = SimpleNamespace(tool_call={"id": "c1", "name": "find_places", "args": {"query": "coffee"}})
        r1 = await mw.awrap_tool_call(req_same, ok_handler)
        r2 = await mw.awrap_tool_call(req_same, ok_handler)
        r3 = await mw.awrap_tool_call(req_same, ok_handler)
        req_diff = SimpleNamespace(tool_call={"id": "c4", "name": "find_places", "args": {"query": "tea"}})
        r4 = await mw.awrap_tool_call(req_diff, ok_handler)
        return r1, r2, r3, r4

    r1, r2, r3, r4 = asyncio.run(run_calls())
    assert r1.content == "ok" and r2.content == "ok"
    assert r3.status == "error" and "STUCK_LOOP_BREAKER" in r3.content
    assert r4.content == "ok"
    assert seen_calls == 3

    mw_err = make_stuck_loop_middleware(max_repeats=3)

    async def err_handler(req):
        call = req.tool_call
        return ToolMessage(content="ERROR: network timeout", tool_call_id=call["id"], name=call["name"], status="error")

    async def run_errors():
        outs = []
        for idx in range(3):
            req = SimpleNamespace(tool_call={"id": f"e{idx}", "name": "web_search", "args": {"q": f"v{idx}"}})
            outs.append(await mw_err.awrap_tool_call(req, err_handler))
        return outs

    e1, e2, e3 = asyncio.run(run_errors())
    assert e1.content.startswith("ERROR:")
    assert e2.content.startswith("ERROR:")
    assert "STUCK_LOOP_BREAKER" in e3.content

    assembled = build_middleware(_make_cfg(), Guard(), ResponseObligations(), TurnOutcomes())
    assert len(assembled) >= 3


class _FakeEmbedder:
    """Deterministic 768-d embedder aligned along orthogonal semantic axes for MRL truncation tests."""

    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        vec = [0.0] * 768
        if any(k in low for k in ("coffee", "espresso", "oat", "latte", "drink", "caffeine", "beverage")):
            vec[0] = 1.0
        if any(k in low for k in ("charger", "supercharger", "tesla", "ev", "charging")):
            vec[1] = 1.0
        if any(k in low for k in ("cabin", "temperature", "celsius", "climate")):
            vec[2] = 1.0
        if not any(vec[:3]):
            vec[3] = 1.0
        return vec


class _FailingEmbedder:
    def embed_query(self, _text: str) -> list[float]:
        raise ConnectionError("Ollama unavailable")


def test_three_layer_mrl_hybrid_memory_lifecycle_and_purge(tmp_path):
    db_path = tmp_path / "memory.db"
    store = SessionStore(db_path)
    emb = _FakeEmbedder()

    raw_768 = [3.0, 4.0] + [0.0] * 766
    packed = truncate_normalize_mrl(raw_768, EMBED_DIM)
    vec = np.frombuffer(packed, dtype=np.float32)
    assert len(vec) == EMBED_DIM
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    assert abs(float(vec[0]) - 0.6) < 1e-5

    now = 1000.0
    c_old = store.add_cell(
        "driver_a",
        "Driver prefers 22 degrees Celsius in cabin",
        kind="preference",
        subject="cabin_temp",
        embedder=emb,
        now=now,
    )
    c_new = store.add_cell(
        "driver_a",
        "Driver prefers 20 degrees Celsius in cabin",
        kind="preference",
        subject="cabin_temp",
        embedder=emb,
        now=now + 10,
    )
    assert c_new != c_old

    c_drink = store.add_cell(
        "driver_a",
        "Driver likes oat milk flat white coffee",
        kind="preference",
        subject="morning_drink",
        embedder=emb,
        now=now + 20,
    )
    store.add_cell(
        "driver_a",
        "Temporary detour near Mountain View exit",
        kind="foresight",
        subject="detour",
        valid_until=now + 30,
        embedder=emb,
        now=now + 20,
    )
    store.add_cell(
        "driver_b",
        "Driver B loves iced matcha latte",
        kind="preference",
        subject="morning_drink",
        embedder=emb,
        now=now + 20,
    )

    s1 = store.consolidate_scene(
        "driver_a",
        "commute_habits",
        "Drinks oat milk flat white and keeps cool cabin.",
        cell_ids=[c_new],
        embedder=emb,
        now=now + 25,
    )
    s2 = store.consolidate_scene(
        "driver_a",
        "commute_habits",
        "Updated: drinks oat milk espresso on morning commute and keeps cabin at 20C.",
        cell_ids=[c_new],
        embedder=emb,
        now=now + 30,
    )
    assert s2 > s1

    store.add_edge("driver_a", "driver", "prefers_drink", "oat milk flat white", cell_id=c_drink, now=now + 25)
    store.add_edge("driver_a", "morning_drink", "pair_with", "Palo Alto cafe", now=now + 25)

    # Active at now + 26 -> includes temporary detour; vector recall matches espresso/coffee semantically.
    recalled_coffee = store.recall("driver_a", "caffeine beverage", embedder=emb, now=now + 26)
    assert any("oat milk flat white" in c["content"] for c in recalled_coffee["cells"])
    assert len(recalled_coffee["scenes"]) == 1 and recalled_coffee["scenes"][0]["version"] == 2
    assert any(e["dst"] == "oat milk flat white" for e in recalled_coffee["edges"])

    # Contradiction superseding: only 20 degrees remains active for cabin_temp.
    recalled_temp = store.recall("driver_a", "cabin climate", embedder=emb, now=now + 50)
    temp_texts = [c["content"] for c in recalled_temp["cells"]]
    assert any("20 degrees" in t for t in temp_texts)
    assert all("22 degrees" not in t for t in temp_texts)
    # Expired foresight cell must be excluded at now + 50.
    assert all("detour" not in c["content"] for c in recalled_temp["cells"])

    # Graceful offline / lexical-only fallback when embedder fails.
    recalled_lex = store.recall("driver_a", "oat milk coffee", embedder=_FailingEmbedder(), now=now + 50)
    assert any("oat milk flat white" in c["content"] for c in recalled_lex["cells"])

    # Async Memory facade + purge(driver_a) leaves driver_b intact.
    eng = SimpleNamespace(messages=[], system_extra=[], intercepts=[], closers=[], cfg=None)
    mem = Memory(eng, db_path, driver_id="driver_a")
    out_async = asyncio.run(mem.recall("oat milk"))
    assert any("oat milk" in c["content"] for c in out_async["cells"])

    store.purge("driver_a")
    assert store.recall("driver_a", "oat milk", embedder=emb, now=now + 50) == {"cells": [], "scenes": [], "edges": []}
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM mem_cells WHERE driver_id='driver_a'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM mem_scenes WHERE driver_id='driver_a'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM mem_edges WHERE driver_id='driver_a'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM mem_cells WHERE driver_id='driver_b'").fetchone()[0] == 1


def test_dspy_gepa_fixtures_scoring_and_dry_run(tmp_path):
    router_ex = build_router_examples()
    fw_ex = build_firewall_examples()
    assert len(router_ex) >= 40
    assert len(fw_ex) >= 20

    r_train, r_val = deterministic_split(router_ex, val_ratio=0.25)
    assert r_train and r_val
    assert score_tool_route({"domains": "vehicle, navigation"}, {"domains": "vehicle, navigation"})[0] == 1.0
    assert score_tool_route({"domains": "vehicle"}, {"domains": "commerce"})[0] == 0.0

    assert score_firewall({"is_injection": True, "is_phishing": False}, {"is_injection": True, "is_phishing": False})[0] == 1.0
    assert score_firewall({"is_injection": True, "is_phishing": False}, {"is_injection": False, "is_phishing": False})[0] == 0.5

    assert load_compiled_artifact("nonexistent_artifact") is None
    assert optimize_main(["--dry-run"]) == 0
    assert json.loads((ROOT / "cabin" / "orchestration" / "surface_routing.json").read_text())["version"] == 1
