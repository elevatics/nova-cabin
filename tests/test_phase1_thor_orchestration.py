"""Phase 1B verification: memory tiering, UI warming status, shutdown timeout, sync steer, A2A ledger."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from cabin.agents.deep.coordinator import DeepCoordinatorAgent
from cabin.agents.jobs import AgentJobs
from cabin.config import Settings
from cabin.controller import AssistantController
from cabin.engine import Engine
from cabin.ollama_lifecycle import (
    OllamaLifecycleManager,
    background_models,
    configured_models,
)
from cabin.orchestration.a2a_mesh import A2AMesh, register_default_cards
from cabin.orchestration.gateway_tools import TaskOperations


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int | str]] = []

    async def generate(self, *, model: str, prompt: str = "", keep_alive: int | str = "5m"):
        self.calls.append(("generate", model, keep_alive))
        return {"done": True}

    async def embed(self, *, model: str, input: str = "", keep_alive: int | str = "5m"):
        self.calls.append(("embed", model, keep_alive))
        return {"embeddings": [[0.1]]}


def test_ollama_memory_tiering_and_status_callbacks():
    cfg = Settings({
        "LLM_PROVIDER": "ollama",
        "OLLAMA_MODEL": "qwen4:latest",
        "OLLAMA_VLM_MODEL": "gemma4:e4b",
        "OLLAMA_DECISION_MODEL": "d3:4b",
        "OLLAMA_EMBED_MODEL": "embeddinggemma-2:latest",
        "DSPY_ROUTER_ENABLED": "true",
        "OLLAMA_ROUTER_MODEL": "bonsai-2:latest",
        "AGENT_HARNESS": "deep",
        "DEEP_COORDINATOR_MODEL": "inkling-2-mini:latest",
        "DEEP_SUBAGENT_MODEL": "qwen3.8:latest",
    })
    fg = configured_models(cfg)
    bg = background_models(cfg)
    assert "qwen4:latest" in fg
    assert "inkling-2-mini:latest" not in fg
    assert "qwen3.8:latest" not in fg
    assert bg == ["inkling-2-mini:latest", "qwen3.8:latest"]

    statuses: list[dict] = []
    fake = _FakeClient()

    async def run() -> None:
        mgr = OllamaLifecycleManager(cfg, client=fake, on_status=statuses.append)
        await mgr.prewarm()
        warmed_models = [c[1] for c in fake.calls if c[2] != 0]
        assert set(warmed_models) == set(fg)
        assert "inkling-2-mini:latest" not in warmed_models
        assert statuses[-1]["state"] == "ready"
        assert statuses[-1]["ready"] == len(fg)
        assert statuses[-1]["background"] == bg

        await mgr.close()
        unloaded_models = {c[1] for c in fake.calls if c[2] == 0}
        assert set(fg) <= unloaded_models
        assert set(bg) <= unloaded_models
        assert statuses[-1]["state"] == "idle"

    asyncio.run(run())


def test_engine_stop_honors_extended_closer_timeout(tmp_path: Path):
    async def run() -> None:
        cfg = Settings({"SHUTDOWN_CLOSER_TIMEOUT_S": "5.0"})
        eng = Engine(cfg, lambda k, v: None, tmp_path, sim=True)
        closed = SimpleNamespace(close=lambda: None, flush=lambda: None)
        eng.mic, eng.player = closed, closed
        eng.http = SimpleNamespace(aclose=lambda: asyncio.sleep(0))

        completed = []

        class _SlowCloserOwner:
            shutdown_timeout_s = 6.0

            async def close(self) -> None:
                await asyncio.sleep(0.05)
                completed.append("done")

        eng.closers[:] = [_SlowCloserOwner().close]
        await eng.stop()
        assert completed == ["done"]

    asyncio.run(run())


def test_deep_coordinator_sync_steer_and_a2a_task_ledger():
    eng = SimpleNamespace(cfg=Settings({}), agents=None, system_extra=[], emit=lambda k, v: None)
    coord = DeepCoordinatorAgent(eng)
    q: asyncio.Queue[str] = asyncio.Queue()
    coord._steer_queues["j1"] = q

    assert coord.steer("j1", "avoid paid tolls") is True
    assert q.get_nowait() == "avoid paid tolls"
    assert coord.steer("missing", "hello") is False

    jobs = AgentJobs(eng)
    from cabin.agents.jobs import Job
    jobs.jobs["j1"] = Job("j1", "deep", "Plan Tahoe trip", {}, "Deep: Plan Tahoe trip", status="running", progress="Planning")

    mesh = A2AMesh()
    register_default_cards(mesh, SimpleNamespace(nav_controller=None, agents={}))
    eng.orchestrator = SimpleNamespace(a2a=mesh, broker=None)
    ops = TaskOperations(eng, jobs)
    st = ops.status("j1")
    assert st["ledger_state"] == "working"
    assert st["running_count"] == 1
    assert any(t["task_id"] == "j1" and t["a2a_state"] == "working" for t in ops.list_tasks())


def test_controller_ollama_status_property():
    ctrl = AssistantController()
    seen = []
    ctrl.ollamaStatusChanged.connect(lambda: seen.append(ctrl.ollamaStatus))
    ctrl.apply("ollama_status", {"state": "warming", "ready": 1, "total": 5})
    ctrl.apply("ollama_status", {"state": "ready", "ready": 5, "total": 5})
    assert len(seen) == 2
    assert ctrl.ollamaStatus["state"] == "ready"
