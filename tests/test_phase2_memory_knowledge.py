"""Phase 2 tests: hybrid Markdown + SQLite MRL memory, stale-extraction epoch guard, KnowledgeLibrary, and cabin snapshot."""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cabin.cli import main as cli_main
from cabin.config import Settings
from cabin.memory import Memory
from cabin.memory.knowledge import KnowledgeLibrary, install_knowledge_tools
from cabin.tools import Toolbox


class _FakeEmbedder:
    """Deterministic 256-d MRL-like embedder keyed on automotive keywords."""

    def embed_query(self, text: str) -> list[float]:
        low = (text or "").lower()
        vec = [0.0] * 300
        vec[0] = 1.0 if ("tahoe" in low or "scenic" in low or "route" in low) else 0.05
        vec[1] = 1.0 if ("p0a80" in low or "battery" in low or "pack" in low) else 0.05
        vec[2] = 1.0 if ("70" in low or "temp" in low or "cabin" in low) else 0.05
        vec[3] = 1.0 if ("backpack" in low or "seat" in low or "snapshot" in low) else 0.05
        return vec


class _FakeToolbox(Toolbox):
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.maps = None
        self.search = None
        self.weather = None
        self.charging = None
        self.v = None
        self.metric = False
        self.schemas = []
        self.captions = {}
        self._extra = {}


def _make_engine(tmp_path: Path, **env: str):
    cfg = Settings({"MEMORY": "true", "SESSION_DIGEST": "on", **env})
    eng = SimpleNamespace(
        cfg=cfg,
        messages=[],
        system_extra=[],
        intercepts=[],
        closers=[],
        llm=None,
        tools=_FakeToolbox(cfg),
        emit=lambda k, v: None,
        vehicle=SimpleNamespace(speed_mps=0.0),
    )
    return eng


def test_markdown_sync_human_edit_and_session_digest_pruning(tmp_path: Path):
    eng = _make_engine(tmp_path)
    mem = Memory(eng, tmp_path / "memory.db", driver_id="alice")
    mem._embedder = _FakeEmbedder()

    async def run() -> None:
        res = await mem.remember_markdown("Prefer scenic routes over highways", category="user", subject="route_style")
        assert res["kind"] == "user_pref"
        assert mem.md_sync is not None
        assert "Prefer scenic routes over highways" in mem.md_sync.user_path.read_text(encoding="utf-8")

        # Direct human edit on MEMORY.md (add fact) and USER.md (remove bullet)
        mem.md_sync.memory_path.write_text(
            "# Driver Memory\n\n- [decision:tahoe] Weekend Tahoe cabin booked for Saturday\n",
            encoding="utf-8",
        )
        mem.md_sync.user_path.write_text("# User Preferences\n", encoding="utf-8")

        recalled = await mem.recall_hybrid("Tahoe", category="all", limit=5)
        assert any("Weekend Tahoe cabin" in c["content"] for c in recalled["cells"])
        # Removed line from USER.md should no longer be active
        user_cells = mem.store.list_active_cells("alice", kinds=("user_pref",))
        assert user_cells == []

        # 90-day SESSION_DIGEST pruning
        old_file = mem.md_sync.digests_dir / "2020-01-01-session-1.md"
        mem.md_sync.digests_dir.mkdir(parents=True, exist_ok=True)
        old_file.write_text("# Old Digest\n", encoding="utf-8")
        old_ts = time.time() - 100 * 86400.0
        os.utime(old_file, (old_ts, old_ts))
        mem.store.consolidate_scene("alice", "session_digest:1", "Old topic", now=old_ts)

        new_path = mem.md_sync.write_session_digest(
            2,
            "Planned scenic Lake Tahoe trip with EV charging stops.",
            topics=["tahoe", "ev"],
            embedder=mem._embedder,
        )
        assert new_path is not None and new_path.is_file()
        assert not old_file.exists()
        digests = await mem.recall_hybrid("Lake Tahoe", category="digests", limit=5)
        assert any("Lake Tahoe" in s["summary"] for s in digests["scenes"])

    asyncio.run(run())


def test_voice_memory_tools_and_stale_extraction_epoch_guard(tmp_path: Path):
    eng = _make_engine(tmp_path)
    mem = Memory(eng, tmp_path / "memory.db", driver_id="bob")
    mem._embedder = _FakeEmbedder()
    eng.memory = mem

    async def run() -> None:
        # Tool remember + recall
        r1, _, _ = await eng.tools.run("memory_remember", {"fact": "Cabin temp 70F", "category": "user", "subject": "temp"})
        assert r1["remembered"] is True
        assert any("Cabin temp 70F" in line for line in eng.system_extra)

        r2, _, _ = await eng.tools.run("memory_recall", {"query": "temp"})
        assert any("Cabin temp 70F" in c["content"] for c in r2["cells"])

        # Stale-extraction protection: start mining while forget runs concurrently
        mem.record_text("user", "My favorite coffee is oat cortado")
        await mem.flush()

        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_extract(_turns):
            started.set()
            await release.wait()
            return {"usual_orders": ["oat cortado"], "home_city": "San Jose"}

        mine_task = asyncio.create_task(mem.mine_now(extract=slow_extract))
        await started.wait()
        # User issues forget while extraction is in flight -> bumps memory_epoch
        f_res, _, _ = await eng.tools.run("memory_forget", {"target": "Cabin temp 70F"})
        assert f_res["removed_count"] >= 1
        release.set()
        await mine_task

        # Stale extraction must have been discarded
        prof = mem.profile.load()
        assert prof.home_city is None
        assert "oat cortado" not in prof.usual_orders
        audit_lines = mem.md_sync.audit_path.read_text(encoding="utf-8").splitlines()
        assert any(json.loads(line).get("status") == "discarded_stale" for line in audit_lines)

    asyncio.run(run())


def test_knowledge_library_ingest_dedup_search_and_cli(tmp_path: Path):
    kb = KnowledgeLibrary(tmp_path / "knowledge.db", embedder=_FakeEmbedder())
    seed_md = Path(__file__).resolve().parents[1] / "assets" / "knowledge" / "vehicle_diagnostics_dtc.md"
    r1 = kb.ingest_file(seed_md, category="diagnostics")
    assert r1["chunks"] >= 4 and r1["skipped"] is False
    r2 = kb.ingest_file(seed_md, category="diagnostics")
    assert r2["skipped"] is True

    dtc_json = tmp_path / "dtc.json"
    dtc_json.write_text(json.dumps({"P0B24": {"severity": "high", "action": "Check HV battery module voltage balance"}}), encoding="utf-8")
    r3 = kb.ingest_file(dtc_json, category="dtc")
    assert r3["chunks"] == 1

    hits = kb.search("P0A80 battery pack", category="diagnostics", limit=3)
    assert hits and "P0A80" in hits[0]["heading"]

    eng = _make_engine(tmp_path)
    install_knowledge_tools(eng, kb)
    res, _, _ = asyncio.run(eng.tools.run("knowledge_search", {"query": "P0A80", "limit": 2}))
    assert len(res["hits"]) >= 1

    # CLI smoke test (isolated empty env so offline test never depends on live Ollama)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    assert cli_main(["--env", str(empty_env), "kb", "ingest", str(seed_md), "--category", "diagnostics", "--db", str(tmp_path / "cli_kb.db")]) == 0
    assert cli_main(["--env", str(empty_env), "kb", "search", "P0AA6", "--db", str(tmp_path / "cli_kb.db")]) == 0


def test_cabin_snapshot_remember_hook(monkeypatch, tmp_path: Path):
    from cabin.vision import plugin as vision_plugin

    class _FakeCam:
        ok = True

        def __init__(self, cfg=None) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def latest(self):
            return np.zeros((32, 32, 3), dtype=np.uint8)

    class _FakeVlm:
        async def ask(self, _frame, qid, *, free_text=None):
            return f"Blue backpack on rear seat ({qid})"

        async def close(self) -> None:
            pass

    monkeypatch.setattr(vision_plugin, "Camera", _FakeCam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", lambda *a: SimpleNamespace(stop=lambda: asyncio.sleep(0)))
    monkeypatch.setattr(vision_plugin, "make_vlm", lambda *a, **kw: _FakeVlm())

    eng = _make_engine(tmp_path, VISION="on")
    mem = Memory(eng, tmp_path / "memory.db", driver_id="driver")
    mem._embedder = _FakeEmbedder()
    eng.memory = mem
    vision_plugin.install(eng)

    async def run() -> None:
        out, _, _ = await eng.tools.run("cabin_snapshot_remember", {"note": "Remember my bag on the seat"})
        assert out["saved"] is True
        assert Path(out["path"]).is_file()
        assert "Blue backpack" in out["caption"]

        recalled = await mem.recall_hybrid("backpack", limit=4)
        assert any("Blue backpack" in c["content"] for c in recalled["cells"])

    asyncio.run(run())
