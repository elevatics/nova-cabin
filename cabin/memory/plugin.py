"""Plugin entry: persisted sessions, compaction, driver profile, and Knowledge Library."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

log = logging.getLogger("memory.plugin")


def install(engine) -> None:
    if not engine.sim and engine.cfg.flag("MEMORY", True):
        from . import RESUME_TURNS, Memory, resume_window_s
        try:
            engine.memory = Memory(
                engine, driver_id=engine.cfg.get("DRIVER_ID", "driver"),
                budget_tokens=int(engine.cfg.num("MEMORY_BUDGET_TOKENS", 3500)),
                resume_s=resume_window_s(engine.cfg),
                resume_turns=int(engine.cfg.num("MEMORY_RESUME_TURNS", RESUME_TURNS)), defer=True)
        except Exception:
            log.exception("memory unavailable; continuing without it")
            engine.memory = None

    try:
        from .knowledge import KnowledgeLibrary, install_knowledge_tools

        kb_dir_raw = engine.cfg.get("KNOWLEDGE_DIR", "").strip() if hasattr(engine, "cfg") else ""
        embedder = getattr(getattr(engine, "memory", None), "_embedder", None)
        kb = KnowledgeLibrary(embedder=embedder)
        engine.knowledge = kb
        install_knowledge_tools(engine, kb)

        async def _seed_kb() -> None:
            seed_dir = Path(__file__).resolve().parents[2] / "assets" / "knowledge"
            if seed_dir.is_dir():
                await asyncio.to_thread(kb.ingest_dir, seed_dir, category="diagnostics")
            if kb_dir_raw:
                await asyncio.to_thread(kb.ingest_dir, Path(kb_dir_raw), category="manual")

        try:
            asyncio.get_running_loop().create_task(_seed_kb())
        except RuntimeError:
            pass
    except Exception:
        log.exception("knowledge library unavailable; continuing without it")
        engine.knowledge = None
