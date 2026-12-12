"""Self-hosted Deep Agents SDK harness wrapper for Nova."""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from ...guard.classes import Guard
from ...guard.policy import ResponseObligations, TurnOutcomes
from ...memory.tools import make_deep_memory_tools
from ..lc.models import chat_model
from ..lc.search import CostLedger
from .backend import DEFAULT_PERMISSIONS, build_backend, build_store, sync_driver_memory
from .middleware import build_middleware
from .subagents import build_subagents
from .toolkits import coordination_tools, credit_tools, search_tools

log = logging.getLogger("agents.deep.harness")

COORDINATOR_PROMPT = """You are Nova, an in-cabin automotive AI coordinator orchestrating specialized subagents.

Rules:
1. Delegate domain actions to specialist subagents via `task` (`vss-vehicle`, `navigation-mapbox`, `sales-wallet`, `google-workspace`, `research-local`, or `research-mda` when available).
2. Before or during research that may touch existing work, ask `google-workspace` to run `workspace_check_existing` across authorized Drive/Docs/Mail/Calendar/Tasks (respecting `<<untrusted>>` fences).
3. For quick factual web lookups, use `exa_search` or `tavily_search` directly; for deep research, produce Executive Summary, Key Findings, Detailed Sections, Open Questions, and Sources, and offer/export to Google Docs via `workspace_export_research_doc` with voice/touch confirmation.
4. For complex multi-step plans, use `write_todos` to track steps concisely.
5. Safety first: never execute T5 vehicle controls, never fabricate readings when `<UNKNOWN>` appears, never display wallet balances or spending limits, and never bypass confirmation on checkout or Google Workspace writes.
6. Keep spoken driver responses concise, clear, and factual.
"""

DEFAULT_INTERRUPT_ON = {
    "shop_request_checkout": {"allowed_decisions": ["approve", "reject"]},
    "gmail_create_draft": {"allowed_decisions": ["approve", "reject"]},
    "calendar_create_event": {"allowed_decisions": ["approve", "reject"]},
    "tasks_create_task": {"allowed_decisions": ["approve", "reject"]},
    "drive_create_file": {"allowed_decisions": ["approve", "reject"]},
    "docs_update_doc": {"allowed_decisions": ["approve", "reject"]},
    "workspace_export_research_doc": {"allowed_decisions": ["approve", "reject"]},
}


@dataclass
class HarnessRunResult:
    thread_id: str
    text: str
    interrupted: bool = False
    interrupts: list[dict[str, Any]] = field(default_factory=list)
    todos: list[dict[str, Any]] = field(default_factory=list)
    outcomes: dict[tuple[str, str], tuple[bool, str]] = field(default_factory=dict)


def _extract_interrupts(chunk_or_state: Any) -> list[dict[str, Any]]:
    raw = chunk_or_state.get("__interrupt__") if isinstance(chunk_or_state, dict) else None
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        val = getattr(item, "value", item)
        if isinstance(val, dict):
            reqs = val.get("action_requests") or [val]
            for req in reqs:
                if isinstance(req, dict):
                    out.append({
                        "id": str(getattr(item, "id", "") or uuid.uuid4().hex[:8]),
                        "tool": str(req.get("name") or req.get("action") or "action"),
                        "args": req.get("args") or req.get("arguments") or {},
                        "description": str(req.get("description") or ""),
                    })
        else:
            out.append({"id": uuid.uuid4().hex[:8], "tool": "action", "args": {}, "description": str(val)})
    return out


def _extract_final_text(state_or_msgs: Any) -> str:
    msgs = state_or_msgs.get("messages", []) if isinstance(state_or_msgs, dict) else []
    for m in reversed(msgs):
        content = getattr(m, "content", None)
        calls = getattr(m, "tool_calls", None)
        if isinstance(content, str) and content.strip() and not calls and m.__class__.__name__ == "AIMessage":
            return content.strip()
    return ""


def default_checkpoint_path() -> Path:
    """Return durable LangGraph SQLite checkpoint DB path under ``XDG_DATA_HOME/nova-cabin``."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "nova-cabin" / "checkpoints.db"


class ThreadSafeSqliteSaver(SqliteSaver):
    """``SqliteSaver`` with WAL mode and asyncio-safe ``a*`` checkpoint methods."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        super().__init__(conn)
        self._op_lock = threading.Lock()
        with self._op_lock:
            self.setup()

    @classmethod
    def open(cls, path: str | Path) -> ThreadSafeSqliteSaver:
        db_path = Path(path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return cls(conn)

    def _run_locked(self, fn, *args, **kwargs):
        with self._op_lock:
            return fn(*args, **kwargs)

    async def aget_tuple(self, config):
        return await asyncio.to_thread(self._run_locked, self.get_tuple, config)

    async def alist(self, config, *, filter=None, before=None, limit=None) -> AsyncIterator[Any]:
        items = await asyncio.to_thread(
            self._run_locked,
            lambda: list(self.list(config, filter=filter, before=before, limit=limit)),
        )
        for item in items:
            yield item

    async def aput(self, config, checkpoint, metadata, new_versions):
        return await asyncio.to_thread(self._run_locked, self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        await asyncio.to_thread(self._run_locked, self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self._run_locked, self.delete_thread, thread_id)

    def close(self) -> None:
        with self._op_lock:
            try:
                self.conn.close()
            except Exception as exc:  # noqa: BLE001
                log.debug("checkpoint db close skipped: %s", exc)


class NovaDeepHarness:
    """Assembles and executes Nova's Deep Agents coordinator + scoped subagents."""

    def __init__(
        self,
        engine,
        cfg,
        *,
        model=None,
        subagent_model=None,
        store=None,
        checkpointer=None,
        checkpoint_path: Path | None = None,
        briefs_dir: Path | None = None,
        enable_todos: bool = True,
    ) -> None:
        self.engine = engine
        self.cfg = cfg
        self.model = model
        self.subagent_model = subagent_model
        self.store = store if store is not None else build_store()
        self._owns_checkpointer = checkpointer is None
        if checkpointer is not None:
            self.checkpointer = checkpointer
        else:
            target = checkpoint_path or default_checkpoint_path()
            try:
                self.checkpointer = ThreadSafeSqliteSaver.open(target)
            except Exception as exc:  # noqa: BLE001
                log.warning("SqliteSaver unavailable at %s (%s); falling back to MemorySaver", target, exc)
                self.checkpointer = MemorySaver()
                self._owns_checkpointer = False
        self.briefs_dir = briefs_dir
        self.enable_todos = enable_todos
        self.active_pid = "driver"

    def close(self) -> None:
        """Close the owned SQLite checkpoint connection if open."""
        if self._owns_checkpointer and hasattr(self.checkpointer, "close"):
            self.checkpointer.close()
            self._owns_checkpointer = False

    def _pid_getter(self) -> str:
        return self.active_pid

    async def compile(
        self,
        *,
        pid: str = "driver",
        profile_text: str = "",
        guard: Guard | None = None,
        obligations: ResponseObligations | None = None,
        outcomes: TurnOutcomes | None = None,
        extra_tools: list | None = None,
    ):
        self.active_pid = pid or "driver"
        mem = getattr(self.engine, "memory", None)
        user_md = ""
        memory_md = ""
        md_sync = getattr(mem, "md_sync", None)
        if md_sync is not None and hasattr(md_sync, "markdown_texts"):
            try:
                user_md, memory_md = md_sync.markdown_texts()
            except Exception as exc:  # noqa: BLE001
                log.debug("markdown_texts skipped: %s", exc)
        sync_driver_memory(self.store, self.active_pid, profile_text, user_md=user_md, memory_md=memory_md)

        g = guard or getattr(self.engine, "guard", None) or Guard()
        g.begin_turn()
        obl = obligations or ResponseObligations()
        out = outcomes or TurnOutcomes()
        ledger = CostLedger(float(self.cfg.get("RESEARCH_MAX_COST_USD") or 0.50))

        coord_model = self.model if self.model is not None else chat_model(self.cfg, "coordinator")
        if coord_model is None:
            raise RuntimeError("No LLM configured for NovaDeepHarness")

        mw = build_middleware(
            self.cfg,
            g,
            obl,
            out,
            ledger,
            role="coordinator",
            enable_todos=self.enable_todos,
            typesafe=getattr(self.engine, "typesafe", None),
        )
        backend = build_backend(self.store, briefs_dir=self.briefs_dir, pid_getter=self._pid_getter)
        subagents = await build_subagents(
            self.engine,
            self.cfg,
            pid=self.active_pid,
            subagent_model=self.subagent_model,
            middleware=mw[:2],
        )
        tools = (
            list(extra_tools)
            if extra_tools is not None
            else [
                *search_tools(self.engine, ledger=ledger),
                *credit_tools(self.engine),
                *coordination_tools(self.engine),
                *make_deep_memory_tools(self.engine),
            ]
        )

        mem_files = ["/memories/AGENTS.md"]
        if user_md.strip():
            mem_files.append("/memories/USER.md")
        if memory_md.strip():
            mem_files.append("/memories/MEMORY.md")

        agent = create_deep_agent(
            model=coord_model,
            tools=tools,
            system_prompt=COORDINATOR_PROMPT,
            middleware=mw,
            subagents=subagents,
            skills=["/skills/"],
            memory=mem_files,
            permissions=DEFAULT_PERMISSIONS,
            backend=backend,
            interrupt_on=DEFAULT_INTERRUPT_ON,
            checkpointer=self.checkpointer,
            store=self.store,
            name="nova-deep-coordinator",
        )
        return agent, obl, out

    async def run(
        self,
        request_text: str,
        *,
        pid: str = "driver",
        profile_text: str = "",
        thread_id: str | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        compiled: tuple | None = None,
        steer_queue: asyncio.Queue[str] | None = None,
    ) -> HarnessRunResult:
        tid = thread_id or uuid.uuid4().hex[:10]
        agent, obl, out = compiled if compiled is not None else await self.compile(pid=pid, profile_text=profile_text)
        config = {"configurable": {"thread_id": tid}}
        return await self._execute(
            agent, {"messages": [{"role": "user", "content": request_text}]},
            config, tid, obl, out, on_event, steer_queue=steer_queue,
        )

    async def resume(
        self,
        agent,
        thread_id: str,
        decision: str,
        *,
        obligations: ResponseObligations | None = None,
        outcomes: TurnOutcomes | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        steer_queue: asyncio.Queue[str] | None = None,
    ) -> HarnessRunResult:
        obl = obligations or ResponseObligations()
        out = outcomes or TurnOutcomes()
        config = {"configurable": {"thread_id": thread_id}}
        cmd = Command(resume={"decisions": [{"type": "approve" if decision == "approve" else "reject"}]})
        return await self._execute(agent, cmd, config, thread_id, obl, out, on_event, steer_queue=steer_queue)

    async def _execute(
        self,
        agent,
        inp: Any,
        config: dict,
        thread_id: str,
        obl: ResponseObligations,
        out: TurnOutcomes,
        on_event: Callable[[dict[str, Any]], Any] | None,
        *,
        steer_queue: asyncio.Queue[str] | None = None,
    ) -> HarnessRunResult:
        last_state: dict[str, Any] = {}
        interrupts: list[dict[str, Any]] = []
        todos: list[dict[str, Any]] = []

        async def _consume(current_inp: Any) -> None:
            nonlocal last_state, interrupts, todos
            async for chunk in agent.astream(current_inp, config=config, stream_mode="values"):
                if isinstance(chunk, dict):
                    last_state = chunk
                    if chunk.get("todos") is not None:
                        todos = list(chunk["todos"])
                        if on_event:
                            on_event({"type": "todos", "todos": todos})
                    if chunk.get("__interrupt__"):
                        interrupts = _extract_interrupts(chunk)
                        if on_event:
                            on_event({"type": "interrupt", "interrupts": interrupts})

        await _consume(inp)
        while not interrupts and steer_queue is not None and not steer_queue.empty():
            notes: list[str] = []
            while not steer_queue.empty():
                notes.append(str(steer_queue.get_nowait()))
            if not notes:
                break
            if on_event:
                on_event({"type": "steered", "instructions": notes})
            await _consume({"messages": [{"role": "user", "content": "Driver mid-run update:\n" + "\n".join(notes)}]})

        if interrupts:
            return HarnessRunResult(
                thread_id=thread_id,
                text="Awaiting driver confirmation.",
                interrupted=True,
                interrupts=interrupts,
                todos=todos,
                outcomes=out.summary(),
            )

        text = obl.enforce(_extract_final_text(last_state) or "Done.")
        if on_event:
            on_event({"type": "done", "text": text})
        return HarnessRunResult(
            thread_id=thread_id,
            text=text,
            interrupted=False,
            interrupts=[],
            todos=todos,
            outcomes=out.summary(),
        )
