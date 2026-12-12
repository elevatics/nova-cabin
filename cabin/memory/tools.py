"""Foreground voice memory tools (``memory_remember``, ``memory_recall``, ``memory_forget``)."""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("memory.tools")

MEMORY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "memory_remember",
            "description": (
                "Explicitly remember a driver preference, stable fact, or decision immediately across sessions "
                "(e.g. 'Remember that I prefer 70 degrees' or 'Remember my favorite coffee is cortado')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "Concise fact or preference to remember"},
                    "category": {
                        "type": "string",
                        "enum": ["user", "memory", "decision"],
                        "description": "'user' for interaction/comfort preferences (USER.md); 'memory' or 'decision' for facts (MEMORY.md)",
                    },
                    "subject": {"type": "string", "description": "Optional short topic key, e.g. 'cabin_temp', 'route_style'"},
                    "ttl_days": {"type": "integer", "description": "Optional expiration in days for temporary notes"},
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_recall",
            "description": (
                "Recall what Nova has remembered about the driver, past decisions, preferences, or recent session topics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search topic or blank to list remembered facts"},
                    "category": {
                        "type": "string",
                        "enum": ["all", "user", "memory", "digests"],
                        "description": "Filter memory source",
                    },
                    "limit": {"type": "integer", "description": "Max items to return (default 6)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_forget",
            "description": (
                "Immediately forget a remembered fact, preference, or all memory for the driver."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Keyword or phrase to forget (e.g. 'scenic routes', 'coffee')"},
                    "forget_all": {"type": "boolean", "description": "True only when the driver explicitly asks to forget everything"},
                },
                "required": [],
            },
        },
    },
]

MEMORY_CAPTIONS = {
    "memory_remember": "Saving to memory",
    "memory_recall": "Checking memory",
    "memory_forget": "Updating memory",
}


def install_memory_tools(engine, memory) -> None:
    """Register foreground voice memory tools onto ``engine.tools`` (idempotent)."""
    tools = getattr(engine, "tools", None)
    if tools is None or not hasattr(tools, "extend"):
        return
    if getattr(tools, "_memory_tools_installed", False):
        return

    async def memory_remember(
        fact: str = "",
        category: str = "memory",
        subject: str = "",
        ttl_days: int | None = None,
    ):
        clean = str(fact or "").strip()
        if not clean:
            return {"error": "fact is required"}, None, None
        res = await memory.remember_markdown(
            clean,
            category=category,
            subject=subject,
            ttl_days=ttl_days,
            source="voice",
        )
        return {"remembered": True, **res}, None, None

    async def memory_recall(query: str = "", category: str = "all", limit: int = 6):
        res = await memory.recall_hybrid(query, category=category, limit=max(1, min(20, int(limit or 6))))
        return res, None, None

    async def memory_forget(target: str = "", forget_all: bool = False):
        res = await memory.forget_memory(target=target, forget_all=bool(forget_all), source="voice")
        return res, None, None

    tools.extend(
        MEMORY_TOOL_SCHEMAS,
        {
            "memory_remember": memory_remember,
            "memory_recall": memory_recall,
            "memory_forget": memory_forget,
        },
        MEMORY_CAPTIONS,
    )
    tools._memory_tools_installed = True
    log.debug("registered foreground voice memory tools")


def make_deep_memory_tools(engine) -> list:
    """Build LangChain ``StructuredTool`` wrappers for Deep Coordinator / subagents."""
    from langchain_core.tools import StructuredTool

    async def memory_recall(query: str = "", limit: int = 6) -> str:
        """Recall driver preferences, stable facts, and 90-day session digests from Nova's hybrid memory."""
        import json
        mem = getattr(engine, "memory", None)
        if mem is None:
            return json.dumps({"cells": [], "scenes": []})
        if hasattr(mem, "recall_hybrid"):
            res = await mem.recall_hybrid(query, limit=limit)
        else:
            res = await mem.recall(query, limit=limit)
        return json.dumps(res, ensure_ascii=False, default=str)

    async def memory_remember(fact: str, category: str = "memory", subject: str = "") -> str:
        """Save a durable driver preference or decision into USER.md / MEMORY.md and SQLite MRL."""
        import json
        mem = getattr(engine, "memory", None)
        if mem is None or not hasattr(mem, "remember_markdown"):
            return json.dumps({"error": "hybrid memory unavailable"})
        res = await mem.remember_markdown(fact, category=category, subject=subject, source="deep_agent")
        return json.dumps(res, ensure_ascii=False, default=str)

    return [
        StructuredTool.from_function(coroutine=memory_recall, name="memory_recall"),
        StructuredTool.from_function(coroutine=memory_remember, name="memory_remember"),
    ]


__all__ = ["MEMORY_CAPTIONS", "MEMORY_TOOL_SCHEMAS", "install_memory_tools", "make_deep_memory_tools"]
