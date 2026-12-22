"""Rolling compaction of an OpenAI-format conversation.

Older turns collapse into one summary message; the last KEEP_TURNS turns stay
verbatim. A turn starts at a user message, so an assistant tool_calls message
is never separated from its tool replies and the kept tail never starts with a
tool message.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable

from ..prompt_prefix import strip_live_context

log = logging.getLogger("memory.compaction")

KEEP_TURNS = 6
SUMMARY_PREFIX = "Summary of the earlier conversation: "
_TOOL_RESULT_CLIP = 400
_FALLBACK_CLIP = 1200
TOOL_RESULT_KEEP_CHARS = 1200
TOOL_CLIP_MARKER = "chars trimmed]"
_CLIPPED = re.compile(r"\n\[…\d+ " + re.escape(TOOL_CLIP_MARKER) + r"\Z")


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4 + 1


def _is_summary(m: dict) -> bool:
    return m.get("role") == "system" and str(m.get("content") or "").startswith(SUMMARY_PREFIX)


def _split_turns(body: list[dict]) -> list[list[dict]]:
    turns: list[list[dict]] = []
    for m in body:
        if m.get("role") == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    return turns


def _render(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        role = m.get("role")
        if _is_summary(m):
            lines.append("earlier summary: " + str(m["content"])[len(SUMMARY_PREFIX):])
        elif role == "tool":
            lines.append("tool result: " + str(m.get("content") or "")[:_TOOL_RESULT_CLIP])
        elif role == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                fn = c.get("function", {})
                lines.append(f"tool call: {fn.get('name')}({str(fn.get('arguments') or '')[:200]})")
            if m.get("content"):
                lines.append("assistant: " + str(m["content"]))
        else:
            lines.append(f"{role}: {strip_live_context(m.get('content')) or ''}")
    return "\n".join(lines)


async def compact(messages: list[dict], budget_tokens: int,
                  summarise: Callable[[str], Awaitable[str]]) -> list[dict]:
    if estimate_tokens(messages) <= budget_tokens:
        return messages
    head = [m for m in messages if m.get("role") == "system" and not _is_summary(m)]
    rest = [m for m in messages if m not in head]
    turns = _split_turns(rest)
    if len(turns) <= KEEP_TURNS:
        return messages
    old = [m for t in turns[:-KEEP_TURNS] for m in t]
    kept = [m for t in turns[-KEEP_TURNS:] for m in t]
    text = _render(old)
    try:
        summary = (await summarise(text)).strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("summariser failed (%s); using a clipped digest", type(exc).__name__)
        summary = text[-_FALLBACK_CLIP:]
    return [*head, {"role": "system", "content": SUMMARY_PREFIX + summary}, *kept]


def _clip_text(text: str, keep: int) -> str | None:
    """The digest of an over-long text, or None when it is short enough or already a digest."""
    if len(text) <= keep or _CLIPPED.search(text):
        return None
    if keep >= 256 and text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if isinstance(obj, dict):
            # Preserve decisions even when they follow a large payload.
            digest = {"truncated": True}
            def encode():
                return json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
            for key in ("ok", "blocked", "stale", "flagged", "error", "service", "action",
                        "value", "count", "simulated", "parked", "as_of"):
                if key in obj:
                    digest[key] = obj[key]
                    if len(encode()) > keep // 2:
                        del digest[key]
            digest["partial"] = ""
            room = keep - len(encode())
            while room > 0:
                head = text[:room]
                if head.rfind("<<untrusted") > head.rfind("<<end>>"):
                    head += "<<end>>"
                digest["partial"] = head + f"[…{len(text) - room} {TOOL_CLIP_MARKER}"
                result = encode()
                if len(result) <= keep:
                    return result
                room -= len(result) - keep
            del digest["partial"]
            return encode()
    return f"{text[:keep]}\n[…{len(text) - keep} {TOOL_CLIP_MARKER}"


def clip_tool_results(messages: list[dict], keep: int) -> int:
    """Shorten the tool results of earlier turns to a head plus a trimmed-count marker, in place.

    Only content changes: every tool message and its tool_call_id stays, so call and result pairing is intact. The
    newest user message and what follows it are the current turn and are left whole. A digest carries the marker and is
    skipped on later passes, so a result is clipped once. Returns the number of messages changed."""
    if keep <= 0:
        return 0
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    changed = 0
    for m in messages[:last_user]:
        if m.get("role") != "tool":
            continue
        content = m.get("content")
        if isinstance(content, str):
            digest = _clip_text(content, keep)
            if digest is not None:
                m["content"] = digest
                changed += 1
        elif isinstance(content, list):
            hit = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    digest = _clip_text(part["text"], keep)
                    if digest is not None:
                        part["text"] = digest
                        hit = True
            changed += hit
    return changed
