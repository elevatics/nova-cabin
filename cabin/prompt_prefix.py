"""A prompt prefix that does not change between turns.

The Edge-LLM daemon reuses its KV cache for a byte-identical prompt prefix. The chat template renders the system
message first and the tool block after it, so anything volatile in either one (the time, the GPS fix, a changing tool
list) invalidates the whole prefix. With the static prefix on, the system message and the tool list are fixed and the
volatile state travels in a ``<live_context>`` block on the user message of the turn it belongs to.

The block is written into the stored history when the turn's first request is built and never rendered again, so each
request is the previous request, the reply and the new user message: the longest extension the daemon can restore.
"""
from __future__ import annotations

import re

LIVE_OPEN = "<live_context>"
LIVE_CLOSE = "</live_context>"


def static_prefix_enabled(cfg) -> bool:
    """``PROMPT_STATIC_PREFIX``: ``auto`` (on for the TRT provider only), ``true`` or ``false``."""
    mode = cfg.get("PROMPT_STATIC_PREFIX", "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    return cfg.get("LLM_PROVIDER", "openrouter").strip().lower() == "trt_edgellm"


def prime_enabled(cfg) -> bool:
    """``PROMPT_PRIMER``: ``auto`` (the TRT provider with the static prefix), ``on`` (any static prefix) or ``off``."""
    mode = cfg.get("PROMPT_PRIMER", "auto").strip().lower()
    if mode in ("0", "false", "no", "off") or not static_prefix_enabled(cfg):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    return cfg.get("LLM_PROVIDER", "openrouter").strip().lower() == "trt_edgellm"


def _block(live: str) -> str:
    return f"{LIVE_OPEN}\n{live}\n{LIVE_CLOSE}"


def neutralise_live_tags(text: str) -> str:
    """User-supplied text with the live block's tags escaped, so it can never pass for a sealed block."""
    return text.replace(LIVE_OPEN, "&lt;live_context&gt;").replace(LIVE_CLOSE, "&lt;/live_context&gt;")


_BLOCK_RE = re.compile(re.escape(LIVE_OPEN) + r".*?" + re.escape(LIVE_CLOSE), re.DOTALL)
_BLOCK_WITH_GAP_RE = re.compile(r"(?:\n\n)?" + _BLOCK_RE.pattern, re.DOTALL)


def has_live_context(content) -> bool:
    """Whether a message's content already carries a live block."""
    if isinstance(content, list):
        return any(isinstance(p, dict) and LIVE_OPEN in str(p.get("text") or "") for p in content)
    return isinstance(content, str) and LIVE_OPEN in content


def strip_live_context(content):
    """The content without its live block (for transcripts and summaries); other content is returned as it is."""
    if isinstance(content, str):
        return _BLOCK_WITH_GAP_RE.sub("", content) if LIVE_OPEN in content else content
    if isinstance(content, list) and has_live_context(content):
        parts = []
        for part in content:
            if isinstance(part, dict) and LIVE_OPEN in str(part.get("text") or ""):
                rest = _BLOCK_WITH_GAP_RE.sub("", str(part["text"]))
                if rest:
                    parts.append({**part, "text": rest})
            else:
                parts.append(part)
        return parts
    return content


def _with_block(content, live: str):
    if isinstance(content, list):
        return [*content, {"type": "text", "text": "\n\n" + _block(live)}]
    return (content or "") + "\n\n" + _block(live)


def _last_user(messages: list[dict]) -> int:
    return next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), -1)


def compact_snapshots(messages: list[dict], budget: int = 6000) -> int:
    """Rebase in batches so ordinary follow-ups still share the cached prefix."""
    changes = []
    saved = 0
    for i in range(_last_user(messages)):
        row = messages[i]
        content = row.get("content")
        if row.get("role") == "user" and has_live_context(content):
            clean = strip_live_context(content)
            saved += len(str(content)) - len(str(clean))
            changes.append((i, {**row, "content": clean}))
    if saved < budget:
        return 0
    for i, row in changes:
        messages[i] = row
    return saved


def attach_live_context(messages: list[dict], live: str) -> list[dict]:
    """A new list whose last user message carries the live block; the inputs are not changed.

    A last user message that already carries a block is left alone. A history with no user message gets a trailing
    user message holding the block."""
    out = list(messages)
    if not live:
        return out
    i = _last_user(out)
    if i < 0:
        out.append({"role": "user", "content": _block(live)})
    elif not has_live_context(out[i].get("content")):
        out[i] = {**out[i], "content": _with_block(out[i].get("content"), live)}
    return out


def seal_live_context(messages: list[dict], live: str) -> bool:
    """Write the live block into the history's last user message, once; a message that has one keeps it.

    True when this call wrote the block."""
    if not live:
        return False
    i = _last_user(messages)
    if i < 0:
        messages.append({"role": "user", "content": _block(live)})
    elif not has_live_context(messages[i].get("content")):
        compact_snapshots(messages)
        messages[i]["content"] = _with_block(messages[i].get("content"), live)
    else:
        return False
    return True


def hint_note(hint: str, sealed: str | None) -> list[dict]:
    """The one-off message that carries a hint the turn's sealed block does not: a new hint, or a changed one.

    It goes after the history in the request only and is never stored."""
    return [{"role": "user", "content": hint}] if hint and hint != sealed else []


def canonical_tool_turns(messages: list[dict]) -> list[dict]:
    """The history with every assistant tool-call message in the shape the engine stores it: ``content`` present,
    calls as ``id``, ``type``, ``function`` (``name``, ``arguments``) in that order.

    The pipeline's context writes such a message in another shape during the turn; sending one shape every time keeps
    the next request an extension of this one."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            rest = {k: v for k, v in m.items() if k not in ("role", "content", "tool_calls")}
            calls = [{"id": c.get("id"), "type": "function",
                      "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                     for c in m["tool_calls"]]
            m = {"role": "assistant", "content": m.get("content"), "tool_calls": calls, **rest}
        out.append(m)
    return out


def stable_tool_order(schemas: list[dict]) -> list[dict]:
    """The tool list sorted by function name, first of any duplicate name kept."""
    seen: dict[str, dict] = {}
    for schema in schemas:
        name = (schema.get("function") or {}).get("name", "")
        seen.setdefault(name, schema)
    return [seen[name] for name in sorted(seen)]


def prepare_trt_request(body: dict) -> dict:
    """Canonicalize the private wire copy. Preserve tool constraints and full stored history."""
    import json
    messages = list(body.get("messages") or [])
    # Keep cancellation metadata in local history only.
    marker = "(interrupted by the driver)"
    for i, msg in enumerate(messages):
        if (isinstance(msg, dict) and msg.get("role") == "assistant"
                and isinstance(msg.get("content"), str) and msg["content"].endswith(marker)):
            text = msg["content"].removesuffix(marker).removesuffix("…").rstrip()
            messages[i] = {**msg, "content": text}
            body = {**body, "messages": messages}
    if not messages or not any(m.get("role") == "user" and has_live_context(m.get("content"))
                               for m in messages if isinstance(m, dict)):
        return body
    compact_snapshots(messages, budget=1)
    tools = body.get("tools")
    if not tools:
        return {**body, "messages": messages}
    ordered = stable_tool_order(tools)
    if len(ordered) != len(tools):
        return {**body, "messages": messages}
    # Sort nested schema keys too. The model template walks properties in insertion order.
    ordered = json.loads(json.dumps(ordered, sort_keys=True, ensure_ascii=False))
    for tool in ordered:
        fn = tool.get("function", {})
        if isinstance(fn.get("description"), str):
            fn["description"] = " ".join(fn["description"].split())
    rest = {k: v for k, v in body.items() if k not in ("messages", "tools")}
    return {"tools": ordered, "messages": messages, **rest}
