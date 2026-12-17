"""A prompt prefix that does not change between turns.

The Edge-LLM daemon reuses its KV cache for a byte-identical prompt prefix. The chat template renders the system
message first and the tool block after it, so anything volatile in either one (the time, the GPS fix, a changing tool
list) invalidates the whole prefix. With the static prefix on, the system message and the tool list are fixed and the
volatile state travels in a ``<live_context>`` block on the newest user message of the request copy only.
"""
from __future__ import annotations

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


def _block(live: str) -> str:
    return f"{LIVE_OPEN}\n{live}\n{LIVE_CLOSE}"


def attach_live_context(messages: list[dict], live: str) -> list[dict]:
    """A new list whose last user message carries the live block; the inputs are not changed.

    A history with no user message gets a trailing user message holding the block."""
    out = list(messages)
    if not live:
        return out
    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            merged = [*content, {"type": "text", "text": "\n\n" + _block(live)}]
        else:
            merged = (content or "") + "\n\n" + _block(live)
        out[i] = {**msg, "content": merged}
        return out
    out.append({"role": "user", "content": _block(live)})
    return out


def stable_tool_order(schemas: list[dict]) -> list[dict]:
    """The tool list sorted by function name, first of any duplicate name kept."""
    seen: dict[str, dict] = {}
    for schema in schemas:
        name = (schema.get("function") or {}).get("name", "")
        seen.setdefault(name, schema)
    return [seen[name] for name in sorted(seen)]
