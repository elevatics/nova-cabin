"""One-shot guided-JSON chat call against the TRT daemon, for small classifier and router prompts."""
from __future__ import annotations

import json
import logging

from cabin.trt_broker.openai_transport import shared_trt_http_client

log = logging.getLogger("trt.oneshot")

ROUTER_SCHEMA: dict = {
    "type": "object",
    "properties": {"domains": {"type": "array", "items": {"type": "string"}}},
    "required": ["domains"],
}

FIREWALL_SCHEMA: dict = {
    "type": "object",
    "properties": {"is_injection": {"type": "boolean"}, "is_phishing": {"type": "boolean"}},
    "required": ["is_injection", "is_phishing"],
}


def trt_chat_json_sync(
    cfg,
    messages: list[dict],
    *,
    schema: dict,
    model: str = "router",
    lane: str = "voice_rt",
    max_tokens: int = 160,
    timeout_s: float = 1.5,
) -> dict | None:
    """Guided-JSON completion on ``model``; the parsed object, or ``None`` on any transport or parse error."""
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": 0,
        "max_tokens": max_tokens,
        "guided_decoding": {"json_schema": schema, "jump_forward": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        client = shared_trt_http_client(cfg.trt_daemon_sock(), lane)
        resp = client.post("/chat/completions", json=body, timeout=timeout_s)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
    except Exception as exc:  # noqa: BLE001
        log.debug("trt one-shot call skipped: %s", exc)
        return None
    return parsed if isinstance(parsed, dict) else None
