"""Streaming chat client for every OpenAI-compatible endpoint.

OpenAI, OpenRouter, Gemini (OpenAI compatibility layer), xAI Grok,
Anthropic (OpenAI SDK compatibility) and Groq all speak the same
/chat/completions + tools protocol, so one implementation covers them.

    async for ev in llm.stream(messages, tools):
        ev = ("text", "chunk") | ("tool_calls", [{id, name, arguments}]) | ("usage", {prompt_tokens, completion_tokens, cost?}) | ("done", finish_reason)
"""
from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx

from .guard import bypass_pii_for_endpoint, get_redactor
from .think_filter import ThinkStripper
from .trt_broker.openai_transport import shared_trt_async_http_client

log = logging.getLogger("llm")


class LLMError(RuntimeError):
    pass


class ChatClient:
    def __init__(self, http: httpx.AsyncClient, conf: dict, cfg=None) -> None:
        self.http = http
        # The caller owns ``http`` and its lifetime; the daemon socket needs its own transport, shared per process.
        self._wire = shared_trt_async_http_client(conf["socket"], "voice_rt") if conf["provider"] == "trt_edgellm" else http
        self._sock = conf.get("socket")
        self._cfg = cfg
        self.provider = conf["provider"]
        self.label = conf["label"]
        self.base = conf["base_url"]
        self.key = conf["api_key"]
        self._model = conf["model"]
        self.temperature = conf.get("temperature") or ""
        self.reasoning = conf.get("reasoning_effort") or ""
        self.keep_alive = conf.get("keep_alive")
        self.think = conf.get("think")
        self._bypass_pii = bypass_pii_for_endpoint(self.provider, self.base)
        self.usage_ok = self.provider != "anthropic"

    @property
    def model(self) -> str:
        """The model for the next request: ``LLM_MODEL`` as the settings hold it now, else the one given at start."""
        if self._cfg is not None:
            conf = self._cfg.llm()
            if conf and conf["provider"] == self.provider and conf.get("model"):
                return conf["model"]
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        self._model = value

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        if self.provider == "openrouter":
            h["HTTP-Referer"] = "https://elevatics.ai/cabin-assistant"
            h["X-Title"] = "Cabin Assistant"
        return h

    async def prime(self, messages: list[dict], tools: list[dict] | None = None) -> None:
        """One-token request that makes the provider process ``messages`` + ``tools``; the reply is discarded.

        On the TRT daemon it runs on the background lane, so it never holds up a voice request."""
        wire = shared_trt_async_http_client(self._sock, "bg_bot") if self.provider == "trt_edgellm" else self._wire
        if self.provider == "trt_edgellm":
            from .prompt_prefix import attach_live_context
            messages = attach_live_context([*messages, {"role": "user", "content": "Ready?"}], "Warmup")
        body: dict = {"model": self.model, "messages": messages, "stream": False, "max_tokens": 1}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        r = await wire.post(f"{self.base}/chat/completions", json=body, headers=self._headers(),
                            timeout=httpx.Timeout(60, connect=10))
        if r.status_code >= 400:
            raise LLMError(f"{self.label} {r.status_code}: {r.text[:200]}")

    async def stream(self, messages: list[dict], tools: list[dict] | None = None, *,
                     lane: str | None = None) -> AsyncIterator[tuple]:
        """Stream one completion. ``lane`` picks the TRT daemon lane (``bg_bot`` for background work)."""
        wire = shared_trt_async_http_client(self._sock, lane) if lane and self.provider == "trt_edgellm" else self._wire
        red = get_redactor()
        bypass_pii = self._bypass_pii
        restore_text = None if bypass_pii else red.stream_restorer()
        strip_think = self.provider in ("ollama", "trt_edgellm") and self.think is not True
        think_stripper = ThinkStripper() if strip_think else None
        out_messages = messages if bypass_pii else red.redact_messages(messages)
        body: dict = {"model": self.model, "messages": out_messages, "stream": True}
        if self.usage_ok:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.temperature:
            body["temperature"] = float(self.temperature)
        if self.reasoning:
            body["reasoning_effort"] = self.reasoning
        if self.provider == "ollama":
            if self.keep_alive is not None:
                body["keep_alive"] = self.keep_alive
            if not self.reasoning:
                if self.think is False:
                    body["reasoning_effort"] = "none"
                elif isinstance(self.think, str) and self.think:
                    body["reasoning_effort"] = self.think

        calls: dict[int, dict] = {}
        finish = None
        usage = None
        for attempt in (0, 1):
            async with wire.stream("POST", f"{self.base}/chat/completions", json=body,
                                        headers=self._headers(), timeout=httpx.Timeout(60, connect=10)) as r:
                if r.status_code >= 400:
                    detail = (await r.aread()).decode(errors="ignore")[:400]
                    if (attempt == 0 and r.status_code == 400 and "stream_options" in body
                            and ("stream_options" in detail or "include_usage" in detail)):
                        self.usage_ok = False
                        body.pop("stream_options")
                        continue
                    raise LLMError(f"{self.label} {r.status_code}: {detail}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in chunk:
                        raise LLMError(f"{self.label}: {chunk['error']}")
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices", []):
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            text = delta["content"]
                            if think_stripper is not None:
                                text = think_stripper(text)
                            if text and restore_text is not None:
                                text = restore_text(text)
                            if text:
                                yield ("text", text)
                        for tc in delta.get("tool_calls") or []:
                            i = tc.get("index")
                            if i is None:                 # some providers omit index (one call per chunk)
                                known = [k for k, c in calls.items() if tc.get("id") and c["id"] == tc["id"]]
                                i = known[0] if known else (len(calls) if tc.get("id") or not calls else max(calls))
                            slot = calls.setdefault(i, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
            break
        tail = think_stripper.flush() if think_stripper is not None else ""
        if restore_text is not None:
            tail = (restore_text(tail) if tail else "") + restore_text.flush()
        if tail:
            yield ("text", tail)
        if calls:
            out = []
            for i in sorted(calls):
                c = calls[i]
                if not c["id"]:
                    c["id"] = f"call_{i}"
                if not bypass_pii:
                    c["arguments"] = red.restore_arguments(c["arguments"])
                out.append(c)
            yield ("tool_calls", out)
        if usage:
            yield ("usage", usage)
        yield ("done", finish or ("tool_calls" if calls else "stop"))
