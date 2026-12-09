"""In-process event bus and the shared TypeSafe client / locale, installed first so later plugins can use them."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import httpx

from .locale import locale_for
from .telemetry import otel
from .typesafe import TypeSafe

log = logging.getLogger("events")

QUEUE_MAX = 64


@dataclass(frozen=True)
class Event:
    kind: str
    data: dict
    at: float
    ctx: object | None = None          # the emitter's OpenTelemetry context while tracing is on, else None


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[str, asyncio.Queue, asyncio.AbstractEventLoop | None]] = []
        self._last: dict[str, Event] = {}

    def subscribe(self, prefix: str) -> asyncio.Queue:
        """A bounded queue of events whose kind starts with ``prefix``. Call it on the engine loop: the queue is
        bound to the running loop, and publishes from other threads are handed to that loop."""
        q: asyncio.Queue = asyncio.Queue(QUEUE_MAX)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        self._subs.append((prefix, q, loop))
        return q

    def last(self, kind: str) -> Event | None:
        return self._last.get(kind)

    def publish(self, kind: str, data: dict) -> None:
        ev = Event(kind, dict(data), time.time(), _trace_context())
        self._last[kind] = ev
        for prefix, q, loop in list(self._subs):
            if not kind.startswith(prefix):
                continue
            if loop is not None and loop.is_running() and not _on_loop(loop):
                loop.call_soon_threadsafe(_put, q, ev)
            else:
                _put(q, ev)


def _trace_context():
    if not otel.active():
        return None
    from opentelemetry import context
    return context.get_current()


def _on_loop(loop: asyncio.AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() is loop
    except RuntimeError:
        return False


def _put(q: asyncio.Queue, ev: Event) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(ev)
    except asyncio.QueueFull:
        log.debug("event dropped")


def install(engine) -> None:
    engine.events = EventBus()
    from .orchestra import Supervisor
    engine.supervisor = Supervisor(engine.events)
    cfg = engine.cfg
    timeout_s = cfg.num("TYPESAFE_TIMEOUT_S", 4.0)
    http = httpx.AsyncClient(timeout=timeout_s)
    dec_model = (cfg.get("OLLAMA_DECISION_MODEL") or "").strip()
    use_ollama = bool(dec_model) or cfg.get("LLM_PROVIDER", "").strip().lower() == "ollama"
    ollama_base = cfg.ollama_base_url() if use_ollama and hasattr(cfg, "ollama_base_url") else None
    engine.typesafe = TypeSafe(
        http,
        cfg.get("TYPESAFE_API_KEY") or None,
        model=(cfg.get("TYPESAFE_MODEL") or "jev-latest").strip(),
        timeout_s=timeout_s,
        openrouter_key=cfg.get("OPENROUTER_API_KEY") or None,
        fallback_model=(cfg.get("TYPESAFE_FALLBACK_MODEL") or "perplexity/pplx-decider-v1.3:free").strip(),
        ollama_base_url=ollama_base,
        ollama_model=(dec_model or "d3:4b") if use_ollama else None,
    )
    engine.locale = locale_for(cfg, getattr(engine, "vehicle", None))
    closers = getattr(engine, "closers", None)
    if closers is not None:
        closers.append(http.aclose)
    original = engine.emit

    def emit(key, value):
        original(key, value)
        if key == "gps" and isinstance(value, dict):
            engine.locale = locale_for(cfg, value)

    engine.emit = emit
