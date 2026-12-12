"""Ollama lifecycle manager: tiered startup pre-warming, UI status, and ``keep_alive=0`` unload on exit."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import httpx

from .config import DEFAULT_OLLAMA_MODEL, Settings

log = logging.getLogger("ollama.lifecycle")


def configured_models(cfg: Settings) -> list[str]:
    """Return deduplicated foreground-tier Ollama models to pre-warm when ``LLM_PROVIDER=ollama``."""
    if cfg.get("LLM_PROVIDER", "").strip().lower() != "ollama":
        return []
    cands = [
        cfg.get("LLM_MODEL") or cfg.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
        cfg.get("VISION_MODEL") or cfg.get("OLLAMA_VLM_MODEL"),
        cfg.get("DECISION_MODEL") or cfg.get("OLLAMA_DECISION_MODEL"),
        cfg.get("EMBEDDING_MODEL") or cfg.get("OLLAMA_EMBED_MODEL"),
    ]
    if cfg.flag("DSPY_ROUTER_ENABLED", False):
        cands.append(cfg.get("OLLAMA_ROUTER_MODEL", "bonsai-2:latest"))
    if cfg.flag("DSPY_FIREWALL_ENABLED", False):
        cands.append(cfg.get("OLLAMA_FIREWALL_MODEL", "gemma4:e4b"))

    seen: set[str] = set()
    out: list[str] = []
    for raw in cands:
        name = str(raw or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def background_models(cfg: Settings) -> list[str]:
    """Return on-demand background-tier models (Coordinator/Subagent/Research) not in foreground."""
    if cfg.get("LLM_PROVIDER", "").strip().lower() != "ollama":
        return []
    if cfg.get("AGENT_HARNESS", "legacy").strip().lower() != "deep":
        return []
    fg = set(configured_models(cfg))
    from .agents.lc.models import _OLLAMA_COORDINATOR_MODEL, _OLLAMA_SUBAGENT_MODEL

    cands = [
        cfg.get("DEEP_COORDINATOR_MODEL") or _OLLAMA_COORDINATOR_MODEL,
        cfg.get("DEEP_SUBAGENT_MODEL") or _OLLAMA_SUBAGENT_MODEL,
        cfg.get("DEEP_RESEARCH_MODEL") or _OLLAMA_COORDINATOR_MODEL,
    ]
    seen: set[str] = set(fg)
    out: list[str] = []
    for raw in cands:
        name = str(raw or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _resolve_keep_alive(cfg: Settings, default_keep_alive: int | str) -> int | str:
    raw = cfg.get("OLLAMA_KEEP_ALIVE", "").strip()
    if not raw:
        return default_keep_alive
    try:
        return int(raw)
    except ValueError:
        return raw


class OllamaLifecycleManager:
    """Pre-warms foreground Ollama models on startup and unloads all tiers (``keep_alive=0``) on shutdown."""

    def __init__(
        self,
        cfg: Settings,
        *,
        client: Any = None,
        http_client: httpx.AsyncClient | None = None,
        default_keep_alive: int | str = "5m",
        on_status: Callable[[dict[str, Any]], None] | None = None,
        unload_timeout_s: float | None = None,
    ) -> None:
        self.cfg = cfg
        self._client = client
        self._injected_client = client is not None
        self._http_client = http_client
        self.keep_alive = _resolve_keep_alive(cfg, default_keep_alive)
        self._decision_model = (cfg.get("DECISION_MODEL") or cfg.get("OLLAMA_DECISION_MODEL") or "").strip()
        self.models = configured_models(cfg)
        self.background = background_models(cfg)
        self._on_status = on_status
        cfg_unload = cfg.num("OLLAMA_UNLOAD_TIMEOUT_S", 8.0) if hasattr(cfg, "num") else 8.0
        self.unload_timeout_s = max(1.0, float(unload_timeout_s if unload_timeout_s is not None else cfg_unload))
        self.shutdown_timeout_s = max(12.0, self.unload_timeout_s + 4.0)
        self._warmed: list[str] = []
        self._task: asyncio.Task[dict[str, bool]] | None = None
        self._model_states: dict[str, str] = {m: "pending" for m in self.models}
        self._state: str = "ready" if not self.models else "idle"
        self._current: str = ""

    def status_snapshot(self) -> dict[str, Any]:
        ready = sum(1 for st in self._model_states.values() if st == "ready")
        return {
            "state": self._state,
            "ready": ready,
            "total": len(self.models),
            "current": self._current,
            "models": dict(self._model_states),
            "background": list(self.background),
        }

    def _emit_status(self) -> None:
        if self._on_status is None:
            return
        try:
            self._on_status(self.status_snapshot())
        except Exception:
            log.debug("ollama status callback failed", exc_info=True)

    def _get_client(self) -> Any:
        if self._client is None:
            from ollama import AsyncClient

            self._client = AsyncClient(host=self.cfg.ollama_base_url())
        return self._client

    def _is_decision_model(self, model: str) -> bool:
        low = model.strip().lower()
        return bool(
            (self._decision_model and model == self._decision_model)
            or low == "d3"
            or low.startswith(("d3:", "d3-", "jev"))
        )

    async def _post_ollama(self, path: str, payload: dict[str, Any]) -> None:
        base = self.cfg.ollama_base_url() if hasattr(self.cfg, "ollama_base_url") else "http://127.0.0.1:11434"
        url = f"{base.rstrip('/')}{path}"
        if self._http_client is not None:
            r = await self._http_client.post(url, json=payload, timeout=30.0)
            r.raise_for_status()
            return
        async with httpx.AsyncClient(timeout=30.0) as hc:
            r = await hc.post(url, json=payload)
            r.raise_for_status()

    async def _touch_model(self, client: Any, model: str, keep_alive: int | str) -> None:
        if "embed" in model.lower():
            if self._http_client is not None:
                await self._post_ollama(
                    "/api/embed",
                    {"model": model, "input": "warmup" if keep_alive != 0 else "", "keep_alive": keep_alive},
                )
            else:
                await client.embed(model=model, input="warmup", keep_alive=keep_alive)
            return
        if self._is_decision_model(model) and (self._http_client is not None or not self._injected_client):
            if keep_alive != 0:
                await self._post_ollama(
                    "/v1/systemone",
                    {
                        "model": model,
                        "state": "warmup",
                        "questions": {"ready": {"type": "noul", "instructions": "Is the model warmed up?"}},
                    },
                )
            else:
                with suppress(httpx.HTTPStatusError):
                    await self._post_ollama("/api/generate", {"model": model, "keep_alive": 0})
            return
        if self._http_client is not None:
            await self._post_ollama("/api/generate", {"model": model, "prompt": "", "keep_alive": keep_alive})
            return
        await client.generate(model=model, prompt="", keep_alive=keep_alive)

    async def prewarm(self) -> dict[str, bool]:
        """Pre-warm foreground models in Ollama memory with ``self.keep_alive``."""
        results: dict[str, bool] = {}
        if not self.models:
            self._state = "ready"
            self._emit_status()
            return results
        self._state = "warming"
        self._model_states = {m: "pending" for m in self.models}
        self._emit_status()
        client = self._get_client()
        for model in self.models:
            self._current = model
            self._model_states[model] = "warming"
            self._emit_status()
            try:
                await self._touch_model(client, model, self.keep_alive)
                results[model] = True
                self._model_states[model] = "ready"
                if model not in self._warmed:
                    self._warmed.append(model)
            except asyncio.CancelledError:
                self._current = ""
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("ollama prewarm failed for %s: %s", model, exc)
                results[model] = False
                self._model_states[model] = "failed"
            self._emit_status()
        self._current = ""
        self._state = "ready" if all(results.values()) else "degraded"
        self._emit_status()
        return results

    async def unload(self) -> dict[str, bool]:
        """Explicitly unload foreground & background models via ``keep_alive=0`` so unified memory is freed."""
        targets = list(dict.fromkeys([*self.models, *self.background, *self._warmed]))
        if not targets:
            return {}
        self._state = "unloading"
        self._current = ""
        self._emit_status()
        client = self._get_client()

        async def _unload_one(model: str) -> tuple[str, bool]:
            try:
                await asyncio.wait_for(self._touch_model(client, model, 0), timeout=self.unload_timeout_s)
                return model, True
            except Exception as exc:  # noqa: BLE001
                log.debug("ollama unload skipped for %s: %s", model, exc)
                return model, False

        pairs = await asyncio.gather(*(_unload_one(m) for m in targets))
        self._warmed.clear()
        self._model_states = {m: "pending" for m in self.models}
        self._state = "idle"
        self._emit_status()
        return dict(pairs)

    def start_background(self) -> asyncio.Task[dict[str, bool]] | None:
        """Schedule asynchronous background pre-warming if Ollama is active."""
        if not self.models:
            return None
        if self._task is None or self._task.done():
            self._state = "warming"
            self._emit_status()
            self._task = asyncio.create_task(self.prewarm(), name="ollama-prewarm")
        return self._task

    async def close(self) -> None:
        """Cancel any in-flight warmup and unload models cleanly on shutdown."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._task
        self._task = None
        await self.unload()
