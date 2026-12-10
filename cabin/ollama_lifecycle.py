"""Ollama lifecycle manager: asynchronous pre-warming on startup and ``keep_alive=0`` unload on exit."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from .config import DEFAULT_OLLAMA_MODEL, Settings

log = logging.getLogger("ollama.lifecycle")


def configured_models(cfg: Settings) -> list[str]:
    """Return deduplicated active Ollama models when ``LLM_PROVIDER=ollama``."""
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


def _resolve_keep_alive(cfg: Settings, default_keep_alive: int | str) -> int | str:
    raw = cfg.get("OLLAMA_KEEP_ALIVE", "").strip()
    if not raw:
        return default_keep_alive
    try:
        return int(raw)
    except ValueError:
        return raw


class OllamaLifecycleManager:
    """Pre-warms active Ollama models at startup and unloads them (``keep_alive=0``) on shutdown."""

    def __init__(
        self,
        cfg: Settings,
        *,
        client: Any = None,
        default_keep_alive: int | str = "5m",
    ) -> None:
        self.cfg = cfg
        self._client = client
        self.keep_alive = _resolve_keep_alive(cfg, default_keep_alive)
        self.models = configured_models(cfg)
        self._warmed: list[str] = []
        self._task: asyncio.Task[dict[str, bool]] | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from ollama import AsyncClient

            self._client = AsyncClient(host=self.cfg.ollama_base_url())
        return self._client

    async def _touch_model(self, client: Any, model: str, keep_alive: int | str) -> None:
        if "embed" in model.lower():
            await client.embed(model=model, input="warmup", keep_alive=keep_alive)
        else:
            await client.generate(model=model, prompt="", keep_alive=keep_alive)

    async def prewarm(self) -> dict[str, bool]:
        """Pre-warm configured models in Ollama memory with ``self.keep_alive``."""
        results: dict[str, bool] = {}
        if not self.models:
            return results
        client = self._get_client()
        for model in self.models:
            try:
                await self._touch_model(client, model, self.keep_alive)
                results[model] = True
                if model not in self._warmed:
                    self._warmed.append(model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("ollama prewarm failed for %s: %s", model, exc)
                results[model] = False
        return results

    async def unload(self) -> dict[str, bool]:
        """Explicitly unload active models via ``keep_alive=0`` so GPU memory is freed."""
        targets = list(dict.fromkeys([*self.models, *self._warmed]))
        results: dict[str, bool] = {}
        if not targets:
            return results
        client = self._get_client()
        for model in targets:
            try:
                await self._touch_model(client, model, 0)
                results[model] = True
            except Exception as exc:  # noqa: BLE001
                log.debug("ollama unload skipped for %s: %s", model, exc)
                results[model] = False
        self._warmed.clear()
        return results

    def start_background(self) -> asyncio.Task[dict[str, bool]] | None:
        """Schedule asynchronous background pre-warming if Ollama is active."""
        if not self.models:
            return None
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.prewarm(), name="ollama-prewarm")
        return self._task

    async def close(self) -> None:
        """Cancel any in-flight warmup and unload models cleanly on shutdown."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                log.debug("ollama prewarm task error on cancel: %s", exc)
        self._task = None
        await self.unload()
