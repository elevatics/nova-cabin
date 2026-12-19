"""Engines served by the daemon: the Edge-LLM runtime wrapper and a scripted stand-in for tests."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

from cabin.trt_broker.protocol import ProtocolError

log = logging.getLogger("nova.trt")

_RUNTIME = "tensorrt_edgellm.server"
_STATUS_CODES = {400: "bad_request", 404: "unknown_model", 413: "bad_request", 429: "overloaded",
                 501: "unsupported", 503: "not_ready"}
_ROLE_ORDER = ("router", "vlm", "main")


DEFAULT_CACHE_MAX_GB = 150.0
DEFAULT_MAIN_MODEL = "centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf"


@dataclass(frozen=True)
class EngineSpec:
    role: str
    model: str
    draft_model: str = ""
    spec_method: str = "dflash"
    max_batch_size: int = 1
    max_input_len: int = 4096
    max_kv_cache_capacity: int = 8192
    ifb: bool = False
    draft_top_k: int | None = None
    verify_tokens: int | None = None
    context_cache: bool = True
    cache_snapshots: int = 0
    preemption: str = "pause"
    cache_max_gb: float = DEFAULT_CACHE_MAX_GB
    enable_thinking: bool = False


class Engine(Protocol):
    role: str
    native_pause: bool
    ready: bool

    def stream_chat(self, body: dict, *, priority: int) -> AsyncIterator[dict]: ...

    def health(self) -> dict: ...

    def stats(self) -> dict: ...

    def load(self) -> None: ...

    async def close(self) -> None: ...


def llm_kwargs(spec: EngineSpec, cache_dir: str) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "cache_dir": cache_dir,
        "max_input_len": spec.max_input_len,
        "max_batch_size": spec.max_batch_size,
        "max_kv_cache_capacity": spec.max_kv_cache_capacity,
        "engine_cache_max_size_gb": spec.cache_max_gb,
    }
    if spec.context_cache:
        cache_cfg: dict[str, Any] = {"enabled": True}
        if spec.role == "main" and spec.cache_snapshots > 0:
            cache_cfg["max_snapshots"] = spec.cache_snapshots
        kw["context_cache_config"] = cache_cfg
    if spec.ifb:
        kw.update(enable_in_flight_batching=True, scheduling_policy="priority",
                  preemption=spec.preemption,
                  # Edge-LLM keeps at least one slot open to ordinary requests, so batch 1 reserves none.
                  priority_reserved_slots=1 if spec.max_batch_size > 1 else 0)
    # dflash needs a separate draft model; mtp drafts with the target's own heads.
    if (spec.spec_method == "dflash" and spec.draft_model) or spec.spec_method == "mtp":
        spec_cfg: dict[str, Any] = {"method": spec.spec_method}
        if spec.draft_model:
            spec_cfg["model"] = spec.draft_model
        if spec.draft_top_k is not None:
            spec_cfg["draft_top_k"] = spec.draft_top_k
        if spec.verify_tokens is not None:
            spec_cfg["verify_tokens"] = spec.verify_tokens
        kw["speculative_config"] = spec_cfg
    return kw


def _optional_int(cfg, key: str) -> int | None:
    raw = cfg.get(key).strip()
    return int(raw) if raw else None


def warn_spec_method_defaulted(cfg) -> None:
    """Warn when an overridden main model silently takes the default speculative method."""
    model = cfg.get("TRT_MAIN_MODEL", "").strip()
    if model and model != DEFAULT_MAIN_MODEL and not cfg.get("TRT_MAIN_SPEC_METHOD", "").strip():
        log.warning(
            "TRT_MAIN_MODEL=%s with TRT_MAIN_SPEC_METHOD unset: the speculative method defaulted to mtp; "
            "set TRT_MAIN_SPEC_METHOD explicitly (mtp, dflash or none)", model)


def specs_from_settings(cfg) -> list[EngineSpec]:
    wanted = {r.strip() for r in cfg.get("TRT_ROLES", "main,vlm,router").split(",") if r.strip()}
    # Edge-LLM prunes the shared engine cache LRU-first above its cap (50 GiB by default), which would evict
    # the smaller bundles while main builds.
    cap = float(cfg.num("TRT_CACHE_MAX_GB", DEFAULT_CACHE_MAX_GB))
    think = cfg.flag("TRT_THINK", False)
    method = cfg.get("TRT_MAIN_SPEC_METHOD", "mtp").strip().lower()
    # An empty setting reads as unset, so the DFlash2 draft default must not leak into mtp or none.
    draft = cfg.get("TRT_MAIN_DRAFT", "RadixArk/Qwen4-35B-A3B-Dflash2") if method == "dflash" else ""
    # The voice loop's stable prefix carries every tool schema, so main needs a longer prompt than the others.
    main_input = int(cfg.num("TRT_MAIN_MAX_INPUT_LEN", 8192))
    main_kv = int(cfg.num("TRT_MAIN_MAX_KV", 12288))
    if main_kv <= main_input:
        raise ValueError(f"TRT_MAIN_MAX_KV={main_kv} must exceed TRT_MAIN_MAX_INPUT_LEN={main_input} "
                         "to leave room for the reply")
    all_specs = {
        "router": EngineSpec("router", cfg.get("TRT_ROUTER_MODEL", "Qwen/Qwen3.5-0.8B"),
                             cache_max_gb=cap, enable_thinking=think),
        "vlm": EngineSpec("vlm", cfg.get("TRT_VLM_MODEL", "google/gemma-4-E4B-it"),
                          cache_max_gb=cap, enable_thinking=think),
        "main": EngineSpec(
            "main", cfg.get("TRT_MAIN_MODEL", DEFAULT_MAIN_MODEL),
            draft_model=draft,
            spec_method=method,
            max_batch_size=int(cfg.num("TRT_MAIN_BATCH", 4)), ifb=True,
            max_input_len=main_input, max_kv_cache_capacity=main_kv,
            draft_top_k=_optional_int(cfg, "TRT_MAIN_DRAFT_TOP_K"),
            verify_tokens=_optional_int(cfg, "TRT_MAIN_VERIFY_TOKENS"),
            preemption=cfg.get("TRT_MAIN_PREEMPTION", "pause"),
            cache_max_gb=cap,
            cache_snapshots=int(cfg.num("TRT_MAIN_CACHE_SNAPSHOTS", 24)),
            enable_thinking=think,
        ),
    }
    return [all_specs[r] for r in _ROLE_ORDER if r in wanted]


def _protocol_error(exc: BaseException) -> ProtocolError:
    status = getattr(exc, "status_code", None)
    return ProtocolError(_STATUS_CODES.get(status, "engine_error"), str(exc) or type(exc).__name__)


def _parse_sse(line: str) -> dict | None:
    """Parsed JSON of one ``data:`` event, ``None`` for ``[DONE]`` or non-data lines."""
    text = line.strip()
    if not text.startswith("data:"):
        return None
    data = text[5:].strip()
    return None if data == "[DONE]" else json.loads(data)


def _plain(value: Any) -> dict | None:
    """Reduce a metrics value (dict or attribute object) to a JSON-safe dict, or ``None``."""
    if value is None:
        return None
    if not isinstance(value, dict):
        value = {k: getattr(value, k) for k in dir(value) if not k.startswith("_") and not callable(getattr(value, k))}
    out: dict[str, Any] = {}
    for k, v in value.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        elif isinstance(v, dict) or (not callable(v) and hasattr(v, "__dict__")):
            nested = _plain(v)
            if nested:
                out[str(k)] = nested
    return out


class EdgeLLMEngine:
    def __init__(self, spec: EngineSpec, *, cache_dir: str) -> None:
        self.spec = spec
        self.role = spec.role
        self.cache_dir = cache_dir
        self.error = ""
        self._llm = None
        self._client = None
        self._serving = None
        self._request_cls = None

    def _native_failure(self) -> str:
        if self._llm is None:
            return ""
        try:
            return str(self._llm.engine_unavailable_reason() or "")
        except Exception:  # noqa: BLE001 - a failing probe must not break health
            return ""

    @property
    def ready(self) -> bool:
        return self._serving is not None and not self._native_failure()

    @property
    def native_pause(self) -> bool:
        if self._llm is None or not self.spec.ifb:
            return False
        return (self._llm.get_engine_status() or {}).get("preemption") == "pause"

    def load(self) -> None:
        try:
            from tensorrt_edgellm.server.api.protocol import ChatCompletionRequest
            from tensorrt_edgellm.server.api.serving_chat import OpenAIServingChat
            from tensorrt_edgellm.server.config import ApiConfig
            from tensorrt_edgellm.server.runtime.engine import LLM
            from tensorrt_edgellm.server.runtime.engine_client import EngineClient

            llm = LLM(self.spec.model, **llm_kwargs(self.spec, self.cache_dir))
            api = ApiConfig(served_model_name=self.role, enable_auto_tool_choice=True, min_request_priority=-1)
            client = EngineClient(llm, api)
            self._llm, self._client = llm, client
            self._request_cls = ChatCompletionRequest
            self._serving = OpenAIServingChat(client, api)
            self.error = ""
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            raise

    async def stream_chat(self, body: dict, *, priority: int) -> AsyncIterator[dict]:
        if self._serving is None:
            raise ProtocolError("not_ready", f"engine {self.role} is not loaded")
        payload = {k: v for k, v in body.items() if not k.startswith("nova_")}
        payload.update(stream=True, priority=priority, stream_options={"include_usage": True})
        payload.setdefault("chat_template_kwargs", {"enable_thinking": self.spec.enable_thinking})
        try:
            request = self._request_cls(**payload)
        except ValueError as e:
            raise ProtocolError("bad_request", str(e)) from None
        gen = self._serving.stream_chat_completion(request)
        try:
            async for line in gen:
                obj = _parse_sse(line)
                if obj is None:
                    continue
                err = obj.get("error")
                if err:
                    status = err.get("code") if isinstance(err, dict) else None
                    message = err.get("message", "") if isinstance(err, dict) else str(err)
                    raise ProtocolError(_STATUS_CODES.get(status, "engine_error"), message)
                yield obj
        except ProtocolError:
            raise
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as e:  # noqa: BLE001 - mapped to a wire error code
            raise _protocol_error(e) from None
        finally:
            await gen.aclose()

    def health(self) -> dict:
        failure = self._native_failure()
        out: dict[str, Any] = {"ready": self._serving is not None and not failure, "model": self.spec.model}
        error = self.error or failure
        if error:
            out["error"] = error
        return out

    def stats(self) -> dict:
        out: dict[str, Any] = {}
        if self._llm is None:
            return out
        for key, getter in (("scheduling", "get_scheduling_metrics"),
                            ("context_cache", "get_context_cache_counters")):
            try:
                value = _plain(getattr(self._llm, getter)())
            except Exception:  # one failing getter must not hide the others
                log.warning("engine %s: %s failed", self.role, getter, exc_info=True)
                continue
            if value:
                out[key] = value
        return out

    async def close(self) -> None:
        client, self._client = self._client, None
        self._serving = self._llm = None
        if client is not None:
            await client.close()


class FakeEngine:
    def __init__(self, role: str = "main", *, tokens: list[str] | None = None, first_delay_s: float = 0.0,
                 delay_s: float = 0.0, tool_calls: list[dict] | None = None, native_pause: bool = False) -> None:
        self.role = role
        self.tokens = ["ok"] if tokens is None else list(tokens)
        self.first_delay_s = first_delay_s
        self.delay_s = delay_s
        self.tool_calls = tool_calls
        self.native_pause = native_pause
        self.ready = True
        self.error = ""
        self.priorities: list[int] = []
        self.started = 0
        self.cancelled = 0

    def _chunk(self, delta: dict, finish: str | None = None) -> dict:
        return {"id": "fake-1", "object": "chat.completion.chunk", "created": 0, "model": self.role,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    async def stream_chat(self, body: dict, *, priority: int) -> AsyncIterator[dict]:
        self.priorities.append(priority)
        self.started += 1
        finished = False
        try:
            await asyncio.sleep(self.first_delay_s)
            for tok in self.tokens:
                await asyncio.sleep(self.delay_s)
                yield self._chunk({"content": tok})
            count = len(self.tokens)
            if self.tool_calls:
                yield self._chunk({"tool_calls": self.tool_calls})
                count += 1
            yield self._chunk({}, "tool_calls" if self.tool_calls else "stop")
            yield {"id": "fake-1", "object": "chat.completion.chunk", "created": 0, "model": self.role,
                   "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": count}}
            finished = True
        finally:
            if not finished:
                self.cancelled += 1

    def health(self) -> dict:
        out: dict[str, Any] = {"ready": self.ready, "model": self.role}
        if self.error:
            out["error"] = self.error
        return out

    def stats(self) -> dict:
        return {"started": self.started, "cancelled": self.cancelled}

    def load(self) -> None:
        return None

    async def close(self) -> None:
        return None
