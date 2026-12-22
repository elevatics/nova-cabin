"""Chat model factory: one client per research role (ChatOpenRouter, else OpenAI-compatible)."""
from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from ...config import Settings
from ...guard import bypass_pii_for_endpoint, get_redactor, pii_enabled

Role = Literal[
    "planner",
    "worker",
    "writer",
    "verifier",
    "vision",
    "decision",
    "fallback",
    "coordinator",
    "subagent",
    "research",
]


def refusal_middleware():
    """Middleware that turns a model refusal block into ``ModelRefusalError``."""
    from langchain.agents.middleware import ModelRefusalMiddleware

    return ModelRefusalMiddleware()


def _redact_messages(messages: list) -> list:
    red = get_redactor()
    if not red.enabled:
        return messages
    out = []
    for m in messages:
        update: dict = {}
        if isinstance(m.content, str):
            update["content"] = red.redact(m.content)
        elif isinstance(m.content, list):
            update["content"] = red.redact_obj(m.content)
        calls = getattr(m, "tool_calls", None)
        if calls:
            update["tool_calls"] = [{**c, "args": red.redact_obj(c.get("args"))} for c in calls]
        out.append(m.model_copy(update=update) if update else m)
    return out


def _restore_generation(gen, red, restore_text=None) -> None:
    msg = gen.message
    if isinstance(msg.content, str):
        msg.content = (restore_text or red.restore)(msg.content)
    elif isinstance(msg.content, list):
        msg.content = red.restore_obj(msg.content)
    gen.text = msg.content if isinstance(msg.content, str) else red.restore(gen.text)
    for c in getattr(msg, "tool_calls", None) or []:
        c["args"] = red.restore_obj(c.get("args"))


def redacting(cls):
    """``cls`` (a chat model class) with every outgoing message redacted and every reply restored."""
    class Redacting(cls):
        def _generate(self, messages, *args, **kwargs):
            result = super()._generate(_redact_messages(messages), *args, **kwargs)
            red = get_redactor()
            if red.enabled:
                for g in result.generations:
                    _restore_generation(g, red)
            return result

        async def _agenerate(self, messages, *args, **kwargs):
            result = await super()._agenerate(_redact_messages(messages), *args, **kwargs)
            red = get_redactor()
            if red.enabled:
                for g in result.generations:
                    _restore_generation(g, red)
            return result

        def _stream(self, messages, *args, **kwargs):
            red = get_redactor()
            rs = red.stream_restorer()
            for chunk in super()._stream(_redact_messages(messages), *args, **kwargs):
                if red.enabled:
                    _restore_generation(chunk, red, rs)
                yield chunk
            if red.enabled and (tail := rs.flush()):
                yield ChatGenerationChunk(message=AIMessageChunk(content=tail))

        async def _astream(self, messages, *args, **kwargs):
            red = get_redactor()
            rs = red.stream_restorer()
            async for chunk in super()._astream(_redact_messages(messages), *args, **kwargs):
                if red.enabled:
                    _restore_generation(chunk, red, rs)
                yield chunk
            if red.enabled and (tail := rs.flush()):
                yield ChatGenerationChunk(message=AIMessageChunk(content=tail))

    Redacting.__name__ = Redacting.__qualname__ = cls.__name__
    return Redacting


_TRT_LANES = {"writer": "bg_bot", "verifier": "bg_bot", "research": "bg_bot", "subagent": "bg_bot", "worker": "bg_bot", "vision": "omni_interactive"}
_TRT_ROLE_MODELS = {"vision": "vlm", "decision": "router"}


def lane_for_role(role: str) -> str:
    """The scheduler lane a role's requests run on."""
    return _TRT_LANES.get(role, "voice_rt")


def trt_model_for_role(cfg: Settings, role: str) -> str:
    """The daemon engine that serves ``role``."""
    return _TRT_ROLE_MODELS.get(role) or cfg.get("TRT_MODEL") or "main"


def _trt_temperature(conf: dict) -> float:
    """Greedy unless ``LLM_TEMPERATURE`` is set, so requests share decode steps with greedy voice turns."""
    return float(conf["temperature"]) if conf.get("temperature") else 0.0


def _trt_chat_model(cfg: Settings, conf: dict, role: Role, *, background: bool = False):
    from langchain_openai import ChatOpenAI

    from ...trt_broker.openai_transport import (
        BASE_URL,
        shared_trt_async_http_client,
        shared_trt_http_client,
    )

    lane = "bg_bot" if background else lane_for_role(role)
    return ChatOpenAI(base_url=BASE_URL, api_key="local", model=trt_model_for_role(cfg, role),
                      http_client=shared_trt_http_client(conf["socket"], lane),
                      http_async_client=shared_trt_async_http_client(conf["socket"], lane),
                      temperature=_trt_temperature(conf),
                      timeout=cfg.num("RESEARCH_SYNTH_TIMEOUT_S", 90) if lane == "bg_bot" else 30,
                      max_retries=0)


_DEEP_ROLES = frozenset({"coordinator", "subagent", "research"})
_OLLAMA_DEEP_ROLES = frozenset({"coordinator", "research", "writer", "verifier", "planner"})
# Empirical Thor E4 ensemble defaults (eval_thor_ensemble.py):
# Talker=qwen4:latest | Coordinator=inkling-2-mini:latest | Subagent=qwen3.8:latest
_OLLAMA_COORDINATOR_MODEL = "inkling-2-mini:latest"
_OLLAMA_SUBAGENT_MODEL = "qwen3.8:latest"
_OLLAMA_DEEP_MODEL = _OLLAMA_COORDINATOR_MODEL
_OLLAMA_FAST_MODEL = "gemma4:e4b"
_OLLAMA_DECISION_MODEL = "d3:4b"
_OLLAMA_EMBED_MODEL = "embeddinggemma-2:latest"


def _default_ollama_model_for_role(role: Role) -> str:
    if role in ("coordinator", "research", "writer", "verifier", "planner"):
        return _OLLAMA_COORDINATOR_MODEL
    if role == "subagent":
        return _OLLAMA_SUBAGENT_MODEL
    if role == "decision":
        return _OLLAMA_DECISION_MODEL
    return _OLLAMA_FAST_MODEL


def _ollama_chat_model(cfg: Settings, conf: dict, role: Role, model: str, override: str):
    native_base = conf.get("ollama_base_url") or cfg.ollama_base_url()
    bypass_pii = bypass_pii_for_endpoint("ollama", native_base)
    is_deep = role in _OLLAMA_DEEP_ROLES
    if not override and role != "fallback":
        model = _default_ollama_model_for_role(role)
    think = cfg.ollama_think("DEEP_THINK", default=True) if is_deep else cfg.ollama_think("OLLAMA_THINK", default=False)
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        ChatOllama = None
    if ChatOllama is not None:
        fields = getattr(ChatOllama, "model_fields", {})
        kwargs: dict = {"model": model, "base_url": native_base}
        if "keep_alive" in fields:
            kwargs["keep_alive"] = conf.get("keep_alive", -1)
        if "reasoning" in fields:
            kwargs["reasoning"] = think
        elif "think" in fields:
            kwargs["think"] = think
        if conf.get("temperature"):
            kwargs["temperature"] = float(conf["temperature"])
        num_ctx = int(cfg.num("OLLAMA_NUM_CTX", 0))
        if num_ctx > 0 and "num_ctx" in fields:
            kwargs["num_ctx"] = num_ctx
        cls = ChatOllama if bypass_pii else redacting(ChatOllama)
        return cls(**kwargs)
    from langchain_openai import ChatOpenAI

    kwargs = {}
    if think is False:
        kwargs["reasoning_effort"] = "none"
    elif isinstance(think, str) and think:
        kwargs["reasoning_effort"] = think
    if conf.get("temperature"):
        kwargs["temperature"] = float(conf["temperature"])
    cls = ChatOpenAI if bypass_pii else redacting(ChatOpenAI)
    return cls(base_url=conf["base_url"], api_key=conf["api_key"], model=model, timeout=30, max_retries=0, **kwargs)


def embeddings_model(cfg: Settings):
    """Local ``OllamaEmbeddings`` for ``embeddinggemma-2:latest`` when Ollama or ``OLLAMA_EMBED_MODEL`` is set."""
    conf = cfg.llm()
    embed_model = cfg.get("OLLAMA_EMBED_MODEL").strip()
    if not embed_model and (conf is None or conf.get("provider") != "ollama"):
        return None
    from langchain_ollama import OllamaEmbeddings

    fields = getattr(OllamaEmbeddings, "model_fields", {})
    kwargs: dict = {
        "model": embed_model or _OLLAMA_EMBED_MODEL,
        "base_url": cfg.ollama_base_url(),
    }
    if "keep_alive" in fields:
        ka = cfg.ollama_keep_alive()
        if isinstance(ka, str):
            raw_ka = ka.strip().lower()
            if raw_ka.endswith("m") and raw_ka[:-1].isdigit():
                ka = int(raw_ka[:-1]) * 60
            elif raw_ka.endswith("h") and raw_ka[:-1].isdigit():
                ka = int(raw_ka[:-1]) * 3600
            elif raw_ka.endswith("s") and raw_ka[:-1].isdigit():
                ka = int(raw_ka[:-1])
            else:
                ka = -1
        kwargs["keep_alive"] = ka
    return OllamaEmbeddings(**kwargs)


def chat_model(cfg: Settings, role: Role, *, background: bool = False):
    """The model for ``role``, or None when no provider is configured (or no fallback model is set)."""
    conf = cfg.llm()
    if conf is None:
        return None
    pii_enabled(cfg)
    prefix = "DEEP" if role in _DEEP_ROLES else "RESEARCH"
    override = cfg.get(f"{prefix}_{role.upper()}_MODEL")
    if not override and role == "vision":
        override = cfg.get("OLLAMA_VLM_MODEL")
    if not override and role == "decision":
        override = cfg.get("DECISION_MODEL") or cfg.get("OLLAMA_DECISION_MODEL")
    if not override and role == "fallback":
        override = cfg.get("DEEP_FALLBACK_MODEL")
    if role == "fallback" and not override:
        return None
    if role == "verifier" and not override:
        override = cfg.get("RESEARCH_WRITER_MODEL") or cfg.get("DEEP_RESEARCH_MODEL")
    if role in ("writer", "planner") and not override:
        override = cfg.get("DEEP_RESEARCH_MODEL")
    model = override or conf["model"]
    if conf.get("provider") == "ollama":
        return _ollama_chat_model(cfg, conf, role, model, override)
    if role in _DEEP_ROLES:
        effort = cfg.get("DEEP_REASONING_EFFORT", "")
        effort = "" if str(effort).strip().lower() in ("off", "") else effort
    else:
        effort = cfg.get("RESEARCH_REASONING_EFFORT") or conf.get("reasoning_effort") or None
    if conf.get("provider") == "trt_edgellm":
        return _trt_chat_model(cfg, conf, role, background=background)
    sort_mode = (cfg.get("OPENROUTER_PROVIDER_SORT", "latency") or "").strip().lower()
    if conf.get("provider") == "openrouter":
        try:
            from langchain_openrouter import ChatOpenRouter
        except ImportError:
            ChatOpenRouter = None
        if ChatOpenRouter is not None:
            kwargs: dict = {"reasoning": {"effort": effort}} if effort else {}
            if sort_mode and sort_mode not in ("off", "none"):
                kwargs["openrouter_provider"] = {"sort": sort_mode}
            if conf.get("fallbacks"):
                kwargs["model_kwargs"] = {"models": [model, *[m for m in conf["fallbacks"] if m != model]]}
            return redacting(ChatOpenRouter)(model=model, api_key=conf["api_key"], base_url=conf["base_url"],
                                  timeout=30_000, max_retries=0, **kwargs)
    from langchain_openai import ChatOpenAI

    kwargs = {"reasoning_effort": effort} if effort else {}
    extra_body: dict = {}
    if conf.get("provider") == "openrouter" and conf.get("fallbacks"):
        extra_body["models"] = [model, *[m for m in conf["fallbacks"] if m != model]]
    if conf.get("provider") == "openrouter" and sort_mode and sort_mode not in ("off", "none"):
        extra_body["provider"] = {"sort": sort_mode}
    if extra_body:
        kwargs["extra_body"] = extra_body
    return redacting(ChatOpenAI)(base_url=conf["base_url"], api_key=conf["api_key"], model=model,
                      timeout=30, max_retries=0, **kwargs)
