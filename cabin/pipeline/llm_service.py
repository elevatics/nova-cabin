"""The cabin LLM step as a Pipecat service.

    make_llm_service(Settings) -> an OpenAI-compatible ``LLMService`` (OpenRouter, OpenAI or a compatible
    base URL, Groq, xAI, Gemini and Claude through their OpenAI-compatible endpoints) with the behaviours the
    stock services lack:

* the system message is rebuilt from a callable on every inference (time, GPS, battery, plugin lines); with a
  ``live`` callable the system message is static and that state rides on the newest user message instead;
* a provider that rejects ``stream_options`` gets one retry without it and is remembered;
* the end of each model round says whether the round called tools (``had_tool_calls``) and whether it was the
  last one the cap allows (``last_round``), so a stage downstream knows the turn's end without watching the tool
  frames;
* the start of each round says whether a tool had already run this turn (``after_tools``, from ``tools_ran``),
  read when the round begins, before its own calls can run;
* a round cap: from the ``tool_cap``-th inference of a turn on, no tools are offered (``inference_count`` is
  reset by the turn);
* a turn deadline (``deadline``, a monotonic time): a round that is still streaming when it passes ends there, and
  a round that would start after it gets an empty stream and no provider call; ``deadline_hit`` says so, and any
  tool call the cut round had begun is dropped;
* usage is requested only from providers that accept ``stream_options`` (Claude's endpoint does not, so its
  rounds record no token counts, as on the engine loop);
* streamed tool-call chunks that lack ``index`` or ``id``, or carry several calls in one chunk, are
  rewritten into the one-call-per-chunk, indexed form Pipecat's parser reads.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import time
from collections.abc import AsyncIterator, Callable

import httpx
from openai import AsyncOpenAI, BadRequestError
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openrouter.llm import OpenRouterLLMService

from ..config import Settings
from ..guard import bypass_pii_for_endpoint, get_redactor, pii_enabled
from ..prompt_prefix import attach_live_context, canonical_tool_turns, hint_note, seal_live_context
from ..think_filter import ThinkStripper
from ..reply_filter import ReplyFilter
from ..trt_broker.openai_transport import BASE_URL as TRT_BASE_URL
from ..trt_broker.openai_transport import shared_trt_async_http_client

log = logging.getLogger("pipeline.llm")

SystemFactory = Callable[[], dict]
LiveFactory = Callable[[], str]
ErrorHook = Callable[[BaseException], None]

CONNECT_TIMEOUT_S = 10.0
READ_TIMEOUT_S = 60.0


def rejects_stream_options(error: BaseException) -> bool:
    text = str(error)
    return getattr(error, "status_code", None) == 400 and ("stream_options" in text or "include_usage" in text)


_VERSION_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{4})$")


def _base_model(name: str) -> str:
    return _VERSION_SUFFIX.sub("", name.split(":")[0].strip().lower())


def same_model(asked: str, served: str) -> bool:
    """Whether ``served`` is the model ``asked`` for: equal after dropping a ``:variant`` and a trailing date or
    version suffix (``-2026-10-17``, ``-20261017``, ``-1017``). Sibling models (``gpt-4o`` and ``gpt-4o-mini``)
    differ."""
    return _base_model(asked) == _base_model(served)


class _CallIndex:
    """Which call a tool-call fragment belongs to, for providers that leave out ``index``."""

    def __init__(self) -> None:
        self.by_id: dict[str, int] = {}
        self.ids: dict[int, str] = {}
        self.count = 0
        self.last = -1

    def resolve(self, index: int | None, call_id: str | None) -> int:
        if index is None:
            if call_id and call_id in self.by_id:
                index = self.by_id[call_id]
            elif call_id or self.count == 0:
                index = self.count
            else:
                index = self.last                           # a continuation joins the call in progress
        if call_id:
            self.by_id.setdefault(call_id, index)
            self.ids.setdefault(index, call_id)
        if index >= self.count:
            self.count = index + 1
        self.last = index
        return index


def normalise_tool_calls(chunk, state: _CallIndex) -> list:
    """One chunk in, one or more chunks out, each with at most one indexed, identified tool call."""
    choices = getattr(chunk, "choices", None) or []
    if not choices or not getattr(choices[0], "delta", None):
        return [chunk]
    calls = getattr(choices[0].delta, "tool_calls", None)
    if not calls:
        return [chunk]
    out = []
    for call in calls:
        i = state.resolve(getattr(call, "index", None), getattr(call, "id", None))
        call.index = i
        fn = getattr(call, "function", None)
        if fn is not None and getattr(fn, "name", None) and not getattr(call, "id", None):
            # Pipecat takes the id from the fragment that carries the name, so a name fragment must have one
            call.id = state.ids.setdefault(i, f"call_{i}")
        piece = chunk.model_copy(deep=False) if len(calls) > 1 else chunk
        if piece is not chunk:
            piece.choices = [choices[0].model_copy(deep=False), *choices[1:]]
            piece.choices[0].delta = choices[0].delta.model_copy(deep=False)
        piece.choices[0].delta.tool_calls = [call]
        out.append(piece)
    return out


class _NormalisedStream:
    """The provider's chunk stream with tool calls normalised; closes the provider stream with it."""

    def __init__(self, stream, deadline: float | None = None, on_deadline: Callable[[], None] | None = None,
                 on_model: Callable[[str], None] | None = None) -> None:
        self._stream = stream
        self._deadline = deadline
        self._on_deadline = on_deadline
        self._on_model = on_model

    def __aiter__(self) -> AsyncIterator:
        return self._iter()

    async def _iter(self):
        state = _CallIndex()
        if self._stream is None:
            return
        it = self._stream.__aiter__()
        while True:
            try:
                if self._deadline is None:
                    chunk = await it.__anext__()
                else:
                    chunk = await asyncio.wait_for(it.__anext__(), max(0.0, self._deadline - time.monotonic()))
            except StopAsyncIteration:
                return
            except TimeoutError:
                if self._deadline is None or time.monotonic() < self._deadline:
                    raise
                if self._on_deadline is not None:
                    self._on_deadline()
                return
            served = getattr(chunk, "model", None)
            if served and self._on_model is not None:
                self._on_model(served)
            for piece in normalise_tool_calls(chunk, state):
                yield piece

    async def close(self) -> None:
        closer = getattr(self._stream, "close", None) or getattr(self._stream, "aclose", None)
        if closer is not None:
            await closer()


class CabinLLMMixin:
    """Cabin behaviour for any Pipecat OpenAI-compatible service class it is mixed into."""

    def __init__(self, *args, system: SystemFactory | None = None, on_error: ErrorHook | None = None,
                 send_usage: bool = True, health_bus=None, model_source: Callable[[], str | None] | None = None,
                 bypass_pii: bool = False, strip_think: bool = False, live: LiveFactory | None = None,
                 **kwargs) -> None:
        self._system_factory = system
        self._live_factory = live
        self.hint_source: Callable[[], str] | None = None      # the turn's current hint (static prefix only)
        self.rounds_source: Callable[[], list] | None = None   # the turn's tool-call ids per round (static prefix only)
        self._sealed_hint: str | None = None
        self._model_source = model_source
        self.on_error = on_error
        self.health_bus = health_bus  # bus that gets ``runtime.health`` when another model answers
        self._served_reported = False
        self.send_usage = send_usage
        self._bypass_pii = bypass_pii
        self._strip_think = strip_think
        self.usage_cost = 0.0
        self.inference_count = 0
        self.tool_cap: int | None = None
        self.deadline: float | None = None
        self.deadline_hit = False
        self.tools_ran: Callable[[], bool] | None = None
        self._round_called = False
        self._replies = ReplyFilter()
        self._restore_text = None
        self._think_stripper = None
        super().__init__(*args, **kwargs)

    def create_client(self, *args, **kwargs):
        client = super().create_client(*args, **kwargs)
        return client.with_options(timeout=httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S), max_retries=0)

    def build_chat_completion_params(self, params_from_context) -> dict:
        model = self._model_source() if self._model_source is not None else None
        if model and getattr(self._settings, "model", None) != model:
            self._settings.model = model
            self._sync_model_name_to_metrics()
        params = super().build_chat_completion_params(params_from_context)
        if not self.send_usage:
            params.pop("stream_options", None)
        if self.tool_cap is not None and self.inference_count >= self.tool_cap:
            params.pop("tools", None)
            params.pop("tool_choice", None)
        if self._system_factory is not None:
            messages = list(params.get("messages") or [])
            system = self._system_factory()
            if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                messages[0] = system
            else:
                messages.insert(0, system)
            params["messages"] = messages
        if self._live_factory is not None and params.get("messages"):
            hint = self.hint_source() if self.hint_source is not None else ""
            params["messages"] = [*attach_live_context(canonical_tool_turns(params["messages"]), self._live_factory()),
                                  *hint_note(hint, self._sealed_hint if self.hint_source is not None else hint)]
        if params.get("messages") and not self._bypass_pii:
            params["messages"] = get_redactor().redact_messages(list(params["messages"]))
        return params

    def _note_served(self, served: str) -> None:
        """A chunk names the model that answered; say so once per response when it is not the one asked for."""
        if self._served_reported:
            return
        asked = getattr(self._settings, "model", None)
        if not isinstance(asked, str) or not asked or same_model(asked, served):
            return
        self._served_reported = True
        log.warning("model %s answered instead of %s", served, asked)
        if self.health_bus is not None:
            self.health_bus.publish("runtime.health", {"child": "llm", "state": "degraded", "restarts": 0,
                                                   "error": "", "served": served})
        from ..telemetry import genai
        genai.set_response_model(served)

    def _hit_deadline(self) -> None:
        self.deadline_hit = True

    async def run_function_calls(self, function_calls):
        if self.deadline_hit:
            return                                                   # a call the cut round had only begun
        if function_calls:
            self._round_called = True
            if not self._bypass_pii:
                red = get_redactor()
                function_calls = [dataclasses.replace(c, arguments=red.restore_obj(c.arguments)) for c in function_calls]
        await super().run_function_calls(function_calls)

    async def push_frame(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if isinstance(frame, LLMFullResponseStartFrame):
            self._round_called = False
            self._replies = ReplyFilter()
            frame.after_tools = bool(self.tools_ran()) if self.tools_ran is not None else False
            self._think_stripper = ThinkStripper() if self._strip_think else None
            self._restore_text = None if self._bypass_pii else get_redactor().stream_restorer()
        elif isinstance(frame, LLMTextFrame):
            text = frame.text
            if self._strip_think:
                if self._think_stripper is None:
                    self._think_stripper = ThinkStripper()
                text = self._think_stripper(text)
                if not text:
                    return
            if not self._bypass_pii:
                if self._restore_text is None:
                    self._restore_text = get_redactor().stream_restorer()
                text = self._restore_text(text)
                if not text:
                    return
            frame.text = self._replies.feed(text)
            if not frame.text:
                return
        elif isinstance(frame, LLMFullResponseEndFrame):
            tail = self._think_stripper.flush() if self._think_stripper is not None else ""
            self._think_stripper = None
            if not self._bypass_pii:
                if self._restore_text is not None:
                    tail = (self._restore_text(tail) if tail else "") + self._restore_text.flush()
                self._restore_text = None
            tail = self._replies.feed(tail) + self._replies.finish(self._round_called)
            if tail:
                await super().push_frame(LLMTextFrame(text=tail), direction)
            frame.had_tool_calls = self._round_called
            frame.last_round = self.tool_cap is not None and self.inference_count >= self.tool_cap
        await super().push_frame(frame, direction)

    async def get_chat_completions(self, context):
        if self.inference_count == 1 and getattr(self, "quick_reply", ""):
            from openai.types.chat import ChatCompletionChunk
            line, self.quick_reply = self.quick_reply, ""
            async def reply():
                yield ChatCompletionChunk(id="confirmed", model="local", created=0,
                    object="chat.completion.chunk", choices=[dict(index=0, delta=dict(content=line), finish_reason="stop")])
            return _NormalisedStream(reply())
        self.inference_count += 1
        self._served_reported = False
        if self._live_factory is not None:
            if self.rounds_source is not None:
                from .tool_handlers import normalise_history
                normalise_history(context.messages, self.rounds_source(), keep_text=False)
            if seal_live_context(context.messages, self._live_factory()) and self.hint_source is not None:
                self._sealed_hint = self.hint_source()
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.deadline_hit = True
            return _NormalisedStream(None)
        try:
            stream = await super().get_chat_completions(context)
        except BadRequestError as e:
            if not (self.send_usage and rejects_stream_options(e)):
                raise
            log.info("provider rejected stream_options; retrying without it")
            self.send_usage = False
            stream = await super().get_chat_completions(context)
        return _NormalisedStream(stream, self.deadline, self._hit_deadline, self._note_served)

    def _token_usage(self, usage):
        self.usage_cost = float(getattr(usage, "cost", None) or 0.0)
        for name in ("prompt_tokens", "completion_tokens"):          # some providers leave counts out
            if getattr(usage, name, None) is None:
                setattr(usage, name, 0)
        if getattr(usage, "total_tokens", None) is None:
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        return super()._token_usage(usage)

    async def push_error(self, error_msg: str, exception=None, *args, **kwargs):
        if self.on_error is not None:
            try:
                self.on_error(exception if exception is not None else RuntimeError(error_msg))
            except Exception:
                log.exception("llm error hook failed")
        await super().push_error(error_msg, exception, *args, **kwargs)
        await self.set_usable(True)                                  # one failed turn must not retire the service


class CabinLLMService(CabinLLMMixin, OpenAILLMService):
    """OpenAI and any OpenAI-compatible base URL."""


class CabinOpenRouterLLMService(CabinLLMMixin, OpenRouterLLMService):
    """OpenRouter. ``fallbacks`` become the request's ``models`` list: OpenRouter tries the next model when the
    primary fails before the stream starts."""

    def __init__(self, *args, fallbacks: list[str] | None = None, provider_sort: str = "", **kwargs) -> None:
        self.fallbacks = list(fallbacks or [])
        self.provider_sort = provider_sort.strip().lower()
        super().__init__(*args, **kwargs)

    def build_chat_completion_params(self, params_from_context) -> dict:
        params = super().build_chat_completion_params(params_from_context)
        model = params.get("model")
        body = dict(params.get("extra_body") or {})
        changed = False
        if self.fallbacks and isinstance(model, str) and model:
            body.setdefault("models", [model, *[m for m in self.fallbacks if m != model]])
            changed = True
        if self.provider_sort and self.provider_sort not in ("off", "none"):
            body.setdefault("provider", {"sort": self.provider_sort})
            changed = True
        if changed:
            params["extra_body"] = body
        return params


class CabinOllamaLLMService(CabinLLMMixin, OpenAILLMService):
    """Local/LAN Ollama via OpenAI-compatible ``/v1/chat/completions`` with ``keep_alive`` and ``think`` control."""

    def __init__(self, *args, keep_alive: int | str | None = -1, think: bool | str = False,
                 num_ctx: int | None = None, **kwargs) -> None:
        self.keep_alive = keep_alive
        self.think = think
        self.num_ctx = num_ctx
        super().__init__(*args, **kwargs)

    def build_chat_completion_params(self, params_from_context) -> dict:
        params = super().build_chat_completion_params(params_from_context)
        body = dict(params.get("extra_body") or {})
        changed = False
        if self.keep_alive is not None and "keep_alive" not in body:
            body["keep_alive"] = self.keep_alive
            changed = True
        if "reasoning_effort" not in params and "reasoning_effort" not in body:
            if self.think is False:
                body["reasoning_effort"] = "none"
                changed = True
            elif isinstance(self.think, str) and self.think:
                body["reasoning_effort"] = self.think
                changed = True
        if self.num_ctx and self.num_ctx > 0:
            opts = dict(body.get("options") or {})
            opts.setdefault("num_ctx", self.num_ctx)
            body["options"] = opts
            changed = True
        if changed:
            params["extra_body"] = body
        return params


class CabinTrtLLMService(CabinLLMMixin, OpenAILLMService):
    """The local TensorRT Edge-LLM daemon, reached over its Unix socket on the voice lane."""

    def __init__(self, *args, sock_path: str, **kwargs) -> None:
        self._sock_path = sock_path
        super().__init__(*args, **kwargs)

    def create_client(self, *args, **kwargs):
        return AsyncOpenAI(api_key="local", base_url=TRT_BASE_URL, max_retries=0,
                           timeout=httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S),
                           http_client=shared_trt_async_http_client(self._sock_path, "voice_rt"))


def _groq():
    from pipecat.services.groq.llm import GroqLLMService
    return type("CabinGroqLLMService", (CabinLLMMixin, GroqLLMService), {})


def _xai():
    from pipecat.services.xai.llm import GrokLLMService
    return type("CabinGrokLLMService", (CabinLLMMixin, GrokLLMService), {})


# Gemini and Claude go through their OpenAI-compatible endpoints, not Pipecat's native services: those need the
# ``google-genai`` and ``anthropic`` packages (not dependencies of the cabin app) and build the request, the
# system prompt, the tool list and the stream in their own code, so the per-inference system swap, the tool cap
# and the turn deadline above would each have to be written a second and third time.
NO_STREAM_OPTIONS = frozenset({"anthropic"})


def make_llm_service(cfg: Settings, *, system: SystemFactory | None = None, on_error: ErrorHook | None = None,
                     events=None, live: LiveFactory | None = None):
    """The Pipecat service for ``Settings.llm()``; None when no provider has a key.

    Raises ``NotImplementedError`` for a provider this pipeline does not drive (the caller keeps the engine loop)."""
    conf = cfg.llm()
    if conf is None:
        return None
    pii_enabled(cfg)
    provider = conf["provider"]
    def current_model() -> str | None:
        now = cfg.llm()
        return now["model"] if now and now["provider"] == provider else None

    kwargs: dict = {"system": system, "live": live, "on_error": on_error, "health_bus": events, "api_key": conf["api_key"],
                    "model_source": current_model}
    if provider == "openrouter":
        cls = CabinOpenRouterLLMService
        kwargs["fallbacks"] = conf.get("fallbacks") or []
        kwargs["provider_sort"] = cfg.get("OPENROUTER_PROVIDER_SORT", "latency")
        kwargs["default_headers"] = {"HTTP-Referer": "https://elevatics.ai/cabin-assistant", "X-Title": "Cabin Assistant"}
    elif provider in ("openai", "gemini", "anthropic"):
        cls = CabinLLMService
        kwargs["send_usage"] = provider not in NO_STREAM_OPTIONS
    elif provider == "groq":
        cls = _groq()
    elif provider == "xai":
        cls = _xai()
    elif provider == "ollama":
        cls = CabinOllamaLLMService
        think = conf.get("think", False)
        kwargs["keep_alive"] = conf.get("keep_alive", -1)
        kwargs["think"] = think
        num_ctx = int(cfg.num("OLLAMA_NUM_CTX", 0))
        if num_ctx > 0:
            kwargs["num_ctx"] = num_ctx
        kwargs["bypass_pii"] = bypass_pii_for_endpoint(provider, conf["base_url"])
        kwargs["strip_think"] = think is not True
        kwargs["send_usage"] = True
    elif provider == "trt_edgellm":
        cls = CabinTrtLLMService
        kwargs["sock_path"] = conf["socket"]
        kwargs["bypass_pii"] = bypass_pii_for_endpoint(provider, conf["base_url"])
        kwargs["strip_think"] = str(conf.get("reasoning_effort") or "").strip().lower() in ("", "none", "off")
        kwargs["send_usage"] = True
    else:
        raise NotImplementedError(f"LLM_PIPELINE=pipecat does not drive {provider!r} yet")
    kwargs["base_url"] = conf["base_url"]
    fields: dict = {}
    if conf.get("model"):
        fields["model"] = conf["model"]
    if conf.get("temperature"):
        fields["temperature"] = float(conf["temperature"])
    if conf.get("reasoning_effort"):
        fields["extra"] = {"reasoning_effort": conf["reasoning_effort"]}
    kwargs["settings"] = cls.Settings(**fields)
    return cls(**kwargs)


__all__ = ["CabinLLMMixin", "CabinLLMService", "CabinOllamaLLMService", "CabinOpenRouterLLMService", "CabinTrtLLMService",
           "make_llm_service", "normalise_tool_calls", "rejects_stream_options"]
