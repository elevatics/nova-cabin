"""Shared rig for the turn-loop characterization tests (test_respond_parity*.py).

The ``brain`` fixture (conftest.py) is the one seam: it builds a ``Rig`` for a pipeline kind (``engine``: the
engine's own turn loop; ``pipecat``: ``LLM_PIPELINE=pipecat``). Tests only use ``Rig.turn`` / ``ready`` / ``events`` /
``spoken`` / ``messages`` / ``llm`` / ``tool_calls`` / ``recorded`` / ``kinds`` and ``Rig.eng`` for engine-level state.
``spoken`` is what reached the speech stage, so compare it through ``said(rig)``. A test that needs a behaviour the
Pipecat loop does not have yet carries ``@needs_increment(n)`` and runs on the engine loop only until then.
"""
import asyncio
import itertools
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta, ChoiceDeltaToolCall, ChoiceDeltaToolCallFunction

from cabin.audio import TTS_SR
from cabin.brain import Planner
from cabin.config import Settings
from cabin.engine import Engine
from cabin.prompt_prefix import static_prefix_enabled
from cabin.tts import Speech, estimate_words

# The newest increment of docs/plan-llm-pipeline.md the Pipecat loop implements.
PIPECAT_INCREMENT = 6

ROOT = Path(__file__).resolve().parents[1]
TURN_START_WAIT_S = 30.0       # an upper bound for a loaded host, not a delay


# ── scripted LLM ────────────────────────────────────────────────
class ScriptedLLM:
    """One list of events per round; a callable round receives the round index; the last round repeats."""
    label, model, provider = "fake", "fake-model", "fake"

    def __init__(self, *rounds):
        self.rounds, self.seen, self.tools_seen = list(rounds), [], []

    async def stream(self, messages, tools):
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        self.tools_seen.append(tools)
        n = min(len(self.seen) - 1, len(self.rounds) - 1)
        script = self.rounds[n]
        if isinstance(script, BaseException):
            raise script
        for ev in script:
            if ev[0] == "pause":                      # let the speaker task run between chunks
                await asyncio.sleep(0)
                continue
            if ev[0] == "hang":                       # the model stalls mid-round
                await asyncio.sleep(3600)
                continue
            yield ev

    @property
    def systems(self):
        return [m[0]["content"] for m in self.seen]


def text(s):
    return ("text", s)


_ids = itertools.count(1)


def call(name, args=None, id=None):
    return ("tool_calls", [{"id": id or f"c{next(_ids)}", "name": name, "arguments": json.dumps(args or {})}])


def calls(*specs):
    return ("tool_calls", [{"id": f"m{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(specs)])


class Telemetry:
    def __init__(self):
        self.llms, self.tools = [], []

    def event(self, *_):
        pass

    def turn(self):
        return None

    def tool(self, *a, **k):
        self.tools.append(a)

    def llm(self, *a):
        self.llms.append(a)


# ── rig and fixture seam ────────────────────────────────────────
class Rig:
    """Engine path rig: a real Engine with a scripted LLM, a stub toolbox and a recording speaker."""
    kind = "engine"

    def __init__(self, llm=None, run=None, schemas=(), captions=None, planner=False, metric=True,
                 extra=(), memory=False, speak="drain", budget=None, **cfg_raw):
        cfg = Settings.load(ROOT / "tests" / "empty.env")
        cfg.raw["UNITS"] = "metric" if metric else "imperial"
        if budget is not None:
            cfg.raw["TURN_BUDGET_S"] = str(budget)
        cfg.raw.update(cfg_raw)
        self.events: list[tuple] = []
        self.spoken: list[str] = []
        self.tool_calls: list[tuple] = []
        eng = self.eng = Engine(cfg, lambda k, v: self.events.append((k, v)), Path(tempfile.mkdtemp()), sim=True)
        eng.messages = []
        eng.player = SimpleNamespace(flush=lambda: None)
        eng.llm = llm
        eng.system_extra = list(extra)

        async def default_run(name, args):
            return {"ok": True}, None, None

        async def tool_run(name, args):
            self.tool_calls.append((name, args))
            return await (run or default_run)(name, args)
        eng.tools = SimpleNamespace(schemas=list(schemas), captions=captions or {}, run=tool_run)
        eng.planner = Planner(eng) if planner else None
        self.recorded = []
        if memory:
            eng.memory = SimpleNamespace(record_turn=lambda idx, card=None: self.recorded.append((idx, card)))

        async def speak_loop(q):
            while (s := await q.get()) is not None:
                self.spoken.append(s)
                if eng.state == "thinking":
                    eng._set_state("speaking")
            if speak == "hold":
                await asyncio.sleep(3600)
        eng._speak_loop = speak_loop

    @property
    def llm(self):
        return self.eng.llm

    @property
    def messages(self):
        return self.eng.messages

    def kinds(self, *names):
        return [(k, v) for k, v in self.events if k in names]

    async def ready(self):
        """Start whatever the pipeline kind needs inside the test's event loop."""

    async def close(self):
        pass

    async def turn(self, text, entry="submit_text"):
        await self.ready()
        eng = self.eng
        if entry == "respond":
            eng.state = "thinking"
            await eng._respond(text)
            return
        eng._turn = None                      # a finished earlier turn must not stand in for this one
        eng.submit_text(text)
        # submit_text registers the turn after it has cancelled the previous one, which on the real pipeline
        # crosses several tasks; wait on that condition, not on a fixed number of loop passes.
        deadline = time.monotonic() + TURN_START_WAIT_S
        while eng._turn is None:
            assert time.monotonic() < deadline, "submit_text never registered a turn"
            await asyncio.sleep(0)
        try:
            await eng._turn
        except asyncio.CancelledError:
            pass


_LIVE: list = []                  # started Pipecat rigs; stopped when the test's loop is done


def run(coro):
    async def go():
        try:
            return await coro
        finally:
            while _LIVE:
                await asyncio.wait_for(_LIVE.pop().close(), 10)
    return asyncio.run(go())


def needs_increment(n: int):
    """Mark a test that needs a behaviour added by increment ``n``; it runs on the engine loop only until then."""
    return pytest.mark.needs_increment(n)


def engine_only(fn):
    return pytest.mark.needs_increment(99)(fn)


def said(rig) -> list[str]:
    """What reached the speech stage, without the whitespace the engine loop leaves on a sentence."""
    return [s.strip() for s in rig.spoken]


def tool_msgs(rig):
    return [m for m in rig.messages if m["role"] == "tool"]


# ── the Pipecat loop: same surface over the speaker pipeline with the LLM stages ──
class FakePlayer:
    def __init__(self):
        self._end, self.flushes = 0.0, 0
        self.level_db, self.gain = -40.0, 1.0

    def enqueue(self, pcm16, sr=TTS_SR, final=False):
        start = max(self._end, time.monotonic())
        self._end = start + len(pcm16) / 2 / sr
        return start

    def flush(self):
        self.flushes += 1
        self._end = 0.0
        self.paused = False

    @property
    def playing(self):
        return time.monotonic() < self._end


class FakeTTS:
    """Three short chunks per sentence; ``hold`` keeps the stream open after the first chunk."""
    label = "fake"

    def __init__(self, hold=False):
        self.texts: list[str] = []
        self.hold = hold

    async def synth_stream(self, text):
        self.texts.append(text)
        for i in range(3):
            pcm = (np.ones(int(TTS_SR * 0.02)) * 1000).astype(np.int16).tobytes()
            yield Speech(pcm, estimate_words(text, 0.02))
            if i == 0 and self.hold:
                await asyncio.Event().wait()
            await asyncio.sleep(0)


def chunk(delta=None, usage=None, finish=None):
    choices = [] if delta is None and finish is None else [Choice(index=0, delta=delta or ChoiceDelta(), finish_reason=finish)]
    return ChatCompletionChunk(id="c", object="chat.completion.chunk", created=0, model="fake-model",
                               choices=choices, usage=usage)


async def provider_chunks(events):
    """ChatCompletionChunks for the scripted events of one round, as a provider streams them."""
    n = 0
    async for ev in events:
        if ev[0] == "text":
            yield chunk(ChoiceDelta(content=ev[1]))
        elif ev[0] == "tool_calls":
            for c in ev[1]:
                yield chunk(ChoiceDelta(tool_calls=[ChoiceDeltaToolCall(
                    index=n, id=c["id"], type="function",
                    function=ChoiceDeltaToolCallFunction(name=c["name"], arguments=c["arguments"]))]))
                n += 1
        elif ev[0] == "usage":
            u = ev[1]
            yield chunk(usage=CompletionUsage(prompt_tokens=u.get("prompt_tokens", 0), total_tokens=0,
                                              completion_tokens=u.get("completion_tokens", 0),
                                              **({"cost": u["cost"]} if "cost" in u else {})))
    yield chunk(finish="stop")


class ScriptedClient:
    """Stands in for the provider's ``AsyncOpenAI``: ``create`` replays the ScriptedLLM's next round."""

    def __init__(self, script):
        self.script = script
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **params):
        tools = params.get("tools")
        events = self.script.stream(params["messages"], tools if isinstance(tools, list) else [])
        return _Stream(provider_chunks(events))


class _Stream:
    def __init__(self, gen):
        self._gen = gen

    def __aiter__(self):
        return self._gen.__aiter__()

    async def close(self):
        await self._gen.aclose()


class PipecatRig(Rig):
    """The engine with ``LLM_PIPELINE=pipecat``: the model, speech and player are fakes, the pipeline is real."""
    kind = "pipecat"

    def __init__(self, llm=None, speak="drain", **kw):
        if llm is not None and not hasattr(llm, "rounds"):
            pytest.skip("needs a ScriptedLLM")
        super().__init__(llm=llm, speak=speak, **kw)
        eng = self.eng
        self.tts = FakeTTS(hold=speak == "hold")
        self.spoken = self.tts.texts
        eng.tts, eng.player = self.tts, FakePlayer()
        self.turn_loop = self.speaker = None
        if llm is not None:
            from cabin.pipeline.brain import BrainTurn
            from cabin.pipeline.llm_service import CabinLLMService
            self.turn_loop = BrainTurn(eng)
            svc = CabinLLMService(api_key="k", base_url="http://x/v1", system=self.turn_loop.system,
                                  on_error=self.turn_loop.failed, settings=CabinLLMService.Settings(model="fake-model"))
            svc._client = ScriptedClient(llm)
            self.turn_loop.llm = svc
            if static_prefix_enabled(eng.cfg):
                svc._live_factory = self.turn_loop.live
                self.turn_loop.bind_static_prefix()

    async def ready(self):
        if self.turn_loop is None or self.speaker is not None:
            return
        from cabin.pipeline.speaker import build_speaker
        eng = self.eng
        self.speaker = build_speaker(eng.cfg, eng, brain=self.turn_loop)
        assert self.speaker is not None and await self.speaker.start()
        eng.pipe_speaker = self.speaker
        vars(eng).pop("_speak_loop", None)            # out-of-turn speech goes through the real pipeline, not the recorder
        self.turn_loop.context.set_messages(eng._messages)
        self.turn_loop.bind_tools()
        eng.brain = self.turn_loop
        _LIVE.append(self)

    async def close(self):
        if self.speaker is not None:
            await self.speaker.stop()


def make_rig(kind, **kw):
    if kind == "engine":
        return Rig(**kw)
    if kind == "pipecat":
        return PipecatRig(**kw)
    raise AssertionError(kind)
