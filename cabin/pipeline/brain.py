"""The LLM step of a turn as stages of the speaker pipeline.

    UserAggregator -> CabinLLMService -> ToolGuarantee -> TurnTap -> LLMTextProcessor -> SpeechFormat -> CabinTTSService
        -> PlayerSink -> [RoomSink] -> AssistantAggregator -> TurnTail -> UISink

``BrainTurn.run`` is the turn loop for a turn the engine routes here (see ``Engine._brain_route``): the engine has
already run its intercepts and appended the user message to the history (which is the ``LLMContext``). The turn
feeds the pipeline one run frame and follows the model's rounds for the ``reply`` event, the marks and the usage
record. A round that calls tools runs them through ``CabinToolRunner`` (``tool_handlers.py``) and the context
aggregator starts the next round once the last result is in; the turn ends when the sentence that is closed behind
the last round's speech (the first round without tool calls, or the one the round cap allows) has played out.

The turn starts with the planner's result (the engine ran ``planner.before`` once, to route): its rule actions run
through the engine's tool runner before the first round and their results go into the hint, not into tool messages.
Cards, the navigation panel, the vehicle snapshot and captions that tools produce travel as ``UIEventFrame`` s
(``ui_events.py``) and leave through ``UISink`` into ``engine.emit``; the turn ends once the ones it sent have arrived.
A compound request has a deadline (``TURN_BUDGET_S``, enforced by the LLM service) and, when the model is cut off,
says nothing, or ends on a round cap without words, ``merge_reply`` is spoken once behind whatever was said.
"""
from __future__ import annotations

import asyncio
import logging
import json
import time
from collections.abc import AsyncIterator, Callable

from pipecat.frames.frames import (AggregatedTextFrame, Frame, FunctionCallCancelFrame, FunctionCallResultFrame, FunctionCallsStartedFrame,
                                   InterruptionFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame,
                                   MetricsFrame, TTSSpeakFrame, TTSTextFrame)
from pipecat.metrics.metrics import LLMUsageMetricsData
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.text.base_text_aggregator import Aggregation, BaseTextAggregator, TextType

from ..brain.compound import COMPOUND_HINT, merge_reply, outcome_from
from ..brain.freshness import label_stale, stamp
from ..brain.sentences import split_sentences
from ..brain.short_tts import SHORT_TTS_CUT, ShortTTS, active_limit
from ..engine import clean_for_speech
from .guarantee import FirstTokenFrame, ToolGuarantee
from ..prompt_prefix import stable_tool_order, static_prefix_enabled
from .llm_service import make_llm_service
from .observers import CabinMetricsObserver
from .player_sink import SentenceDoneFrame
from .tool_handlers import IN_TURN, CabinToolRunner, RoundBudget, normalise_history, tool_names, tools_schema
from .ui_events import UIEventFrame, UISink

log = logging.getLogger("pipeline.brain")

BRAIN_DONE_TIMEOUT_S = 120.0
UI_FLUSH_TIMEOUT_S = 1.0


class SentenceAggregator(BaseTextAggregator):
    """Cuts the model's stream with the engine's speech rule (``split_sentences``)."""

    def __init__(self) -> None:
        super().__init__(aggregation_type=TextType.SENTENCE)
        self._buf = ""
        self.discard = False                 # set when the model was cut off: the unfinished sentence is dropped

    @property
    def text(self) -> Aggregation:
        return Aggregation(self._buf.strip(), TextType.SENTENCE)

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        self._buf += text
        sentences, self._buf = split_sentences(self._buf)
        for s in sentences:
            if s.strip():
                yield Aggregation(s.strip(), TextType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        rest, self._buf = self._buf, ""
        if self.discard:
            self.discard = False
            return None
        return Aggregation(rest.strip(), TextType.SENTENCE) if rest.strip() else None

    async def handle_interruption(self) -> None:
        self._buf = ""

    async def reset(self) -> None:
        self._buf = ""


class TurnTap(FrameProcessor):
    """Reports the model's round (start, text, usage, end) and its tool calls to the turn; frames flow on untouched."""

    def __init__(self, turn: BrainTurn, **kwargs) -> None:
        super().__init__(**kwargs)
        self._turn = turn

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        try:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._turn.round_started()
            elif isinstance(frame, FirstTokenFrame):
                self._turn.round_first_token()
                return
            elif isinstance(frame, LLMTextFrame):
                self._turn.round_text(frame.text)
            elif isinstance(frame, MetricsFrame):
                for m in frame.data:
                    if isinstance(m, LLMUsageMetricsData):
                        self._turn.round_usage(m.value)
            elif isinstance(frame, LLMFullResponseEndFrame):
                called = getattr(frame, "had_tool_calls", False)
                cut = self._turn.cut_off()
                self._turn.round_ended(called)
                await self.push_frame(frame, direction)
                if getattr(frame, "retry", False):                   # the guarantee runs the model or a call again
                    return
                if (sid := self._turn.take_barrier(called, getattr(frame, "last_round", False))) is not None:
                    await self._merge(direction, cut)
                    await self.push_frame(SentenceDoneFrame(sentence_id=sid), direction)
                return
            elif isinstance(frame, FunctionCallsStartedFrame):
                self._turn.tools_started([c.tool_call_id for c in frame.function_calls])
            elif isinstance(frame, FunctionCallResultFrame):
                if frame.properties is None or frame.properties.is_final:
                    thinking = self._turn.tool_settled(frame.tool_call_id, done=True)
                    await self.push_frame(frame, direction)
                    if thinking:
                        await self.push_frame(self._turn.ui_frame("caption", "Thinking"), direction)
                    if (sid := self._turn.take_closing_barrier()) is not None:
                        await self._merge(direction)
                        await self.push_frame(SentenceDoneFrame(sentence_id=sid), direction)
                    return
            elif isinstance(frame, FunctionCallCancelFrame):
                self._turn.tool_settled(frame.tool_call_id, done=False)
        except Exception:                                            # noqa: BLE001
            log.exception("turn tap failed")
        await self.push_frame(frame, direction)


    async def _merge(self, direction: FrameDirection, cut: bool = False) -> None:
        """The merged answer, in front of the frame that closes the turn."""
        try:
            reply = self._turn.take_merge(cut)
        except Exception:                                            # noqa: BLE001
            log.exception("merged answer failed")
            return
        if reply:
            await self.push_frame(TTSSpeakFrame(reply, append_to_context=False), direction)


class ShortTTSGate(FrameProcessor):
    """While the thermal ``short_tts`` step is engaged, the sentences past the word limit get the text type the TTS
    stage does not speak (``SHORT_TTS_CUT``). The TTS passes them on in order with the spoken ones, so the context
    aggregator behind it still records the whole reply."""

    def __init__(self, turn: BrainTurn, **kwargs) -> None:
        super().__init__(**kwargs)
        self._turn = turn

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (isinstance(frame, AggregatedTextFrame) and not isinstance(frame, TTSTextFrame)
                and not frame.skip_tts and frame.text.strip()):
            try:
                if not self._turn.short_tts.admit(frame.text, active_limit(self._turn.e)):
                    frame.text_type = SHORT_TTS_CUT
            except Exception:                                        # noqa: BLE001
                log.exception("short tts gate failed")
        await self.push_frame(frame, direction)


class TurnTail(FrameProcessor):
    """Last stage: an interruption that reached it has been through the context aggregator too."""

    def __init__(self, on_interrupted: Callable[[], None], **kwargs) -> None:
        super().__init__(**kwargs)
        self._on_interrupted = on_interrupted

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._on_interrupted()
        await self.push_frame(frame, direction)


class BrainTurn:
    """One turn through the pipeline stages: the model's rounds, with tools, until it answers in text."""

    def __init__(self, engine, llm=None, context: LLMContext | None = None) -> None:
        self.e = engine
        self.llm = llm                       # the CabinLLMService; set before the pipeline starts
        self.speaker = None                  # set by build_speaker
        self.context = context if context is not None else LLMContext()
        self.pair = LLMContextAggregatorPair(self.context)
        self.hint = ""
        self.error: BaseException | None = None
        self._shown = ""
        self._wrote = False                     # words left the guarantee stage, ahead of the turn tap that shows them
        self._t0 = 0.0
        self._first: float | None = None
        self._usage: dict | None = None
        self._marked = False
        self.runner = CabinToolRunner(engine, self)
        self.budget = RoundBudget(engine.MAX_ROUNDS)
        self.outcomes: list = []                # this turn's tool outcomes, for the merged answer (increment 3)
        self.subjects: dict[str, str] = {}
        self.rounds: list[list[str]] = []       # tool call ids per model round that called tools
        self._pending: set[str] = set()
        self._closing = False
        self._barrier: int | None = None        # sentence id that closes the turn when a round ends without tool calls
        self._bound: tuple[str, ...] = ()
        self.sentences = SentenceAggregator()
        self.short_tts = ShortTTS()
        self.needs = False                      # the planner or judge says this request needs a tool
        self.guarantee = ToolGuarantee(self)
        self.compound = False
        self.merge_text: str | None = None      # the merged answer spoken this turn, until it is in the history
        self._merged = False
        self._t0_turn = 0.0
        self._free = asyncio.Event()            # set while no turn is running
        self._free.set()
        self.metrics = CabinMetricsObserver()
        self._ui_pending = 0                    # UI event frames sent into the pipeline and not yet emitted
        self._ui_idle = asyncio.Event()
        self._ui_idle.set()
        self.flow_hint: Callable[[], str] | None = None   # the active flow node's guidance for the model
        self.flows_own_handlers = False         # the flows layer registers each tool through its schema
        self.after_bind: Callable[[], None] | None = None  # the tool set changed (the flows layer re-offers its own)

    @property
    def running(self) -> bool:
        return not self._free.is_set()

    async def wait_free(self, timeout: float) -> bool:
        """Wait until no turn is running; False when one is still running after ``timeout`` seconds."""
        try:
            await asyncio.wait_for(self._free.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    # ── UI events ────────────────────────────────────────────────
    def ui_frame(self, kind: str, value=None) -> UIEventFrame:
        """A UI event frame for the pipeline; the turn waits for it to reach ``UISink``."""
        self._ui_pending += 1
        self._ui_idle.clear()
        return UIEventFrame(kind, value)

    def ui_done(self) -> None:
        self._ui_pending = max(0, self._ui_pending - 1)
        if not self._ui_pending:
            self._ui_idle.set()

    async def ui(self, kind: str, value=None) -> None:
        """Show ``kind`` through the pipeline (straight through ``engine.emit`` while no pipeline is running)."""
        sp = self.speaker
        if sp is None or not sp.active:
            self.e.emit(kind, value)
            return
        await self.llm.push_frame(self.ui_frame(kind, value))

    async def ui_thinking(self, caption: str) -> None:
        """Caption and the thinking state, in order, behind the frames already on their way to the UI."""
        await self.ui("caption", caption)
        self.e.state = "thinking"
        await self.ui("state", "thinking")

    async def ui_flushed(self, timeout: float = UI_FLUSH_TIMEOUT_S) -> None:
        try:
            await asyncio.wait_for(self._ui_idle.wait(), timeout)
        except asyncio.TimeoutError:
            log.warning("%d ui event(s) did not reach the sink", self._ui_pending)
            self._ui_pending = 0
            self._ui_idle.set()

    def ui_stage(self) -> UISink:
        return UISink(lambda kind, value: self.e.emit(kind, value), self.ui_done)

    def system(self) -> dict:
        """The system message of the next inference."""
        return self.e._system(self._hint_text())

    def _hint_text(self) -> str:
        extra = self.flow_hint() if self.flow_hint is not None else ""
        return "\n".join(x for x in (self.hint, extra) if x)

    def live(self) -> str:
        """The volatile state of the next inference, for the newest user message (static prefix only)."""
        return self.e._live_context(self._hint_text())

    def bind_static_prefix(self) -> None:
        """Static prefix: the service merges finished tool rounds into the stored shape before each request and sends
        a hint that changed after the turn's block was written as a one-off message."""
        self.llm.hint_source = self._hint_text
        self.llm.rounds_source = lambda: self.rounds

    def _tool_schemas(self, schemas: list[dict]) -> list[dict]:
        return stable_tool_order(schemas) if static_prefix_enabled(self.e.cfg) else schemas

    # ── tools ────────────────────────────────────────────────────
    def bind_tools(self) -> None:
        """Offer the engine's tools (including the plugins' and agents') to the model and register their handlers."""
        names = tool_names(self.e.tools.schemas)
        self.context.set_tools(tools_schema(self._tool_schemas(self.e.tools.schemas)) if names else NOT_GIVEN)
        self.runner.register(self.llm, [] if self.flows_own_handlers else [n for n in names if n not in self._bound])
        changed = bool(self._bound) and names != self._bound
        self._bound = names
        if changed and static_prefix_enabled(self.e.cfg):
            self.e.fire_primer()
        self.llm.tool_cap = self.budget.limit
        self.llm.tools_ran = lambda: bool(self.outcomes)
        if self.after_bind is not None:
            self.after_bind()

    def sync_tools(self, user_text: str = "") -> None:
        """Pick up tools registered after the pipeline was built and narrow schemas per turn."""
        if tool_names(self.e.tools.schemas) != self._bound:
            self.bind_tools()
        orch = getattr(self.e, "orchestrator", None)
        if orch is not None and user_text and not static_prefix_enabled(self.e.cfg):
            selected = orch.select_tools(self.e.tools.schemas, user_text)
            if selected:
                self.context.set_tools(tools_schema(selected))

    def inferences(self) -> int:
        """Model rounds started this turn."""
        return self.llm.inference_count

    @property
    def speaking(self) -> bool:
        """The turn's voice has started, or is about to: the state says so, or the model already wrote words."""
        return self.e.state == "speaking" or self._wrote or bool(self._shown.strip())

    def wrote(self, text: str) -> None:
        if text.strip():
            self._wrote = True

    def tools_started(self, ids: list[str]) -> None:
        self._pending = set(ids)
        self.rounds.append(list(ids))

    def tool_settled(self, call_id: str, done: bool) -> bool:
        """The last result of a round marks ``tools_done``; True when the caption goes back to Thinking."""
        if call_id not in self._pending:
            return False
        self._pending.discard(call_id)
        if self._pending or not done:
            return False
        self.e._mark("tools_done", replace=True)
        if self._shown:
            self._shown += " "
        return not self.speaking

    def stages(self) -> tuple[list[FrameProcessor], list[FrameProcessor]]:
        """Stages in front of the speech stages and the one behind them."""
        head = [self.pair.user(), self.llm, self.guarantee, TurnTap(self), LLMTextProcessor(text_aggregator=self.sentences),
                ShortTTSGate(self)]
        return head, [self.pair.assistant()]

    # ── the model's round, as the pipeline reports it ────────────
    def round_started(self) -> None:
        self._t0, self._first, self._marked = time.monotonic(), None, False

    def take_barrier(self, had_tool_calls: bool, last_round: bool = False) -> int | None:
        """The sentence id that closes the turn behind the round that just ended, when that round is the last.

        The last round is one that called no tool (the answer) or the one the round cap allows. A capped round's
        tools still run, then the turn ends without another model round: it closes with its last result."""
        if self._barrier is None:
            return None
        if not had_tool_calls:
            sid, self._barrier = self._barrier, None
            return sid
        if last_round:
            if self._pending:
                self._closing = True
                return None
            sid, self._barrier = self._barrier, None
            return sid
        return None

    def take_closing_barrier(self) -> int | None:
        """The turn's closing sentence id when the capped round's last tool just settled."""
        if not self._closing or self._pending or self._barrier is None:
            return None
        sid, self._barrier, self._closing = self._barrier, None, False
        return sid

    def _first_token(self) -> None:
        if not self._marked:
            self._marked = True
            self.e._mark("first_token")
            self._first = time.monotonic() - self._t0

    def round_first_token(self) -> None:
        self._first_token()

    def round_text(self, chunk: str) -> None:
        e = self.e
        self._first_token()
        self._shown = (self._shown + chunk) if self._shown else chunk.lstrip()
        e.emit("reply", clean_for_speech(self._shown))

    def round_usage(self, tokens) -> None:
        self._usage = {"prompt_tokens": getattr(tokens, "prompt_tokens", 0) or 0,
                       "completion_tokens": getattr(tokens, "completion_tokens", 0) or 0,
                       "cost": self.llm.usage_cost}

    def round_ended(self, called_tools: bool = False) -> None:
        if called_tools:
            self._first_token()             # a round that only calls tools still has its first token
        # Usage is a system frame and overtakes the queued start frame, so it is read here and cleared here.
        usage, self._usage, self.llm.usage_cost = self._usage, None, 0.0
        self.e._record_llm(usage, self._first, time.monotonic() - self._t0)

    def failed(self, error: BaseException) -> None:
        self.error = error

    # ── planner, rule actions, merged answer ─────────────────────
    async def start(self, plan, needs: bool, text: str = "") -> None:
        """Begin a turn from the planner's result: hint, deadline, and the rule actions, run before the model."""
        e = self.e
        self._t0_turn = time.monotonic()
        self.needs = bool(needs)
        self.guarantee.begin(text, needs)
        self.compound = bool(plan and plan.kind == "compound")
        self.hint = COMPOUND_HINT if self.compound else ""
        self._merged, self.merge_text = False, None
        self.sentences.discard = False
        self.llm.deadline_hit = False
        self.llm.deadline = self._t0_turn + e.cfg.num("TURN_BUDGET_S", 6) if self.compound else None
        if plan and plan.rule_actions:
            await self._rule_actions(plan.rule_actions)

    async def _rule_actions(self, actions) -> None:
        """Run the planner's rule actions in parallel; what they did goes into the hint for the model's answer."""
        e = self.e
        metric = bool(getattr(e.cfg, "metric", False))
        calls = [{"id": f"rule{i}", "name": a.name, "arguments": json.dumps(a.args)} for i, a in enumerate(actions)]
        await self.ui_thinking(e.tools.captions.get(calls[0]["name"], "Working"))
        done, failed = [], []
        for c, (result, card, nav) in await e._run_tools(calls):
            args = json.loads(c["arguments"])
            result = label_stale(stamp(result))
            self.outcomes.append(outcome_from(c["name"], args, result, metric))
            if isinstance(result, dict) and result.get("error"):
                failed.append(f"Tried {c['name']}({args}) and it failed: {result['error']}. Tell the driver.")
                continue
            e.planner.after(c["name"], args)
            done.append(f"{c['name']} {args}")
            if card:
                e.last_card = card
                await self.ui("card", card)
            if nav:
                e.nav_open = True
                await self.ui("nav", nav)
            if c["name"] == "set_climate":
                await self.ui("vehicle", e.vehicle.snapshot())
        lines = list(failed)
        if done:
            lines.insert(0, "Already done this turn, do not call again: " + "; ".join(done)
                         + ". Mention it briefly and handle the rest.")
        self.hint = "\n".join(([self.hint] if self.compound else []) + lines)

    def cut_off(self) -> bool:
        """The turn's deadline passed while the model was streaming, or before its next round could start.

        The sentence the model had not finished is dropped, as the engine loop drops a cancelled round's text."""
        if self.llm.deadline_hit:
            self.sentences.discard = True
        return self.llm.deadline_hit

    def take_merge(self, cut: bool = False) -> str | None:
        """The merged answer when it is due, once per turn: the model was cut off, or the compound turn has no words."""
        if not (self.compound or self.guarantee.forced) or self._merged:
            return None
        if not cut and (self._shown.strip() or self.e._spoken.strip()):
            return None
        reply = merge_reply(self.outcomes, self.subjects)
        if not reply:
            return None
        self._merged, self.merge_text = True, reply
        self.e.emit("reply", reply)
        return reply

    def _keep_merge(self) -> None:
        """The merged answer joins the history after the turn's tool messages, as the engine loop stores it."""
        if self.merge_text:
            self.e.messages.append({"role": "assistant", "content": self.merge_text})
            self.merge_text = None

    # ── the turn ─────────────────────────────────────────────────
    async def run(self, turn_idx: int, card_before, spans, plan=None, needs: bool = False, text: str = "") -> None:
        """Run the planner's rule actions and the model over the history the engine prepared, speak the reply, store it."""
        e, sp = self.e, self.speaker
        self._free.clear()
        mark = IN_TURN.set(True)
        e._spoken = ""
        self.short_tts.reset()
        self.outcomes, self.subjects, self.rounds, self._pending = [], {}, [], set()
        self._barrier, self._closing = None, False
        e._turn_outcomes = self.outcomes
        self.llm.quick_reply = ""
        self.llm.inference_count = 0
        self._ui_pending = 0
        self._ui_idle.set()
        pending: list = []
        e._level_tasks, e._silent_until = pending, 0.0
        self._shown, self._wrote, self.error, self._usage = "", False, None, None
        epoch = sp.interrupts
        cancelled = False
        try:
            await self.start(plan, needs, text)
            self._barrier = await sp.respond()
            await sp.wait_done(BRAIN_DONE_TIMEOUT_S)
            while e.player.playing or any(not t.done() for t in pending):
                await asyncio.sleep(0.05)
            await self.ui_flushed()
            self._keep_merge()
            if sp.interrupts != epoch:                               # barge-in landed as the turn was ending
                cancelled = True
                e._store_interrupted_note()
            elif self.error is not None:
                self._store_error(self.error)
        except asyncio.CancelledError:
            cancelled = True
            self._keep_merge()
            e._store_interrupted_note()
            raise
        except Exception as err:                                     # noqa: BLE001
            log.exception("turn failed")
            self._store_error(err)
        finally:
            self.llm.deadline = None
            self.metrics.finish()
            self._keep_merge()
            piped, e._level_tasks = e._level_tasks or [], None
            for t in piped:
                t.cancel()
            normalise_history(e.messages, self.rounds, keep_text=not static_prefix_enabled(e.cfg))
            IN_TURN.reset(mark)
            self._free.set()                        # before the state goes idle: what waits for the idle state may speak
            e._finish_turn(spans, turn_idx, card_before, cancelled)

    def _store_error(self, err: BaseException) -> None:
        e = self.e
        log.error("model call failed: %s: %s", type(err).__name__, err)
        e.emit("toast", f"{type(err).__name__}: {str(err)[:120]}")
        msgs = e.messages
        if msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
            msgs[-1]["content"] = "(error)"
        else:
            msgs.append({"role": "assistant", "content": "(error)"})


def make_brain(engine) -> BrainTurn | None:
    """A turn loop over the configured provider, or None (reason logged) when the engine loop must stay."""
    turn = BrainTurn(engine)
    try:
        llm = make_llm_service(engine.cfg, system=turn.system, on_error=turn.failed,
                               live=turn.live if static_prefix_enabled(engine.cfg) else None)
    except NotImplementedError as e:
        log.warning("%s; the engine loop answers", e)
        return None
    except Exception:                                                # noqa: BLE001
        log.exception("could not build the Pipecat LLM service; the engine loop answers")
        return None
    if llm is None:
        log.info("no LLM provider configured; the engine loop answers")
        return None
    turn.llm = llm
    if static_prefix_enabled(engine.cfg):
        turn.bind_static_prefix()
    return turn


__all__ = ["BRAIN_DONE_TIMEOUT_S", "BrainTurn", "SentenceAggregator", "ShortTTSGate", "TurnTail", "TurnTap", "make_brain"]
