"""Tools of the Pipecat turn loop: schemas, one handler per tool, the round cap and the stored history shape.

    Toolbox.schemas -> ToolsSchema on the LLMContext          (``tools_schema``)
    llm.register_function(name, CabinToolRunner)              (every tool, ``bind``)
    RoundBudget                                               (no tools offered on the last permitted round)

``CabinToolRunner.__call__`` is what the engine loop does per tool call, one call at a time: ledger dedupe, the
tool itself through ``engine.tools.run`` (timed for telemetry), freshness labels, outcome and subject records,
``planner.after``, and the card / nav / vehicle / caption events (sent as ``UIEventFrame`` s, see ``ui_events.py``). The result goes back through ``tool_result_json`` so the
tool message is byte-identical to the engine loop's.

A tool that captures a payment or starts an agent job is registered with ``cancel_on_interruption=False``: a
barge-in cancels the turn but never the call, and its result then goes into the context without running the model.
"""
from __future__ import annotations

import contextvars
import json
import logging
import time
from collections.abc import Iterable

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import FunctionCallResultProperties

from ..brain.freshness import label_stale, stamp
from ..brain.compound import outcome_from
from ..tools import tool_result_json

log = logging.getLogger("pipeline.tools")

# True inside a turn: its task and the tool calls it starts. Speech asked for from there belongs to the turn, so it
# must not wait for the turn to end (it would wait on itself).
IN_TURN: contextvars.ContextVar[bool] = contextvars.ContextVar("cabin_in_turn", default=False)

# Tools whose call must outlive a barge-in: the wallet and checkout tools, and every agent (it may start a job).
INTERRUPTED = "(interrupted by the driver)"
PROTECTED_PREFIXES = ("pay_", "agent_")
PROTECTED_NAMES = frozenset({"shop_request_checkout"})


def protected(name: str) -> bool:
    return name in PROTECTED_NAMES or name.startswith(PROTECTED_PREFIXES)


def _functions(schemas: Iterable[dict]) -> list[dict]:
    out = []
    for s in schemas or []:
        fn = s.get("function") if isinstance(s, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def tool_names(schemas: Iterable[dict]) -> tuple[str, ...]:
    return tuple(fn["name"] for fn in _functions(schemas))


def tools_schema(schemas: Iterable[dict]) -> ToolsSchema:
    """The engine's OpenAI-format tool list as a Pipecat ``ToolsSchema`` (same names, descriptions, parameters)."""
    out = []
    for fn in _functions(schemas):
        params = fn.get("parameters") or {}
        out.append(FunctionSchema(name=fn["name"], description=fn.get("description") or "",
                                  properties=dict(params.get("properties") or {}),
                                  required=list(params.get("required") or [])))
    return ToolsSchema(standard_tools=out)


class RoundBudget:
    """At most ``limit`` model rounds per turn: the last one is offered no tools, so it has to answer."""

    def __init__(self, limit: int) -> None:
        self.limit = limit

    def exhausted(self, inferences: int) -> bool:
        return inferences >= self.limit


def normalise_history(messages: list[dict], rounds: list[list[str]], keep_text: bool = True) -> None:
    """Rewrite the turn's tool messages into the engine loop's shape, in place (the list is the live context).

    The context aggregator stores a round that called tools as the round's text, then one assistant message per
    call, each followed by its result. The engine loop stores one assistant message per round (the text, or None,
    with every call of the round) and then the results in call order. ``rounds`` lists the call ids of each round.

    The words a round spoke before its calls are not in the context while the turn runs; ``keep_text=False`` drops them
    from the stored history too, so the history is the same before and after the turn ends."""
    for ids in rounds:
        wanted = set(ids)
        at = [i for i, m in enumerate(messages)
              if m.get("role") == "assistant" and any(c.get("id") in wanted for c in m.get("tool_calls") or ())]
        if not at:
            continue
        calls = [c for i in at for c in messages[i]["tool_calls"] if c.get("id") in wanted]
        if len(calls) != len(wanted):
            continue
        by_id = {c["id"]: c for c in calls}
        results = {m["tool_call_id"]: i for i, m in enumerate(messages)
                   if m.get("role") == "tool" and m.get("tool_call_id") in wanted}
        if len(results) != len(wanted):
            continue
        first, lead, content = at[0], at[0], None
        before = messages[first - 1] if first else None
        if (before and before.get("role") == "assistant" and not before.get("tool_calls")
                and isinstance(before.get("content"), str) and not before["content"].endswith(INTERRUPTED)):
            content, lead = (before["content"] if keep_text else None), first - 1
        merged = {"role": "assistant", "content": content,
                  "tool_calls": [{"id": i, "type": "function", "function": by_id[i]["function"]} for i in ids]}
        drop = set(at) | set(results.values()) | {lead}
        out = [m for i, m in enumerate(messages) if i not in drop or i == lead]
        out[lead] = merged
        out[lead + 1:lead + 1] = [messages[results[i]] for i in ids]
        messages[:] = out


class CabinToolRunner:
    """Runs one model tool call with the engine loop's bookkeeping."""

    def __init__(self, engine, turn) -> None:
        self.e = engine
        self.turn = turn
        self._announced = -1

    def register(self, llm, names: Iterable[str]) -> None:
        """One handler per tool name, and a catch-all so a name the model invents gets the toolbox's own error."""
        llm.register_function(None, self)
        for name in names:
            llm.register_function(name, self, cancel_on_interruption=not protected(name))

    async def __call__(self, params) -> None:
        args = dict(params.arguments) if isinstance(params.arguments, dict) else {}
        result, quiet = await self.execute(params.function_name, args)
        await params.result_callback(result, properties=FunctionCallResultProperties(run_llm=False) if quiet else None)

    async def execute(self, name: str, args: dict) -> tuple[dict, bool]:
        """One call with the engine loop's bookkeeping: the tool message's content, and whether the model must
        not run again on it (the round cap was reached, or the driver cut the turn off)."""
        e, turn = self.e, self.turn
        IN_TURN.set(True)
        epoch = turn.speaker.interrupts if turn.speaker is not None else 0
        capped = self.turn.budget.exhausted(turn.inferences())          # a model that was offered no tools called one
        await self._announce(name)
        quiet = capped
        try:
            if e.planner and e.planner.seen(name, args):
                result = {"ok": True, "already_done": True}
            else:
                result = await self._run(name, args)
        finally:
            if turn.speaker is not None and turn.speaker.interrupts != epoch:
                quiet = True                                         # the driver cut this turn off
        if (not quiet and not getattr(turn, "compound", True) and not turn.speaking
                and len(turn.rounds) == 1 and len(turn.rounds[0]) == 1):
            from ..brain.confirm import confirmation
            text = next((m.get("content") for m in reversed(e.messages) if m.get("role") == "user"), "")
            from ..prompt_prefix import strip_live_context
            turn.llm.quick_reply = confirmation(name, args, result, strip_live_context(text) if isinstance(text, str) else "")
        return json.loads(tool_result_json(result)), quiet

    async def _announce(self, name: str) -> None:
        """Caption and thinking state, once per model round, from the round's first call."""
        e, rounds = self.e, self.turn.inferences()
        if self._announced == rounds:
            return
        self._announced = rounds
        caption = e.tools.captions.get(name, "Working")
        if self.turn.speaking:
            await self.turn.ui("caption", caption)
        else:
            await self.turn.ui_thinking(caption)

    async def _run(self, name: str, args: dict) -> dict:
        e, turn = self.e, self.turn
        try:
            out = await e._timed_tool(name, args)
        except Exception as err:                                     # noqa: BLE001
            # The toolbox reports its own failures as results; this is a tool that escaped it. The model still
            # answers (and tells the driver) instead of the turn ending on the error.
            log.exception("tool %s raised", name)
            e.emit("toast", f"{type(err).__name__}: {str(err)[:120]}")
            out = {"error": f"{type(err).__name__}: {err}"[:300]}
        result, card, nav = out if isinstance(out, tuple) else (out, None, None)
        result = label_stale(stamp(result))
        turn.subjects[name] = str(args.get("query") or args.get("category") or "")
        turn.outcomes.append(outcome_from(name, args, result, bool(getattr(e.cfg, "metric", False))))
        if e.planner:
            e.planner.after(name, args)
        if card:
            e.last_card = card
            await turn.ui("card", card)
        if nav:
            e.nav_open = True
            await turn.ui("nav", nav)
        if name == "set_climate":
            await turn.ui("vehicle", e.vehicle.snapshot())
        return result if isinstance(result, dict) else {"ok": True, "result": result}


__all__ = ["IN_TURN", "CabinToolRunner", "RoundBudget", "normalise_history", "protected", "tool_names", "tools_schema"]
