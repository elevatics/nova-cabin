"""Wraps a model callable so every tool call and reply passes the obligation gates before it reaches the benchmark.

The benchmark itself is never imported here; ``CAR_BENCH_HOME`` names its checkout and is read only on request.
"""
from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from pathlib import Path

from cabin.guard.obligations import (
    HONEST_FALLBACK,
    IdentifierProvenanceGate,
    ObligationEngine,
    RefusalReadGate,
    ToolCall,
    ToolHonestyGate,
    TurnLedger,
    UnknownSentinel,
    Verdict,
)

from .policy import CarBenchPolicy

# Blocked tool-call turns the model may retry, privately, per user turn before the fixed honest fallback is returned.
BLOCKED_CALL_RETRIES = 2

Llm = Callable[[list[dict], list[dict]], Awaitable[dict]]


def benchmark_home() -> Path:
    """Checkout of the external benchmark, from ``CAR_BENCH_HOME``."""
    home = os.environ.get("CAR_BENCH_HOME")
    if not home:
        raise RuntimeError("CAR_BENCH_HOME is not set")
    return Path(home)


def _name_args(raw: dict) -> tuple[str, dict]:
    fn = raw.get("function", raw)
    args = fn.get("arguments", fn.get("args", {}))
    return fn.get("name", ""), args if isinstance(args, dict) else {}


class NovaCarBenchAdapter:
    def __init__(self, llm: Llm, policy: CarBenchPolicy) -> None:
        self._llm = llm
        self._policy = policy
        self.engine = ObligationEngine(
            [
                IdentifierProvenanceGate(tier=policy.tier),
                UnknownSentinel(tier=policy.tier),
                RefusalReadGate(policy.requires, policy.tier),
                ToolHonestyGate(policy.tier),
            ],
            tier=policy.tier,
        )

    def get_init_state(self, task: dict) -> dict:
        return {
            "messages": [],
            "tools": list(task.get("tools", [])),
            "ledger": TurnLedger(),
            "pending": [],
            "nudged": False,
            "call_retries": 0,
        }

    def _observe(self, state: dict, observation: dict) -> None:
        state["messages"].append(observation)
        role = observation.get("role")
        content = str(observation.get("content", ""))
        if role == "user":
            state["pending"] = []
            state["nudged"] = False
            state["call_retries"] = 0
            state["ledger"].record_user(content)
        elif role == "tool":
            call_id = observation.get("tool_call_id")
            name = observation.get("name")
            for i, (pending_id, call) in enumerate(state["pending"]):
                if (call_id is not None and pending_id == call_id) or (pending_id is None and call.name == name):
                    call.ok = not observation.get("error", False)
                    call.result = content
                    state["ledger"].record_call(call)
                    del state["pending"][i]
                    break

    @staticmethod
    def _fallback(state: dict, verdict: Verdict) -> dict:
        message = {
            "role": "assistant",
            "content": HONEST_FALLBACK,
            "tool_calls": [],
            "nova_blocked": [verdict.gate, verdict.reason],
        }
        state["messages"].append(message)
        return message

    def _gate(self, reply: dict, ledger: TurnLedger) -> tuple[Verdict, bool]:
        """Verdict for ``reply`` and whether it was a tool-call turn. Any blocked call blocks the whole turn."""
        calls = reply.get("tool_calls") or []
        for raw in calls:
            name, args = _name_args(raw)
            call = ToolCall(name, args)
            verdict = self.engine.check_call(call, ledger)
            if not verdict.ok:
                ledger.record_blocked(call)
                return verdict, True
        if calls:
            return Verdict(True), True
        return self.engine.check_reply(str(reply.get("content") or ""), ledger), False

    async def generate_next_message(self, state: dict, observation: dict) -> dict:
        """Feed ``observation`` to the model and gate what it answers.

        A turn is all-or-nothing: if any tool call in it is blocked, none of its calls is emitted or recorded. A
        failing turn is retried inside this call, against a private copy of the transcript that also holds the
        failed reply and its nudge, so the nudge reaches the model and never the benchmark. A failing reply gets
        one retry per user turn; a blocked call gets ``BLOCKED_CALL_RETRIES``. When a budget is spent the result
        is the fixed honest fallback with ``nova_blocked`` set. Budgets re-arm on a new user message. The ledger
        lives for the whole episode (``state``), so reads in an earlier user turn still satisfy ``requires``
        later. ``state["messages"]`` holds only what the benchmark saw; the private retry transcript is not kept.
        """
        self._observe(state, observation)
        ledger: TurnLedger = state["ledger"]
        private = list(state["messages"])
        while True:
            reply = await self._llm(private, state["tools"])
            verdict, is_call = self._gate(reply, ledger)
            if verdict.ok:
                break
            if is_call:
                if state["call_retries"] >= BLOCKED_CALL_RETRIES:
                    return self._fallback(state, verdict)
                state["call_retries"] += 1
            else:
                if state["nudged"]:
                    return self._fallback(state, verdict)
                state["nudged"] = True
            private.append({"role": "assistant", "content": str(reply.get("content") or ""), "tool_calls": []})
            private.append({"role": "user", "content": verdict.nudge})
        calls = reply.get("tool_calls") or []
        for raw in calls:
            name, args = _name_args(raw)
            state["pending"].append((raw.get("id", raw.get("tool_call_id")), ToolCall(name, args)))
        message = {"role": "assistant", "content": reply.get("content") or "", "tool_calls": list(calls)}
        state["messages"].append(message)
        return message
