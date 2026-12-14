"""Lane admission and preemption policy for the engine daemon. Stdlib only, no engine references."""
from __future__ import annotations

import asyncio
import itertools
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, IntEnum


class Lane(IntEnum):
    VOICE_RT = 0
    OMNI_INTERACTIVE = 1
    BG_BOT = 2


NATIVE_PRIORITY: dict[Lane, int] = {Lane.VOICE_RT: -1, Lane.OMNI_INTERACTIVE: 0, Lane.BG_BOT: 1}

_RECHECK_S = 0.1
_PAUSE_HISTORY = 64


def parse_lane(name: str) -> Lane:
    try:
        return Lane[name.upper()]
    except KeyError:
        raise ValueError(f"unknown lane: {name!r}") from None


class SliceDecision(Enum):
    CONTINUE = "continue"
    YIELD = "yield"


@dataclass
class Ticket:
    id: int
    lane: Lane
    engine: str
    native_pause: bool
    admitted_at: float
    tokens: int = 0


class LaneScheduler:
    def __init__(
        self,
        *,
        slice_tokens: int = 16,
        thermal_limit_c: float = 78.0,
        thermal_hysteresis_c: float = 3.0,
        temp_c: Callable[[], float | None] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._slice = slice_tokens
        self._limit = thermal_limit_c
        self._hyst = thermal_hysteresis_c
        self._temp_c = temp_c
        self._clock = clock
        self._ids = itertools.count(1)
        self._active: dict[int, Ticket] = {}
        self._waiting_bg = 0
        self._voice_hint = False
        self._thermal_hold = False
        self._last_temp: float | None = None
        self._closed_at: float | None = None
        self._yields = 0
        self._pause_ms: deque[float] = deque(maxlen=_PAUSE_HISTORY)
        self._changed = asyncio.Event()

    def _sample_thermal(self) -> None:
        try:
            temp = self._temp_c()
        except Exception:  # noqa: BLE001 - any sensor failure means no reading
            temp = None
        self._last_temp = temp
        if temp is None:
            self._thermal_hold = False
        elif temp >= self._limit:
            self._thermal_hold = True
        elif temp < self._limit - self._hyst:
            self._thermal_hold = False

    def _voice_active(self) -> bool:
        return any(t.lane is Lane.VOICE_RT for t in self._active.values())

    def _refresh(self) -> bool:
        self._sample_thermal()
        open_ = not (self._voice_active() or self._voice_hint or self._thermal_hold)
        if open_:
            self._closed_at = None
        elif self._closed_at is None:
            self._closed_at = self._clock()
        return open_

    def _notify(self) -> None:
        self._changed.set()

    @property
    def gate_open(self) -> bool:
        return self._refresh()

    async def wait_gate(self) -> None:
        while not self._refresh():
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), _RECHECK_S)
            except TimeoutError:
                pass

    async def admit(self, lane: Lane, engine: str, *, native_pause: bool = False) -> Ticket:
        if lane is Lane.BG_BOT:
            self._waiting_bg += 1
            try:
                await self.wait_gate()
            finally:
                self._waiting_bg -= 1
        ticket = Ticket(next(self._ids), lane, engine, native_pause, self._clock())
        self._active[ticket.id] = ticket
        self._refresh()
        return ticket

    def release(self, ticket: Ticket) -> None:
        if self._active.pop(ticket.id, None) is None:
            return
        self._refresh()
        self._notify()

    def set_voice_hint(self, active: bool) -> None:
        self._voice_hint = active
        self._refresh()
        self._notify()

    def on_tokens(self, ticket: Ticket, n: int) -> SliceDecision:
        before = ticket.tokens // self._slice
        ticket.tokens += n
        if ticket.lane is not Lane.BG_BOT or ticket.native_pause:
            return SliceDecision.CONTINUE
        gate_open = self._refresh()
        same_engine = [t.admitted_at for t in self._active.values()
                       if t.lane is Lane.VOICE_RT and t.engine == ticket.engine]
        crossed = ticket.tokens // self._slice > before
        if gate_open or not (same_engine or crossed):
            return SliceDecision.CONTINUE
        causes = [c for c in (self._closed_at, max(same_engine, default=None)) if c is not None]
        self._yields += 1
        self._pause_ms.append((self._clock() - max(causes)) * 1000.0)
        return SliceDecision.YIELD

    def snapshot(self) -> dict:
        gate_open = self._refresh()
        active = {lane.name.lower(): 0 for lane in Lane}
        for t in self._active.values():
            active[t.lane.name.lower()] += 1
        return {
            "active": active,
            "waiting_bg": self._waiting_bg,
            "gate_open": gate_open,
            "voice_hint": self._voice_hint,
            "thermal_c": self._last_temp,
            "thermal_hold": self._thermal_hold,
            "yields": self._yields,
            "pause_ms": list(self._pause_ms),
        }
