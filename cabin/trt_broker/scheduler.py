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
HOLD_MODES = ("off", "prefill", "turn")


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
    past_prefill: bool = False


class LaneScheduler:
    def __init__(
        self,
        *,
        slice_tokens: int = 16,
        thermal_limit_c: float = 78.0,
        thermal_hysteresis_c: float = 3.0,
        temp_c: Callable[[], float | None] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
        interactive_hold: str = "prefill",
        interactive_hold_max_s: float = 2.0,
        power_alarm: Callable[[], bool] = lambda: False,
        bg_cooldown_s: float = 0.0,
        voice_hint_ttl_s: float = 15.0,
    ) -> None:
        if interactive_hold not in HOLD_MODES:
            raise ValueError(f"interactive_hold must be one of {HOLD_MODES}, got {interactive_hold!r}")
        self._interactive_hold = "off" if interactive_hold_max_s <= 0 else interactive_hold
        self._interactive_max_s = interactive_hold_max_s
        self._slice = slice_tokens
        self._limit = thermal_limit_c
        self._hyst = thermal_hysteresis_c
        self._temp_c = temp_c
        self._power_alarm = power_alarm
        self._power_hold = False
        self._clock = clock
        self._ids = itertools.count(1)
        self._active: dict[int, Ticket] = {}
        self._waiting_bg = 0
        self._waiting_interactive = 0
        self._interactive_holds = 0
        self._interactive_hold_ms: deque[float] = deque(maxlen=_PAUSE_HISTORY)
        self._bg_cooldown_s = bg_cooldown_s
        self._hint_ttl_s = voice_hint_ttl_s
        self._voice_hint = False
        self._hint_at = 0.0
        self._voice_released_at: float | None = None
        self._thermal_hold = False
        self._last_temp: float | None = None
        self._closed_at: float | None = None
        self._voice_pending_since: float | None = None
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

    def _sample_power(self) -> None:
        try:
            self._power_hold = bool(self._power_alarm())
        except Exception:  # noqa: BLE001 - any sensor failure means no alarm
            self._power_hold = False

    def _voice_active(self) -> bool:
        return any(t.lane is Lane.VOICE_RT for t in self._active.values())

    def _hint_live(self) -> bool:
        if self._voice_hint and self._clock() - self._hint_at >= self._hint_ttl_s:
            self._voice_hint = False
        return self._voice_hint

    def _cooldown_live(self) -> bool:
        return (
            self._bg_cooldown_s > 0
            and not self._voice_active()
            and self._voice_released_at is not None
            and self._clock() - self._voice_released_at < self._bg_cooldown_s
        )

    def _voice_pending(self) -> bool:
        return self._voice_active() or self._hint_live() or self._cooldown_live()

    def _refresh(self) -> bool:
        self._sample_thermal()
        self._sample_power()
        pending = self._voice_pending()
        if not pending:
            self._voice_pending_since = None
        elif self._voice_pending_since is None:
            self._voice_pending_since = self._clock()
        open_ = not (pending or self._thermal_hold or self._power_hold)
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

    def _interactive_blocked(self) -> bool:
        if self._interactive_hold == "off":
            return False
        voice = [t for t in self._active.values() if t.lane is Lane.VOICE_RT]
        if self._interactive_hold == "turn":
            return bool(voice)
        return any(not t.past_prefill for t in voice)

    async def _wait_interactive(self) -> None:
        started = self._clock()
        waited = False
        self._waiting_interactive += 1
        try:
            while self._interactive_blocked():
                remaining = self._interactive_max_s - (self._clock() - started)
                if remaining <= 0:
                    waited = True
                    break
                waited = True
                self._changed.clear()
                try:
                    await asyncio.wait_for(self._changed.wait(), min(_RECHECK_S, remaining))
                except TimeoutError:
                    pass
        finally:
            self._waiting_interactive -= 1
            if waited:
                self._interactive_holds += 1
                self._interactive_hold_ms.append((self._clock() - started) * 1000.0)

    async def admit(self, lane: Lane, engine: str, *, native_pause: bool = False) -> Ticket:
        if lane is Lane.BG_BOT:
            self._waiting_bg += 1
            try:
                await self.wait_gate()
            finally:
                self._waiting_bg -= 1
        elif lane is Lane.OMNI_INTERACTIVE:
            await self._wait_interactive()
        ticket = Ticket(next(self._ids), lane, engine, native_pause, self._clock())
        self._active[ticket.id] = ticket
        if lane is Lane.VOICE_RT:
            self._voice_hint = False
        self._refresh()
        return ticket

    def release(self, ticket: Ticket) -> None:
        if self._active.pop(ticket.id, None) is None:
            return
        if ticket.lane is Lane.VOICE_RT and not self._voice_active():
            self._voice_released_at = self._clock()
        self._refresh()
        self._notify()

    def on_first_token(self, ticket: Ticket) -> None:
        """Voice tickets only; idempotent."""
        if ticket.lane is not Lane.VOICE_RT or ticket.past_prefill:
            return
        ticket.past_prefill = True
        self._notify()

    def set_voice_hint(self, active: bool) -> None:
        self._voice_hint = active
        if active:
            self._hint_at = self._clock()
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
        if gate_open:
            return SliceDecision.CONTINUE
        if not (self._voice_pending() or same_engine or crossed):
            return SliceDecision.CONTINUE
        gate_cause = self._voice_pending_since if self._voice_pending() else self._closed_at
        causes = [c for c in (gate_cause, max(same_engine, default=None)) if c is not None]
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
            "waiting_interactive": self._waiting_interactive,
            "interactive_holds": self._interactive_holds,
            "interactive_hold_ms": list(self._interactive_hold_ms),
            "gate_open": gate_open,
            "voice_hint": self._hint_live(),
            "voice_cooldown": self._cooldown_live(),
            "thermal_c": self._last_temp,
            "thermal_hold": self._thermal_hold,
            "power_hold": self._power_hold,
            "yields": self._yields,
            "pause_ms": list(self._pause_ms),
        }
