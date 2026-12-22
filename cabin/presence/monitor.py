"""The presence state machine: samples the webcam, confirms identity with the F455, publishes on the event bus."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from ..guard import get_redactor

log = logging.getLogger("presence.monitor")

INTERVALS = (5, 10, 15)
SAMPLE_S = 0.5
ARRIVE_SAMPLES = 2
LEFT_AFTER_S = 20.0
RETRY_S = 5.0
POLL_FAST_S = 2.0
POLL_FAST_FOR_S = 60.0
TICK_S = 60.0
RETRY_SCHEDULE_S = (2.0, 4.0, 8.0)
RETRY_STEADY_S = 15.0
SPOOF_RECHECK_S = 10.0
TRANSIENT = ("Timeout", "NoFaceDetected", "Busy")     # a scan that saw no usable face yet, not a verdict


def check_interval(minutes: int) -> int:
    if isinstance(minutes, bool) or minutes not in INTERVALS:
        raise ValueError(f"recheck interval must be one of {INTERVALS}")
    return int(minutes)


class PresenceMonitor:
    def __init__(self, bus, face_present: Callable[[], Awaitable[bool | None]], identity,
                 profiles_by_face: Callable[[], dict[str, dict]], clock: Callable[[], float] = time.monotonic,
                 recheck_min: int = 10, *, wall: Callable[[], float] = time.time,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 on_change: Callable[[], None] | None = None,
                 stats: Callable[[], dict] | None = None) -> None:
        self._bus = bus
        self._face = face_present
        self._identity = identity
        self._profiles = profiles_by_face
        self._clock = clock
        self._wall = wall
        self._sleep = sleep
        self._on_change = on_change or (lambda: None)
        self._stats = stats
        self._tick_at = 0.0
        self._samples = 0
        self._recheck_min = check_interval(recheck_min)
        self._state = "empty"
        self._pid: str | None = None
        self._name = ""
        self._since = ""
        self._last_pid: str | None = None
        self._confirmed_at: float | None = None
        self._streak = 0
        self._last_seen = 0.0
        self._next_check = 0.0
        self._next_poll = 0.0
        self._t0: float | None = None
        self._stopped = False
        self._retries = 0
        self._first_seen = 0.0
        self._changes = None
        self._last_reason = ""
        self.camera = True
        self.camera_muted = False
        self._greeting_match = None

    def greeting_match(self):
        """Local display only. A match does not confer a driver session."""
        if self.camera_muted or self._stopped or self._greeting_match is None:
            return None
        uid, checked = self._greeting_match
        if self.camera and not self._streak:
            return None
        if self._clock() - checked >= self._recheck_min * 60:
            return None
        return uid

    # state -------------------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def recheck_min(self) -> int:
        return self._recheck_min

    def set_interval(self, minutes: int) -> None:
        self._recheck_min = check_interval(minutes)
        if self._pid is not None and self._confirmed_at is not None:
            self._next_check = self._confirmed_at + self._recheck_min * 60.0
        log.info("presence interval=%d min", self._recheck_min)
        self._on_change()

    def set_camera_muted(self, muted: bool) -> None:
        self.camera_muted = bool(muted)
        if self.camera_muted:
            self.camera = False
            self._greeting_match = None
            self._streak = 0
        self._on_change()

    def info(self) -> dict:
        confirmed = None if self._confirmed_at is None else max(0.0, self._clock() - self._confirmed_at)
        return {"state": self._state, "pid": self._pid, "name": self._name, "since": self._since,
                "camera": self.camera, "confirmed_s": confirmed}

    def stop(self) -> None:
        self._stopped = True

    # loop --------------------------------------------------------------------
    async def run(self) -> None:
        self._stopped = False
        while not self._stopped:
            await self.step()
            await self._sleep(SAMPLE_S)

    async def step(self) -> None:
        now = self._clock()
        first = self._t0 is None
        if first:
            self._t0 = now
        if self._changes is None:
            self._changes = self._bus.subscribe("profiles.changed")
        self._drain_changes()
        if self.camera_muted:
            if first:
                self._tick_at = now
                self._on_change()
            self.camera = False
            if now - self._tick_at >= TICK_S:
                self._tick(now)
            return
        present = await self._face()
        camera = present is not None
        self._samples += 1
        if first:
            self._tick_at = now
            self.camera = camera
            log.info("presence started camera=%s recheck_min=%d", "on" if camera else "off", self._recheck_min)
            self._on_change()
        elif camera != self.camera:
            self.camera = camera
            self._streak = 0
            if not camera:
                self._t0, self._next_poll = now, 0.0           # a lost camera gets the fast F455 window again
            log.info("presence camera=%s", "on" if camera else "off (no frames or tracker not ok)")
            self._on_change()
        if camera:
            await self._camera_step(now, bool(present))
        else:
            await self._poll_step(now)
        if now - self._tick_at >= TICK_S:
            self._tick(now)

    def _tick(self, now: float) -> None:
        try:
            stats = self._stats() if self._stats is not None else {}
        except Exception:
            log.debug("presence stats failed", exc_info=True)
            stats = {}
        absent = int(now - self._last_seen) if self._state != "empty" else 0
        log.info("presence tick state=%s camera=%s faces=%s frame_age_ms=%s samples=%d absent_s=%d",
                 self._state, "on" if self.camera else "off", stats.get("faces", "-"),
                 stats.get("frame_age_ms", "-"), self._samples, absent)
        self._tick_at, self._samples = now, 0

    def _drain_changes(self) -> None:
        """A face link changed: someone not yet named is checked again at once."""
        changed = False
        while self._changes is not None and not self._changes.empty():
            self._changes.get_nowait()
            changed = True
        if changed:
            self._greeting_match = None
        if changed and self._state in ("unknown", "someone") and self._pid is None:
            self._next_check = 0.0
            self._next_poll = 0.0
            self._retries = 0

    async def _camera_step(self, now: float, present: bool) -> None:
        if not present:
            self._streak = 0
            if self._state != "empty" and now - self._last_seen >= LEFT_AFTER_S:
                self._leave(now)
            return
        self._streak += 1
        if self._streak == 1 and self._state == "empty":
            self._first_seen = now
        self._last_seen = now
        if self._state == "empty":
            if self._streak >= ARRIVE_SAMPLES:
                await self._identify(now)
        elif now >= self._next_check:
            await self._identify(now)

    async def _poll_step(self, now: float) -> None:
        if now < self._next_poll:
            return
        assert self._t0 is not None
        fast = now - self._t0 < POLL_FAST_FOR_S
        res = await self._identity.check()
        done = self._clock()                                         # the gap starts when the scan ends
        self._next_poll = done + (POLL_FAST_S if fast else self._recheck_min * 60.0)
        if not res.available:
            self._greeting_match = None
            return
        if res.spoof or res.matched:
            self._last_seen = now
            self._apply(res, now)
        elif self._state != "empty" and now - self._last_seen >= LEFT_AFTER_S:
            self._leave(now)

    # identity ----------------------------------------------------------------
    async def _identify(self, now: float) -> None:
        res = await self._identity.check()
        self._apply(res, self._clock())

    def _backoff(self, now: float) -> float:
        n = self._retries
        self._retries += 1
        return now + (RETRY_SCHEDULE_S[n] if n < len(RETRY_SCHEDULE_S) else RETRY_STEADY_S)

    def _apply(self, res, now: float) -> None:
        self._greeting_match = None
        interval = now + self._recheck_min * 60.0
        if res.spoof:
            self._retries = 0
            if self._state != "spoof":
                self._set("spoof")
                self._log("spoof")
                self._bus.publish("presence.spoof_suspected", {})
                self._next_check = now + SPOOF_RECHECK_S
            else:
                self._next_check = interval
            return
        if not res.available or (not res.matched and getattr(res, "status", "") in TRANSIENT):
            if self._pid is not None:
                self._next_check = interval
            else:
                self._next_check = self._backoff(now)
                if self._state == "empty":
                    self._set("someone")
                reason = f"transient:{getattr(res, 'status', '') or 'unavailable'}"
                if reason != self._last_reason:
                    self._last_reason = reason
                    self._log("waiting", f"reason={reason}")
            return
        self._retries = 0
        self._last_reason = ""
        self._next_check = interval
        if res.matched and res.user_id and not self.camera_muted:
            self._greeting_match = (res.user_id, now)
        profile = self._profiles().get(res.user_id) if res.matched and res.user_id else None
        if profile is None:
            if res.matched:                                          # enrolled on the camera, no profile here
                self._drop_current(now)
            if self._pid is None and self._state != "unknown":
                self._set("unknown")
                self._log("unknown", "reason=matched_unlinked" if res.matched else "reason=not_matched")
                self._bus.publish("presence.unknown", {})
            return
        pid = str(profile.get("id") or "")
        if pid == self._pid:
            self._confirmed_at = now
            log.info("presence rechecked pid=%s next_min=%d", pid, self._recheck_min)
            self._on_change()
            return
        self._drop_current(now)
        if self._last_pid is not None and self._last_pid != pid:
            get_redactor().reset()
        self._last_pid = pid
        role = str(profile.get("role") or "")
        self._pid, self._name = pid, str(profile.get("name") or "")
        self._since = time.strftime("%H:%M", time.localtime(self._wall()))
        self._confirmed_at = now
        ms = int(max(0.0, now - self._first_seen) * 1000) if self.camera else 0
        self._log("arrived", f"method=f455 arrival_ms={ms}", pid)
        self._bus.publish("presence.arrived", {"pid": pid, "role": role, "method": "f455", "confidence": 1.0})
        self._set("driver" if role == "driver" else "someone")

    def _drop_current(self, now: float) -> None:
        """A different person (or an unmapped one) replaces the current profile: close it out."""
        if self._pid is None:
            return
        self._log("left")
        self._bus.publish("presence.left", {"pid": self._pid, "absent_s": 0.0})
        self._pid, self._name, self._since, self._confirmed_at = None, "", "", None
        get_redactor().reset()

    def _leave(self, now: float) -> None:
        self._greeting_match = None
        self._log("left")
        self._bus.publish("presence.left", {"pid": self._pid, "absent_s": round(now - self._last_seen, 1)})
        self._pid, self._name, self._since, self._confirmed_at = None, "", "", None
        self._streak = 0
        self._retries = 0
        self._last_reason = ""
        self._set("empty")

    def _log(self, kind: str, extra: str = "", pid: str | None = None) -> None:
        log.info("presence %s pid=%s%s", kind, pid or self._pid or "-", f" {extra}" if extra else "")

    def _set(self, state: str) -> None:
        self._state = state
        self._on_change()
