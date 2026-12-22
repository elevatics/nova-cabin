"""Echo-aware turn start for the listening pipeline.

    VAD -> EchoGate -> STT

While the assistant's own voice is audible, Silero hears it through the microphone and reports
speech. ``EchoGate`` lets a ``VADUserStartedSpeakingFrame`` through only when the microphone is
louder than the legacy ``EnergyVAD`` echo threshold (playback level + learned coupling + 9 dB), and
only when the engine can use a turn at all. A withheld start takes its matching stop with it. If
the driver starts talking over a withheld start, the start is released late. Audio frames always
flow, so the recogniser never opens a stream for echo.
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from ..audio import FRAME_MS, EnergyVAD, VADConfig

log = logging.getLogger("pipeline.echo")

PLAYBACK_AUDIBLE_DB = -60.0      # same cut-off EnergyVAD uses to lift its threshold
INT16_FULL_SCALE = 32768.0


class EchoGate(FrameProcessor):
    """Withholds speech starts that are echo, or that nobody can use."""

    def __init__(self, *, accepting: Callable[[], bool] | None = None, sensitivity: float = 0.6,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self._accepting = accepting
        # EnergyVAD supplies the noise floor, the learned echo coupling and the lifted threshold.
        self.energy = EnergyVAD(VADConfig(sensitivity=sensitivity))
        self._pending: VADUserStartedSpeakingFrame | None = None   # start held back, stop still due
        self._playback_db: float | None = None
        self.suppressed = 0
        self.direction = None
        self._tail_samples = 0
        self._last_level = None
        self._held_during_playback = False
        self._qualified = 0

    def enable_direction(self, settings):
        from ..frontend.gate import DriverGate, XvfDoa
        self.direction = XvfDoa()
        self.zone = DriverGate(settings.num("DRIVER_BEARING_DEG", 0), settings.num("DRIVER_ZONE_DEG", 40))
        self.direction.start()

    async def cleanup(self):
        if self.direction is not None:
            self.direction.close()
        await super().cleanup()

    def _accepts(self) -> bool:
        return self._accepting is None or bool(self._accepting())

    def _echo_possible(self) -> bool:
        return self._playback_db is not None and self._playback_db > PLAYBACK_AUDIBLE_DB

    def _clear_of_echo(self, *, sustained: bool) -> bool:
        if self.direction is not None and self._held_during_playback and self._qualified < 4000:
            return False
        if not self._echo_possible():
            return True
        if self.direction is not None and self._qualified < 4000:
            return False
        return self.energy.in_speech or (not sustained and self.energy.run_on > 0)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InputAudioRawFrame):
            await self._on_audio(frame)
            return
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._accepts() and self._clear_of_echo(sustained=False):
                await self.push_frame(frame, direction)
            else:
                self._pending = frame
                self._held_during_playback = self._echo_possible()
                self.suppressed += 1
                log.info("speech start withheld (playback_db=%s, echo_gain_db=%.1f)",
                         None if self._playback_db is None else round(self._playback_db, 1),
                         self.energy.echo_gain_db)
            return
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._held_during_playback = False
            self._qualified = 0
            if self._pending is not None:
                self._pending = None
                return
        elif isinstance(frame, (EndFrame, CancelFrame)):
            self._pending = None
        await self.push_frame(frame, direction)

    async def _on_audio(self, frame: InputAudioRawFrame) -> None:
        level = getattr(frame, "playback_db", None)
        samples = np.frombuffer(frame.audio, np.int16).astype(np.float32) / INT16_FULL_SCALE
        step = FRAME_MS * 16
        for i in range(0, len(samples), step):
            block = samples[i:i + step]
            self._playback_db = level
            if self.direction is not None:
                # Keep the echo threshold across short pauses and the acoustic tail.
                if self._echo_possible():
                    self._last_level = level
                    self._tail_samples = 320 * 16
                elif self._tail_samples:
                    self._playback_db = self._last_level
                    self._tail_samples = max(0, self._tail_samples - len(block))
            self.energy.update(block, self._playback_db)
            if self.direction is not None:
                from ..audio import rms_db
                angle = self.direction.read()
                valid = ((self._echo_possible() or self._held_during_playback) and angle is not None and self.zone.allow(block, angle, 0)
                         and rms_db(block) > self.energy.threshold(self._playback_db))
                self._qualified = self._qualified + len(block) if valid else 0
        if self._pending is not None and self._accepts() and self._clear_of_echo(sustained=True):
            held, self._pending = self._pending, None
            self._held_during_playback = False
            log.info("speech start released")
            await self.push_frame(held, FrameDirection.DOWNSTREAM)
        await self.push_frame(frame, FrameDirection.DOWNSTREAM)

    def clear_pending(self) -> None:
        self._pending = None
        self._held_during_playback = False
        self._qualified = 0


__all__ = ["EchoGate"]
