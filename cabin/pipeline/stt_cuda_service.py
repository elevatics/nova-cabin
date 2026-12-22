"""Streaming CUDA STT service for Pipecat: streams 20 ms PCM16 frames over ``WS /ws/stt`` while speaking."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601

from ..providers.stt_parakeet import BYTES_PER_S, MIN_FINAL_S, fix_entity_names

log = logging.getLogger("pipeline.stt.cuda")

SAMPLE_RATE = 16000
PREROLL_S = 0.5
PREROLL_BYTES = int(PREROLL_S * SAMPLE_RATE) * 2
MAX_TAP_BYTES = int(30.0 * SAMPLE_RATE) * 2
TAP_SPEECH_RMS = 0.008
TTFS_P99_S = 0.25

Vocabulary = Callable[[], Iterable[str]] | Iterable[str] | None


@dataclass(eq=False)
class _CudaTurn:
    """One live streaming STT turn backed by ``provider.session(on_partial)``."""

    session: Any
    pcm: bytearray = field(default_factory=bytearray)
    pending: asyncio.Task | None = None
    stopped: bool = False
    speech_end_at: float | None = None


class CudaStreamingSTTService(STTService):
    """Streams active speech frames immediately to Thor CUDA STT (``WS /ws/stt``)."""

    def __init__(
        self,
        provider: Any,
        *,
        vocabulary: Vocabulary = None,
        on_turn_audio: Callable[[bytes], object] | None = None,
        ttfs_p99_latency: float = TTFS_P99_S,
        **kwargs,
    ) -> None:
        model_name = getattr(provider, "kind", None) or getattr(provider, "model", None) or "cuda-stt"
        super().__init__(
            ttfs_p99_latency=ttfs_p99_latency,
            settings=STTSettings(model=str(model_name), language=None),
            **kwargs,
        )
        self._provider = provider
        self._vocabulary_source = vocabulary
        self._on_turn_audio = on_turn_audio
        self._rolling = bytearray()
        self._q_turn: _CudaTurn | None = None
        self._tap_active = False
        self._tap_pcm = bytearray()
        self._tasks: set[asyncio.Task[Any]] = set()
        self.last_audio_at: float | None = None

    def start_tap_turn(self) -> None:
        """Start buffering tap-to-talk audio in case VAD misses softer speech."""
        self._tap_active = True
        self._tap_pcm = bytearray(self._rolling)

    def cancel_tap_turn(self) -> None:
        self._tap_active = False
        self._tap_pcm.clear()

    def has_tap_audio(self) -> bool:
        if self._q_turn is not None:
            return True
        if not self._tap_active or len(self._tap_pcm) < MIN_FINAL_S * BYTES_PER_S:
            return False
        samples = np.frombuffer(self._tap_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        return rms >= TAP_SPEECH_RMS

    @property
    def ready(self) -> bool:
        return self._provider is not None

    @property
    def load_error(self) -> Exception | None:
        return None

    def _spawn(self, coro) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        self._drop_turns()

    async def cleanup(self):
        await super().cleanup()
        self._drop_turns()

    async def queue_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM, callback=None):
        if direction == FrameDirection.DOWNSTREAM:
            self._track(frame)
        await super().queue_frame(frame, direction, callback)

    def _track(self, frame: Frame) -> None:
        if isinstance(frame, InputAudioRawFrame):
            turn = self._q_turn
            if turn is not None:
                turn.pcm.extend(frame.audio)
                self._queue_audio(turn, frame.audio)
            else:
                if self._tap_active:
                    self._tap_pcm.extend(frame.audio)
                    if len(self._tap_pcm) > MAX_TAP_BYTES:
                        del self._tap_pcm[:-MAX_TAP_BYTES]
                self._rolling.extend(frame.audio)
                del self._rolling[:-PREROLL_BYTES]
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._queue_start(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._queue_stop(frame)
        elif isinstance(frame, InterruptionFrame) and self._q_turn is None:
            self._rolling.clear()
            self.cancel_tap_turn()

    def _queue_audio(self, turn: _CudaTurn, pcm: bytes) -> None:
        if pcm and not turn.stopped:
            turn.pending = self._spawn(self._feed_chunk(turn, pcm, turn.pending))

    async def _feed_chunk(self, turn: _CudaTurn, pcm: bytes, previous=None) -> None:
        if previous is not None:
            await previous
        try:
            await turn.session.feed(pcm)
        except Exception as exc:  # noqa: BLE001
            log.debug("cuda stt stream feed error: %s", exc)

    def _make_partial_cb(self, turn: _CudaTurn):
        async def _on_partial(text: str) -> None:
            if turn.stopped:
                return
            shown = fix_entity_names((text or "").strip(), self._vocabulary())
            if shown:
                await self.push_frame(InterimTranscriptionFrame(shown, self._user_id, time_now_iso8601(), result=None))

        return _on_partial

    def _queue_start(self, _frame: VADUserStartedSpeakingFrame) -> None:
        initial = bytes(self._tap_pcm) if (self._tap_active and self._tap_pcm) else bytes(self._rolling)
        if self._tap_active and self._tap_pcm:
            self.cancel_tap_turn()
        self._rolling.clear()
        turn: _CudaTurn | None = None

        def _on_partial(text: str):
            if turn is None or turn.stopped:
                return None
            shown = fix_entity_names((text or "").strip(), self._vocabulary())
            if shown:
                return self.push_frame(InterimTranscriptionFrame(shown, self._user_id, time_now_iso8601(), result=None))
            return None

        session = self._provider.session(_on_partial)
        turn = _CudaTurn(session=session, pcm=bytearray(initial))
        self._q_turn = turn
        if initial:
            self._queue_audio(turn, initial)

    def _queue_stop(self, frame: VADUserStoppedSpeakingFrame) -> None:
        turn, self._q_turn = self._q_turn, None
        speech_end_at = getattr(frame, "vad_stopped_at", None) or time.monotonic()
        if turn is None:
            if not self._tap_active:
                return
            pcm = bytes(self._tap_pcm)
            self.cancel_tap_turn()
            if len(pcm) < MIN_FINAL_S * BYTES_PER_S:
                return
            session = self._provider.session(None)
            turn = _CudaTurn(session=session, pcm=bytearray(pcm), stopped=True, speech_end_at=speech_end_at)
            self._spawn(self._finish_tap(turn, pcm))
            return
        self.cancel_tap_turn()
        turn.stopped = True
        turn.speech_end_at = speech_end_at
        pcm = bytes(turn.pcm)
        if self._on_turn_audio is not None and pcm:
            try:
                self._on_turn_audio(pcm)
            except Exception as exc:  # noqa: BLE001
                log.warning("turn audio callback failed: %s", exc)
        self._spawn(self._run_final(turn, pcm))

    async def _finish_tap(self, turn: _CudaTurn, pcm: bytes) -> None:
        with suppress(Exception):
            await turn.session.feed(pcm)
        await self._run_final(turn, pcm)

    async def _run_final(self, turn: _CudaTurn, pcm: bytes) -> None:
        if turn.pending is not None:
            await turn.pending
        if len(pcm) < MIN_FINAL_S * BYTES_PER_S:
            with suppress(Exception):
                await turn.session.cancel()
            return
        started = time.monotonic()
        try:
            text = (await turn.session.finish() or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("cuda streaming stt final failed: %s", exc)
            return
        text = fix_entity_names(text, self._vocabulary())
        log.info("stt_final_ms=%d", round((time.monotonic() - started) * 1000))
        log.info("stt_engine=%s reason=%s", getattr(self._provider, "kind", "cuda"), "stream" if text else "empty")
        await self.emit_stt_usage_metrics()
        self.request_finalize()
        self.confirm_finalize()
        final = TranscriptionFrame(text, self._user_id, time_now_iso8601())
        final.vad_stopped_at = turn.speech_end_at
        await self.push_frame(final)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, EndFrame):
            await self._settle_tasks()
        try:
            await super().process_frame(frame, direction)
        finally:
            if isinstance(frame, InputAudioRawFrame):
                self.last_audio_at = time.monotonic()

    async def run_stt(self, audio: bytes):
        yield None

    async def _settle_tasks(self) -> None:
        if self._tasks:
            await asyncio.wait(set(self._tasks), timeout=5.0)

    def _drop_turns(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._q_turn is not None:
            turn, self._q_turn = self._q_turn, None
            turn.stopped = True
            sess = turn.session
            with suppress(Exception):
                asyncio.ensure_future(sess.cancel())
        self._rolling.clear()
        self.cancel_tap_turn()

    def _vocabulary(self) -> list[str]:
        src = self._vocabulary_source
        try:
            return list(src() if callable(src) else src or ())
        except Exception:  # noqa: BLE001
            return []


__all__ = ["CudaStreamingSTTService"]