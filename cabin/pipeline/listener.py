"""The listening half of the engine as a Pipecat pipeline.

    engine mic audio -> EngineAudioSource -> VAD -> Nemotron STT -> wake gate -> EngineBridge -> engine

The engine keeps reasoning, speech, the UI and tracing; the bridge turns pipeline frames into a few
engine calls (``ListenerEngine``).
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from typing import Protocol

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from ..config import Settings
from ..telemetry import otel
from .echo import EchoGate
from .frontend import aic_config_summary, build_frontend
from .stt_parakeet_service import ParakeetCppSTTService
from .stt_transcribe import TranscribeCppSTTService
from .voice_hint import VoiceHintTap, trt_hint_sender
from .wake_gate import WakeDetectedFrame, WakeRejectedFrame

log = logging.getLogger("pipeline.listener")

SAMPLE_RATE = 16000
# A turn whose final text never arrives (empty transcript, recogniser error) returns to idle after this.
FINAL_TIMEOUT_S = 3.0
START_TIMEOUT_S = 60.0
# No audio frame processed for this long while the microphone keeps feeding: the pipeline is stuck.
WATCHDOG_S = 5.0
MIC_GAP_S = 1.0
HEARTBEAT_PERIOD_S = 1.0
HEARTBEAT_MONITOR_S = 5.0
DEFAULT_SHORT_NOISE_GUARD_S = 0.85

_SAFETY_CONTROL_VERBS = frozenset({"stop", "cancel", "abort", "mute", "pause", "resume"})
_SHORT_NOISE_FILLERS = frozenset({
    "oh", "uh", "um", "ah", "hm", "hmm", "mm", "mhm", "huh", "hey",
    "ok", "okay", "yeah", "yep", "nah", "perfect", "good", "thanks", "hi",
})


def _estimate_syllables(word: str) -> int:
    groups = re.findall(r"[aeiouy]+", word.lower())
    return max(1 if word else 0, len(groups))


def is_short_noise_turn(
    text: str,
    speech_s: float | None,
    *,
    active_confirmation: bool = False,
    min_speech_s: float = DEFAULT_SHORT_NOISE_GUARD_S,
) -> bool:
    """Return True when a transcript looks like brief AICQuailVAD ambient noise rather than a command."""
    if len(re.sub(r"[^\w]", "", text or "")) < 2:
        return True
    if active_confirmation or speech_s is None or speech_s >= min_speech_s:
        return False
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    if len(words) != 1:
        return False
    word = words[0]
    if word in _SAFETY_CONTROL_VERBS:
        return False
    return word in _SHORT_NOISE_FILLERS or _estimate_syllables(word) <= 1


class ListenerEngine(Protocol):
    """What the bridge needs from the engine."""

    state: str
    handsfree: bool
    barge_in: bool
    voice_ok: bool

    def emit(self, kind: str, value: object) -> None: ...
    def wake_required(self) -> bool: ...
    def voice_opens_turn(self) -> bool: ...
    def voice_barges_in(self) -> bool: ...
    def voice_started(self) -> None: ...      # the driver began speaking while idle or listening
    def voice_stopped(self) -> None: ...      # speech ended; the text is on its way
    def voice_barge_in(self) -> None: ...     # the driver spoke over the assistant
    def voice_respond(self, text: str) -> bool | None: ...   # False when the text was not used
    def accepting_turns(self) -> bool: ...    # speech now could start a turn the engine can use
    def voice_dropped(self) -> None: ...      # nothing to answer; back to idle
    # Optional, for an engine that pauses its reply while it checks what the speech over it was:
    #   barge_holding: bool; voice_barge_stopped(); voice_barge_final(text, audio_s) -> bool


class EngineAudioSource(FrameProcessor):
    """Entry point for PCM16 16 kHz mono bytes pushed from the engine (any thread)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[tuple[bytes, float | None]] = asyncio.Queue()
        self._pump: asyncio.Task | None = None

    def push_pcm(self, pcm: bytes, playback_db: float | None = None) -> None:
        """``playback_db`` is the assistant's output level while it is audible, else None."""
        loop = self._loop
        if loop is not None and pcm:
            loop.call_soon_threadsafe(self._queue.put_nowait, (pcm, playback_db))

    async def drain(self) -> None:
        """Return once every byte queued so far has entered the pipeline."""
        if self._pump is not None and not self._pump.done():
            await self._queue.join()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._loop = asyncio.get_running_loop()
            await self.push_frame(frame, direction)
            self._pump = asyncio.create_task(self._run())
            return
        if isinstance(frame, (EndFrame, CancelFrame)) and self._pump is not None:
            if isinstance(frame, EndFrame):
                await self.drain()
            self._pump.cancel()
            self._pump = None
        await self.push_frame(frame, direction)

    async def _run(self) -> None:
        while True:
            pcm, playback_db = await self._queue.get()
            try:
                frame = InputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1)
                frame.playback_db = playback_db                      # read by EchoGate
                await self.push_frame(frame)
            except Exception:                                        # noqa: BLE001
                log.exception("audio source push failed")
            finally:
                self._queue.task_done()


class EngineBridge(FrameProcessor):
    """Last processor: turns speech and transcript frames into engine calls."""

    def __init__(self, engine: ListenerEngine, *, final_timeout_s: float = FINAL_TIMEOUT_S,
                 short_noise_guard_s: float = 0.0, clock=time.monotonic,
                 on_dropped: Callable[[], None] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._engine = engine
        self._on_dropped = on_dropped
        self._final_timeout_s = final_timeout_s
        self._short_noise_guard_s = max(0.0, float(short_noise_guard_s))
        self._clock = clock
        self._stopped_at: float | None = None
        self._speech_end_at: float | None = None
        self._timeout: asyncio.Task | None = None
        self.last_final_ms: float | None = None
        self.last_speech_end_ms: float | None = None
        self.vad_stop_at: float | None = None        # VAD stop of the turn being answered, read by the speaker
        self._speech_start_at: float | None = None
        self._speech_s: float | None = None          # length of the last speech, for the false-interruption rule

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        try:
            await self._handle(frame)
        except Exception:                                            # noqa: BLE001
            log.exception("engine bridge failed on %s", type(frame).__name__)
        if isinstance(frame, (EndFrame, CancelFrame)):
            self._cancel_timeout()
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)

    async def _handle(self, frame: Frame) -> None:
        eng = self._engine
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._cancel_timeout()
            self._speech_start_at = self._clock()
            self._on_speech_start()
        elif isinstance(frame, InterimTranscriptionFrame):
            if eng.state == "listening":
                eng.emit("user", {"text": frame.text, "partial": True})
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._speech_start_at is not None:
                self._speech_s = self._clock() - self._speech_start_at
                self._speech_start_at = None
            if getattr(eng, "barge_holding", False):
                eng.voice_barge_stopped()
            elif eng.state == "listening":
                self._stopped_at = self._clock()
                self._speech_end_at = getattr(frame, "vad_stopped_at", None) or self._stopped_at
                eng.voice_stopped()
                self._arm_timeout()
        elif isinstance(frame, TranscriptionFrame):
            self._on_final(frame.text, frame)
        elif isinstance(frame, WakeRejectedFrame):
            self._drop()
        elif isinstance(frame, WakeDetectedFrame) and not frame.text:
            self._drop()

    def take_speech_end(self) -> float | None:
        """The VAD stop time of the turn now being answered; returned once, then forgotten."""
        at, self.vad_stop_at = self.vad_stop_at, None
        return at

    def _on_speech_start(self) -> None:
        eng = self._engine
        self.vad_stop_at = None
        if eng.state == "idle":
            if eng.voice_opens_turn():
                eng.voice_started()
        elif eng.state == "listening":
            eng.voice_started()
        elif eng.state in ("thinking", "speaking") and eng.voice_barges_in():
            eng.voice_barge_in()

    def _on_final(self, text: str, frame: Frame | None = None) -> None:
        self._cancel_timeout()
        if self._speech_end_at is None:
            self._speech_end_at = getattr(frame, "vad_stopped_at", None)   # the text got here before the stop
        if self._stopped_at is not None:
            self.last_final_ms = (self._clock() - self._stopped_at) * 1000
            log.info("vad_stop_to_final_text_ms=%d", round(self.last_final_ms))
            self._stopped_at = None
        if self._speech_end_at is not None:
            self.vad_stop_at = self._speech_end_at
            self.last_speech_end_ms = (self._clock() - self._speech_end_at) * 1000
            log.info("speech_end_to_final_text_ms=%d", round(self.last_speech_end_ms))
            self._speech_end_at = None
        state = self._engine.state
        if getattr(self._engine, "barge_holding", False):
            used = bool(self._engine.voice_barge_final(text, self._speech_s))
            log.info("listener final during a paused reply state=%s handled=%s text_len=%d", state, used, len(text))
            if used:
                return
        if len(re.sub(r"[^\w]", "", text)) < 2:
            self._dropped()
            used = False
        elif self._short_noise_guard_s > 0:
            orch = getattr(self._engine, "orchestrator", None)
            broker = getattr(orch, "broker", None) if orch is not None else None
            active_confirmation = bool(
                getattr(self._engine, "awaiting_confirmation", False)
                or getattr(self._engine, "wake_active", False)
                or (broker is not None and getattr(broker, "pending", None))
            )
            if is_short_noise_turn(
                text,
                self._speech_s,
                active_confirmation=active_confirmation,
                min_speech_s=self._short_noise_guard_s,
            ):
                log.info("dropped short AIC noise turn (%s s): %r", round(self._speech_s or 0.0, 2), text)
                self._dropped()
                used = False
            else:
                used = self._engine.voice_respond(text) is not False
        else:
            used = self._engine.voice_respond(text) is not False
        log.info("listener final state=%s used=%s text_len=%d", state, used, len(text))

    def _drop(self) -> None:
        self._cancel_timeout()
        self._stopped_at = self._speech_end_at = None
        if getattr(self._engine, "barge_holding", False):
            self._engine.voice_barge_final("", self._speech_s)      # not for us: the paused reply continues
            self._notify_dropped()
            return
        self._dropped()

    def _dropped(self) -> None:
        self._engine.voice_dropped()
        self._notify_dropped()

    def _notify_dropped(self) -> None:
        if self._on_dropped is None:
            return
        try:
            self._on_dropped()
        except Exception:
            log.exception("dropped-utterance callback failed")

    def _arm_timeout(self) -> None:
        self._cancel_timeout()
        self._timeout = asyncio.create_task(self._expire())

    def _cancel_timeout(self) -> None:
        if self._timeout is not None and self._timeout is not asyncio.current_task():
            self._timeout.cancel()
        self._timeout = None

    async def _expire(self) -> None:
        await asyncio.sleep(self._final_timeout_s)
        self._timeout = None
        self._stopped_at = self._speech_end_at = None
        log.info("no final transcript within %.1fs", self._final_timeout_s)
        self._dropped()


class ErrorLogger(BaseObserver):
    """Logs every ErrorFrame with the processor that raised it."""

    async def on_push_frame(self, data: FramePushed) -> None:
        if isinstance(data.frame, ErrorFrame):
            log.error("pipeline error from %s: %s", getattr(data.source, "name", data.source), data.frame.error)


class Listener:
    def __init__(self, source: EngineAudioSource, bridge: EngineBridge,
                 stt: TranscribeCppSTTService | ParakeetCppSTTService,
                 worker: PipelineWorker, *, watchdog_s: float = WATCHDOG_S,
                 on_failure: Callable[[Listener], None] | None = None,
                 echo_gate: EchoGate | None = None, clock=time.monotonic) -> None:
        self.source, self.bridge, self.stt, self.worker = source, bridge, stt, worker
        self.echo_gate = echo_gate
        self._runner: WorkerRunner | None = None
        self._run_task: asyncio.Task | None = None
        self._watchdog_s = watchdog_s
        self._on_failure = on_failure
        self._clock = clock
        self._watchdog: asyncio.Task | None = None
        self._last_push: float | None = None
        self._streak_since = 0.0
        self.failed = False

        @worker.event_handler("on_heartbeat_timeout")
        async def _heartbeat(_worker):
            log.error("listener pipeline heartbeat missed for %.0fs", HEARTBEAT_MONITOR_S)

    async def start(self, timeout: float = START_TIMEOUT_S) -> bool:
        """Start the pipeline; False (and nothing left running) when the recogniser could not load."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def _started(worker, frame):
            started.set()

        self._runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        await self._runner.add_workers(self.worker)
        self._run_task = asyncio.create_task(self._run())
        try:
            await asyncio.wait_for(started.wait(), timeout)
        except asyncio.TimeoutError:
            log.error("listener pipeline did not start within %.0fs", timeout)
        if not self.stt.ready:
            log.error("Pipeline STT unavailable (%s)", self.stt.load_error or "pipeline did not start")
            await self.stop()
            return False
        if self._watchdog_s > 0:
            self._watchdog = asyncio.create_task(self._watch())
        return True

    async def _watch(self) -> None:
        """Fail the listener when the microphone keeps feeding but no audio frame gets processed."""
        tick = min(1.0, self._watchdog_s / 4)
        while True:
            await asyncio.sleep(tick)
            now = self._clock()
            if self._last_push is None or now - self._last_push > MIC_GAP_S:
                continue
            processed = max(self.stt.last_audio_at or 0.0, self._streak_since)
            if self._last_push - processed > self._watchdog_s:     # audio kept arriving, none was processed
                log.error("listener stalled: no audio processed for %.1fs while the microphone is feeding",
                          self._last_push - processed)
                self.failed = True
                if self._on_failure is not None:
                    self._on_failure(self)
                return

    async def _run(self) -> None:
        try:
            await self._runner.run()
        except asyncio.CancelledError:
            raise
        except Exception:                                            # noqa: BLE001
            log.exception("listener pipeline crashed")

    def push_pcm(self, pcm: bytes, playback_db: float | None = None) -> None:
        now = self._clock()
        if self._last_push is None or now - self._last_push > MIC_GAP_S:
            self._streak_since = now
        self._last_push = now
        self.source.push_pcm(pcm, playback_db)

    def begin_tap_listen(self) -> None:
        fn = getattr(self.stt, "start_tap_turn", None)
        if callable(fn):
            fn()

    def cancel_tap_listen(self) -> None:
        fn = getattr(self.stt, "cancel_tap_turn", None)
        if callable(fn):
            fn()

    def has_tap_audio(self) -> bool:
        fn = getattr(self.stt, "has_tap_audio", None)
        return bool(fn()) if callable(fn) else False

    def end_utterance(self) -> None:
        """Finish the utterance in progress now (tap to stop)."""
        if self.echo_gate is not None:
            self.echo_gate.clear_pending()
        asyncio.ensure_future(self.worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.0)))

    async def stop(self) -> None:
        watchdog, self._watchdog = self._watchdog, None
        if watchdog is not None and watchdog is not asyncio.current_task():
            watchdog.cancel()
        task, self._run_task = self._run_task, None
        if task is None:
            return
        try:
            await asyncio.wait_for(self.source.drain(), 1.0)
            await self.worker.stop_when_done()
            await asyncio.wait_for(task, 5.0)
        except Exception:                                            # noqa: BLE001
            task.cancel()
            try:
                await self.worker.cancel()
            except Exception:                                        # noqa: BLE001
                pass


def build_listener(settings: Settings, engine: ListenerEngine, *,
                   stt: TranscribeCppSTTService | ParakeetCppSTTService | None = None,
                   stt_provider: object | None = None,
                   final_timeout_s: float = FINAL_TIMEOUT_S, fallback: Callable[[bytes], str] | None = None,
                   on_failure: Callable[[Listener], None] | None = None,
                   on_turn_audio: Callable[[bytes], object] | None = None,
                   on_tyto_window: Callable[[object, float], object] | None = None) -> Listener | None:
    """Assemble the pipeline, or return None (with the reason logged) when it cannot be built.

    ``fallback`` (``pcm16 -> text``) serves as the primary recogniser when ``STT_PROVIDER=parakeet`` (or when no
    Nemotron model is configured), and otherwise backs up Nemotron when it lags, errors or the SoC is hot;
    ``on_failure`` is called when the listener watchdog finds the pipeline stuck."""
    try:
        policy = settings.stt_fallback()
        pref = settings.get("STT_PROVIDER", "auto").strip().lower()

        def _parakeet_primary():
            return ParakeetCppSTTService(
                fallback,
                vocabulary=_vocabulary,
                parakeet_partials=policy["parakeet_partials"],
                on_turn_audio=on_turn_audio,
            )

        if stt is None:
            if (
                pref in ("cuda_cohere", "cuda_nemotron")
                and stt_provider is not None
                and getattr(stt_provider, "_base_url", None)
            ):
                from .stt_cuda_service import CudaStreamingSTTService

                stt = CudaStreamingSTTService(
                    stt_provider,
                    vocabulary=_vocabulary,
                    on_turn_audio=on_turn_audio,
                )
            elif pref in ("parakeet", "cuda_cohere", "cuda_nemotron") and fallback is not None:
                stt = _parakeet_primary()
            else:
                stt = TranscribeCppSTTService.from_settings(settings, vocabulary=_vocabulary)
                if stt is None and fallback is not None:
                    stt = _parakeet_primary()
        if stt is None:
            log.error("VOICE_PIPELINE=pipecat needs NEMOTRON_MODEL, CUDA STT, or Parakeet; using the legacy listener")
            return None
        if on_turn_audio is not None and hasattr(stt, "_on_turn_audio"):
            stt._on_turn_audio = on_turn_audio
        if fallback is not None and hasattr(stt, "set_fallback"):
            stt.set_fallback(fallback, _thermal_hot(engine, policy["thermal_level"]))
        fe_kwargs: dict = {"wake_required": engine.wake_required}
        if on_tyto_window is not None:
            fe_kwargs["on_tyto_window"] = on_tyto_window
            fe_kwargs["thermal_flags"] = getattr(engine, "thermal_flags", None)
        front = build_frontend(settings, **fe_kwargs)
        aic = aic_config_summary(settings)
        noise_guard_s = settings.num("AIC_SHORT_NOISE_GUARD_S", DEFAULT_SHORT_NOISE_GUARD_S) if aic["aic_enabled"] else 0.0
        hint = trt_hint_sender(settings)
        hint_tap = VoiceHintTap(hint) if hint is not None else None
        source, bridge = EngineAudioSource(), EngineBridge(engine, final_timeout_s=final_timeout_s,
                                                           short_noise_guard_s=noise_guard_s,
                                                           on_dropped=hint_tap.release if hint_tap else None)
        gate = EchoGate(accepting=getattr(engine, "accepting_turns", None),
                        sensitivity=settings.num("VAD_SENSITIVITY", 0.6))
        if settings.flag("DRIVER_BARGE_GATE", False) and settings.get("TALK_MODE") != "ptt":
            gate.enable_direction(settings)
        pipeline = Pipeline([source, *front.before_stt, gate, *([hint_tap] if hint_tap else []), *front.pre_stt_enhance, stt, *front.after_stt, bridge])
        params = PipelineParams(audio_in_sample_rate=SAMPLE_RATE, enable_metrics=False, enable_heartbeats=True,
                                heartbeats_period_secs=HEARTBEAT_PERIOD_S, heartbeats_monitor_secs=HEARTBEAT_MONITOR_S)
        worker = PipelineWorker(pipeline, params=params, observers=[ErrorLogger(), *front.observers], cancel_on_idle_timeout=False,
                              **otel.worker_kwargs("listener"))
        otel.attach(worker, "listener")
    except Exception:                                                # noqa: BLE001
        log.exception("could not build the Pipecat listener; using the legacy listener")
        return None
    return Listener(source, bridge, stt, worker, watchdog_s=policy["watchdog_s"], on_failure=on_failure, echo_gate=gate)


def _thermal_hot(engine, level: int) -> Callable[[], bool] | None:
    """True while the engine has shed at least ``level`` thermal steps; None when that is switched off."""
    if level <= 0 or not hasattr(engine, "thermal_flags"):
        return None
    from ..thermal import thermal_level
    return lambda: thermal_level(engine.thermal_flags) >= level


def _vocabulary() -> list[str]:
    from .. import frontend
    return frontend.vocabulary_provider()
