"""VAD analyzers for the pipeline front end.

``EnhancedVADAnalyzer`` makes the speech decision on an enhanced copy of the audio while the frames
that flow through the pipeline are never touched, so the recogniser downstream hears the raw microphone.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection

from .enhance import pcm_to_float

SILERO_WINDOW = 512
SAMPLE_RATE = 16000


class Enhancer(Protocol):
    def configure(self, sample_rate: int) -> None: ...
    def process(self, pcm: bytes) -> bytes: ...
    def reset(self) -> None: ...


class ResettableVAD(VADAnalyzer):
    """A VAD analyzer whose detector state and speech state can be cleared between streams."""

    def _reset_detector(self) -> None:
        """Clear the model or enhancer state."""

    def reset(self) -> None:
        self._reset_detector()
        self._vad_buffer = b""
        if self.sample_rate:
            self.set_params(self._params)      # speech state back to quiet


class SileroOnnxVADAnalyzer(ResettableVAD):
    """Silero through the DriveOS ONNX wrapper and the model path the legacy front end resolves."""

    def __init__(self, *, model_path: Path | None = None, params: VADParams | None = None) -> None:
        super().__init__(sample_rate=SAMPLE_RATE, params=params)
        from driveos.voice.silero_vad import _SileroOnnx

        from ..providers.turn import _paths
        self._model = _SileroOnnx(_SileroOnnx.load(model_path or _paths()[0]))

    def set_sample_rate(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Silero VAD runs at {SAMPLE_RATE} Hz, got {sample_rate}")
        super().set_sample_rate(sample_rate)

    def num_frames_required(self) -> int:
        return SILERO_WINDOW

    def voice_confidence(self, buffer: bytes) -> float:
        return self._model(pcm_to_float(buffer))

    def _reset_detector(self) -> None:
        self._model.reset_states()


class EnhancedVADAnalyzer(ResettableVAD):
    """Runs ``inner`` on enhanced audio; the audio frames in the pipeline stay raw.

    The base class cuts the stream into ``inner.num_frames_required()`` windows; each window is
    enhanced and scored by ``inner.voice_confidence``. Speech start and stop timing comes from this
    analyzer's own ``VADParams``.
    """

    def __init__(self, inner: VADAnalyzer, enhancer: Enhancer, *, params: VADParams | None = None) -> None:
        super().__init__(params=params or inner.params)
        self._inner = inner
        self._enhancer = enhancer

    def set_sample_rate(self, sample_rate: int) -> None:
        self._inner.set_sample_rate(sample_rate)
        self._enhancer.configure(sample_rate)          # a new stream gets a fresh processor
        super().set_sample_rate(sample_rate)

    def num_frames_required(self) -> int:
        return self._inner.num_frames_required()

    def voice_confidence(self, buffer: bytes) -> float:
        return self._inner.voice_confidence(self._enhancer.process(buffer))

    def _reset_detector(self) -> None:
        self._enhancer.reset()
        if isinstance(self._inner, ResettableVAD):
            self._inner._reset_detector()

    async def cleanup(self) -> None:
        await self._inner.cleanup()
        await super().cleanup()


class FrontendVADProcessor(VADProcessor):
    """``VADProcessor`` that clears the analyzer when the stream is cancelled or ends, and stamps each
    speech stop with the clock time of the VAD decision (``frame.vad_stopped_at``)."""

    def __init__(self, *, vad_analyzer: VADAnalyzer, clock: Callable[[], float] = time.monotonic, **kwargs) -> None:
        super().__init__(vad_analyzer=vad_analyzer, **kwargs)
        self._analyzer = vad_analyzer
        self._clock = clock

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, VADUserStoppedSpeakingFrame) and getattr(frame, "vad_stopped_at", None) is None:
            frame.vad_stopped_at = self._clock()
        await super().push_frame(frame, direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, (CancelFrame, EndFrame)):
            if isinstance(self._analyzer, ResettableVAD):
                self._analyzer.reset()          # before the base class tears the pipeline down
            else:
                ctx = getattr(self._analyzer, "_vad_ctx", None)
                if ctx is not None:
                    ctx.reset()
        await super().process_frame(frame, direction)


class ResettableAICVADAnalyzer(ResettableVAD):
    """Wraps Pipecat's ``AICQuailVADAnalyzer`` so stream resets clear ``aic_sdk.VadContext``."""

    def __init__(self, *, inner=None, **kwargs) -> None:
        if inner is None:
            from pipecat.audio.vad.aic_quail_vad import AICQuailVADAnalyzer
            inner = AICQuailVADAnalyzer(**kwargs)
        self._inner = inner
        self._vad_ctx = getattr(inner, "_vad_ctx", None)
        super().__init__(sample_rate=getattr(inner, "sample_rate", None) or SAMPLE_RATE, params=inner.params)

    def set_sample_rate(self, sample_rate: int) -> None:
        self._inner.set_sample_rate(sample_rate)
        self._vad_ctx = getattr(self._inner, "_vad_ctx", None)
        super().set_sample_rate(sample_rate)

    def num_frames_required(self) -> int:
        return self._inner.num_frames_required()

    def voice_confidence(self, buffer: bytes) -> float:
        return self._inner.voice_confidence(buffer)

    def _reset_detector(self) -> None:
        ctx = self._vad_ctx or getattr(self._inner, "_vad_ctx", None)
        if ctx is not None:
            ctx.reset()

    async def cleanup(self) -> None:
        await self._inner.cleanup()
        await super().cleanup()


__all__ = [
    "EnhancedVADAnalyzer",
    "Enhancer",
    "FrontendVADProcessor",
    "ResettableAICVADAnalyzer",
    "ResettableVAD",
    "SileroOnnxVADAnalyzer",
]


class IssenAnalyzer(ResettableVAD):
    """Single-stream quantized model using the upstream CPU wrapper."""
    def __init__(self, path, params):
        from issen_vad import IssenVad
        from driveos.voice.smart_turn import SmartTurnAnalyzer
        from ..providers.turn import _paths
        from collections import deque
        self._audio = deque(maxlen=200)
        self._turn = SmartTurnAnalyzer(_paths()[1])
        self._turn.probability(pcm_to_float(bytes(16000)))
        super().__init__(sample_rate=SAMPLE_RATE, params=params)
        self.detector = IssenVad(str(path))
        if self.detector._session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU execution required")

    def num_frames_required(self):
        return 640

    def voice_confidence(self, buffer):
        from pipecat.audio.vad.vad_analyzer import VADState

        samples = pcm_to_float(buffer)
        confidence = float(self.detector.speech_probability(samples))
        if self._vad_state == VADState.QUIET:
            self._audio.clear()
        self._audio.append(samples)
        # On the sixth quiet hop Smart Turn may shorten, never extend, the endpoint.
        limit = max(1, round(self._params.stop_secs / .04))
        self._vad_stop_frames = limit
        if (limit > 6 and self._vad_stopping_count == 5
                and confidence < self._params.confidence):
            import numpy as np
            try:
                if self._turn.probability(np.concatenate(self._audio)) > .5:
                    self._vad_stop_frames = 6
            except Exception:
                # Keep the configured endpoint if the optional classifier fails.
                self._vad_stop_frames = limit
        return confidence

    def _reset_detector(self):
        self._audio.clear()
        self.detector.reset_states()
