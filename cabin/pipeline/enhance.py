"""Quail Voice Focus enhancement for the VAD decision.

The enhanced copy only decides speech or no speech; the recogniser keeps the raw microphone audio.
The ai-coustics processor works on fixed blocks and delays its output, so ``BlockStream`` turns it
into a stream that accepts any buffer size and returns the same number of samples.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

try:
    from pipecat.processors.frame_processor import FrameProcessor as _BaseFrameProcessor
except ImportError:  # pragma: no cover
    class _BaseFrameProcessor:
        def __init__(self, **_kwargs) -> None:
            pass

log = logging.getLogger("pipeline.enhance")

QUAIL_MODEL_ID = "quail-vf-2.3-s-16khz"


class BlockStream:
    """Feeds ``process_block`` fixed-size blocks from arbitrary-size input.

    The output is the block output delayed by ``block_size - 1`` samples, which is the least delay
    that always has enough processed samples ready: ``process(x)`` returns ``len(x)`` samples.
    """

    def __init__(self, block_size: int, process_block: Callable[[np.ndarray], np.ndarray]) -> None:
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self._fn = process_block
        self.reset()

    def reset(self) -> None:
        self._pending = np.zeros(0, np.float32)
        self._ready = np.zeros(self.block_size - 1, np.float32)

    def process(self, samples: np.ndarray) -> np.ndarray:
        n, size = len(samples), self.block_size
        buf = np.concatenate([self._pending, np.asarray(samples, np.float32)])
        whole = len(buf) // size
        blocks = [np.asarray(self._fn(buf[i * size:(i + 1) * size]), np.float32) for i in range(whole)]
        self._pending = buf[whole * size:]
        ready = np.concatenate([self._ready, *blocks])
        self._ready = ready[n:]
        return ready[:n]


def pcm_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def float_to_pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


class QuailEnhancer:
    """One Voice Focus processor per audio stream; the model is loaded once and shared.

    ``configure`` starts a stream at a sample rate, ``reset`` clears the processor's state (stream
    interrupted or restarted), ``process`` takes int16 PCM and returns int16 PCM of the same length.
    ai-coustics telemetry is switched off per processor.
    """

    def __init__(self, license_key: str, model_dir: Path | str, model_id: str = QUAIL_MODEL_ID) -> None:
        if not license_key:
            raise ValueError("AIC_SDK_LICENSE is not set")
        self._license = license_key
        self._model_dir = Path(model_dir).expanduser()
        self._model_id = model_id
        self._model = None
        self._processor = None
        self._stream: BlockStream | None = None

    def _load(self):
        if self._model is None:
            from aic_sdk import Model
            self._model_dir.mkdir(parents=True, exist_ok=True)
            self._model = Model.from_file(Model.download(self._model_id, str(self._model_dir)))
        return self._model

    def configure(self, sample_rate: int) -> None:
        from aic_sdk import OtelConfig, Processor, ProcessorConfig
        model = self._load()
        block = model.get_optimal_block_size(sample_rate)
        config = ProcessorConfig(sample_rate=sample_rate, block_size=block)
        self._processor = Processor(model, self._license, config, OtelConfig(enable=False))
        self._stream = BlockStream(block, self._processor.process)
        log.info("quail enhancer ready: %s, %d Hz, block %d", self._model_id, sample_rate, block)

    def process(self, pcm: bytes) -> bytes:
        if self._stream is None:
            raise RuntimeError("configure() has not been called")
        return float_to_pcm(self._stream.process(pcm_to_float(pcm)))

    def reset(self) -> None:
        if self._processor is not None:
            self._processor.get_context().reset()
        if self._stream is not None:
            self._stream.reset()


DEFAULT_ENHANCE_MODEL_ID = QUAIL_MODEL_ID


class AICEnhanceProcessor(_BaseFrameProcessor):
    """Pipeline FrameProcessor applying ai-coustics ``AICFilter`` right before STT.

    Runs after raw-audio VAD and ``EchoGate`` so neither VAD prediction delay nor echo
    thresholds are perturbed, preserves ``playback_db``, flushes one padded block on manual
    stop / end-of-stream, and degrades cleanly to raw passthrough if the SDK filter cannot start.
    """

    def __init__(
        self,
        *,
        license_key: str,
        model_id: str = DEFAULT_ENHANCE_MODEL_ID,
        model_download_dir: Path | str | None = None,
        enhancement_level: float | None = None,
        filter_factory: Callable | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._license_key = license_key
        self._model_id = model_id
        self._model_dir = Path(model_download_dir).expanduser() if model_download_dir else None
        self._enhancement_level = enhancement_level
        self._filter_factory = filter_factory
        self._filter = None
        self._ready = False
        self._failed = False
        self._sample_rate = 16000
        self._channels = 1

    async def _start_filter(self, sample_rate: int) -> None:
        if self._ready or self._failed:
            return
        if not self._license_key and self._filter_factory is None:
            self._failed = True
            return
        try:
            if self._filter_factory is not None:
                flt = self._filter_factory(
                    license_key=self._license_key,
                    model_id=self._model_id,
                    model_download_dir=self._model_dir,
                    enhancement_level=self._enhancement_level,
                )
            else:
                from pipecat.audio.filters.aic_filter import AICFilter
                flt = AICFilter(
                    license_key=self._license_key,
                    model_id=self._model_id,
                    model_download_dir=self._model_dir,
                    enhancement_level=self._enhancement_level,
                )
            await flt.start(sample_rate)
            self._filter = flt
            self._ready = bool(getattr(flt, "_aic_ready", True))
            if not self._ready:
                self._failed = True
                log.warning("AICEnhanceProcessor filter not ready; passing raw audio through")
        except Exception as exc:  # noqa: BLE001
            self._failed = True
            self._filter = None
            log.warning("AICEnhanceProcessor unavailable (%s); passing raw audio through", exc)

    async def _stop_filter(self) -> None:
        flt, self._filter, self._ready = self._filter, None, False
        if flt is not None:
            try:
                await flt.stop()
            except Exception as exc:  # noqa: BLE001
                log.debug("AICEnhanceProcessor stop ignored: %s", exc)

    async def _flush_tail(self, direction) -> None:
        if not self._ready or self._filter is None:
            return
        from pipecat.frames.frames import InputAudioRawFrame
        n_samples = max(1, int(getattr(self._filter, "_frames_per_block", 240) or 240))
        silence = b"\x00" * (n_samples * 2)
        try:
            out = await self._filter.flush_tail() if hasattr(self._filter, "flush_tail") else await self._filter.filter(silence)
        except Exception:  # noqa: BLE001
            return
        if out:
            await self.push_frame(
                InputAudioRawFrame(audio=out, sample_rate=self._sample_rate, num_channels=self._channels),
                direction,
            )

    async def process_frame(self, frame, direction) -> None:
        from pipecat.frames.frames import (
            CancelFrame,
            EndFrame,
            FilterControlFrame,
            InputAudioRawFrame,
            StartFrame,
            VADUserStoppedSpeakingFrame,
        )

        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._sample_rate = getattr(frame, "audio_in_sample_rate", None) or 16000
            await self._start_filter(self._sample_rate)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, FilterControlFrame):
            if self._filter is not None:
                await self._filter.process_frame(frame)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if getattr(frame, "stop_secs", None) == 0.0 or hasattr(self._filter, "flush_tail"):
                await self._flush_tail(direction)
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, (EndFrame, CancelFrame)):
            if isinstance(frame, EndFrame):
                await self._flush_tail(direction)
            await self._stop_filter()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InputAudioRawFrame):
            self._sample_rate = frame.sample_rate
            self._channels = frame.num_channels
            if self._ready and self._filter is not None:
                playback_db = getattr(frame, "playback_db", None)
                try:
                    enhanced = await self._filter.filter(frame.audio)
                except Exception as exc:  # noqa: BLE001
                    log.warning("AICEnhanceProcessor filter failed (%s); falling back to raw audio", exc)
                    self._ready = False
                    self._failed = True
                else:
                    if enhanced:
                        out = InputAudioRawFrame(
                            audio=enhanced,
                            sample_rate=frame.sample_rate,
                            num_channels=frame.num_channels,
                        )
                        out.playback_db = playback_db
                        await self.push_frame(out, direction)
                    return
        await self.push_frame(frame, direction)


class StreamingFilter:
    """One CPU denoiser per audio stream."""
    def __init__(self, model):
        self.stream = model.new_stream()
        self.enabled = True

    async def start(self, sample_rate):
        self.rate = sample_rate

    async def stop(self):
        self.stream.reset()

    async def process_frame(self, frame):
        if hasattr(frame, "enable"):
            self.enabled = frame.enable
            self.stream.reset()

    async def filter(self, audio):
        if not self.enabled:
            return audio
        return float_to_pcm(self.stream.process(pcm_to_float(audio), sr=self.rate))

    async def flush_tail(self):
        try:
            return float_to_pcm(self.stream.flush()) if self.enabled else b""
        finally:
            self.stream.reset()
