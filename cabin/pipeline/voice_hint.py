"""Tells the TensorRT daemon that the user has started speaking, so background GPU work yields to the voice turn."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from pipecat.frames.frames import Frame, VADUserStartedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from ..config import Settings

log = logging.getLogger("pipeline.voice_hint")

HintSender = Callable[[bool], Awaitable[None]]
CONNECT_TIMEOUT_S = 0.5
SEND_TIMEOUT_S = 1.0


class VoiceHintTap(FrameProcessor):
    """Passes every frame through; on speech start sends the hint without waiting for the daemon.

    ``release()`` withdraws the hint when the speech did not become a turn. Sends go out one at a time in the
    order scheduled, each bounded by ``SEND_TIMEOUT_S``; a failed or timed-out send is logged once and never blocks frames.
    """

    def __init__(self, send: HintSender, **kwargs) -> None:
        super().__init__(**kwargs)
        self._send = send
        self._warned = False
        self._queue: asyncio.Queue[bool] = asyncio.Queue()
        self._worker: asyncio.Task | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, VADUserStartedSpeakingFrame):
            self._schedule(True)

    def release(self) -> None:
        """Tell the daemon the speech start will not turn into a request."""
        self._schedule(False)

    def _schedule(self, active: bool) -> None:
        if self._worker is None:
            try:
                self._worker = self.create_task(self._drain(), name="voice_hint")
            except Exception as e:                                   # noqa: BLE001
                self._failed(e)
                return
        self._queue.put_nowait(active)

    async def _drain(self) -> None:
        """Sends the queued hints one at a time so they reach the daemon in the order they were scheduled."""
        while True:
            active = await self._queue.get()
            try:
                await asyncio.wait_for(self._send(active), SEND_TIMEOUT_S)
            except asyncio.CancelledError:
                raise
            except Exception as e:                                   # noqa: BLE001
                self._failed(e)

    def _failed(self, e: BaseException) -> None:
        reason = str(e) or type(e).__name__
        if self._warned:
            log.debug("voice hint not sent: %s", reason)
        else:
            self._warned = True
            log.warning("voice hint not sent: %s", reason)

    async def cleanup(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._worker = None
        await super().cleanup()


def trt_hint_sender(settings: Settings) -> HintSender | None:
    """The daemon hint call when the LLM runs on the TensorRT daemon, otherwise ``None``."""
    if settings.get("LLM_PROVIDER", "").strip().lower() != "trt_edgellm":
        return None
    from ..trt_broker.client import shared_trt_client
    return shared_trt_client(settings.trt_daemon_sock(), CONNECT_TIMEOUT_S).voice_hint
