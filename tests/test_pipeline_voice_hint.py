"""The voice hint tap: sends the hint on speech start, never delays or drops frames."""
import asyncio
import logging

from pipecat.frames.frames import (
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from test_pipeline_listener import aio

from cabin.config import Settings
from cabin.pipeline.voice_hint import VoiceHintTap, trt_hint_sender
from cabin.trt_broker.client import TrtError


def start():
    return VADUserStartedSpeakingFrame(start_secs=0.16)


def stop():
    return VADUserStoppedSpeakingFrame(stop_secs=0.2)


@aio
async def test_speech_start_sends_hint_once():
    sent: list[bool] = []

    async def send(active: bool) -> None:
        sent.append(active)

    down, _ = await run_test(
        VoiceHintTap(send), frames_to_send=[start(), stop(), SleepFrame(0.05)],
        expected_down_frames=[VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame])
    await asyncio.sleep(0)
    assert sent == [True]
    assert isinstance(down[0], VADUserStartedSpeakingFrame)


@aio
async def test_send_failure_does_not_block_frames(caplog):
    calls = 0

    async def send(active: bool) -> None:
        nonlocal calls
        calls += 1
        raise TrtError("not_running", "x")

    with caplog.at_level(logging.DEBUG, logger="pipeline.voice_hint"):
        await run_test(
            VoiceHintTap(send), frames_to_send=[start(), SleepFrame(0.05), start(), SleepFrame(0.05)],
            expected_down_frames=[VADUserStartedSpeakingFrame, VADUserStartedSpeakingFrame])
    assert calls == 2
    warnings = [r for r in caplog.records if r.name == "pipeline.voice_hint" and r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_no_sender_unless_trt_provider():
    assert trt_hint_sender(Settings({"LLM_PROVIDER": "openrouter"})) is None
    assert trt_hint_sender(Settings({})) is None
    assert callable(trt_hint_sender(Settings({"LLM_PROVIDER": "TRT_EdgeLLM", "TRT_DAEMON_SOCK": "/tmp/x.sock"})))


@aio
async def test_hanging_send_times_out_and_counts_as_failure(caplog, monkeypatch):
    monkeypatch.setattr("cabin.pipeline.voice_hint.SEND_TIMEOUT_S", 0.05)
    calls = 0

    async def send(active: bool) -> None:
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()

    with caplog.at_level(logging.DEBUG, logger="pipeline.voice_hint"):
        await run_test(
            VoiceHintTap(send), frames_to_send=[start(), SleepFrame(0.2), start(), SleepFrame(0.2)],
            expected_down_frames=[VADUserStartedSpeakingFrame, VADUserStartedSpeakingFrame])
    assert calls == 2
    warnings = [r for r in caplog.records if r.name == "pipeline.voice_hint" and r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "TimeoutError" in warnings[0].getMessage()


@aio
async def test_outstanding_send_is_cancelled_on_cleanup(monkeypatch):
    monkeypatch.setattr("cabin.pipeline.voice_hint.SEND_TIMEOUT_S", 30.0)
    cancelled = asyncio.Event()

    async def send(active: bool) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    await asyncio.wait_for(run_test(
        VoiceHintTap(send), frames_to_send=[start(), SleepFrame(0.05)],
        expected_down_frames=[VADUserStartedSpeakingFrame]), 5)
    await asyncio.sleep(0)
    assert cancelled.is_set()


@aio
async def test_release_sends_false_once_and_shares_failure_logging(caplog):
    sent: list[bool] = []

    async def send(active: bool) -> None:
        sent.append(active)
        if not active:
            raise TrtError("not_running", "x")

    tap = VoiceHintTap(send)

    async def drive():
        from pipecat.processors.frame_processor import FrameProcessor

        class Trigger(FrameProcessor):
            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)
                if isinstance(frame, VADUserStoppedSpeakingFrame):
                    tap.release()
                    tap.release()

        from pipecat.pipeline.pipeline import Pipeline
        await run_test(Pipeline([tap, Trigger()]), frames_to_send=[start(), stop(), SleepFrame(0.1)])

    with caplog.at_level(logging.DEBUG, logger="pipeline.voice_hint"):
        await drive()
    assert sent.count(True) == 1 and sent.count(False) == 2
    warnings = [r for r in caplog.records if r.name == "pipeline.voice_hint" and r.levelno == logging.WARNING]
    assert len(warnings) == 1


async def _drive_with_release(tap, releases_after_stop):
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.processors.frame_processor import FrameProcessor

    class Trigger(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                releases_after_stop()

    await run_test(Pipeline([tap, Trigger()]), frames_to_send=[start(), stop(), SleepFrame(0.2)])


@aio
async def test_release_never_overtakes_a_slow_start_hint():
    sent: list[bool] = []
    gate = asyncio.Event()

    async def send(active: bool) -> None:
        if active:
            await gate.wait()
        sent.append(active)

    tap = VoiceHintTap(send)

    def after_stop():
        tap.release()
        asyncio.get_running_loop().call_later(0.05, gate.set)

    await _drive_with_release(tap, after_stop)
    assert sent == [True, False]


@aio
async def test_start_release_start_ends_with_true():
    sent: list[bool] = []

    async def send(active: bool) -> None:
        sent.append(active)

    tap = VoiceHintTap(send)

    def after_stop():
        tap.release()
        tap._schedule(True)

    await _drive_with_release(tap, after_stop)
    assert sent == [True, False, True]
