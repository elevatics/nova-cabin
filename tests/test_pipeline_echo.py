"""Echo-aware turn start, turn acceptance, utterance cap, software AEC choice and final logging."""
import asyncio
import logging
import time

import numpy as np
import pytest
from pipecat.frames.frames import (
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.tests.utils import SleepFrame, run_test

from cabin.pipeline.echo import EchoGate
from cabin.pipeline.listener import EngineBridge
from cabin.pipeline.stt_transcribe import TranscribeCppSTTService
from test_pipeline_listener import FakeEngine, aio, listening_engine, sim_engine
from test_pipeline_stt_transcribe import FakeTranscribe, pcm  # noqa: F401  (fake fixture below)

rng = np.random.default_rng(7)


def audio(level_db, playback_db=None, n=320):
    x = rng.standard_normal(n)
    x *= 10 ** (level_db / 20) / np.sqrt(np.mean(x ** 2))
    frame = InputAudioRawFrame(audio=(x * 32768).astype(np.int16).tobytes(), sample_rate=16000, num_channels=1)
    frame.playback_db = playback_db
    return frame


def start():
    return VADUserStartedSpeakingFrame(start_secs=0.16)


def stop():
    return VADUserStoppedSpeakingFrame(stop_secs=0.7)


@pytest.fixture
def fake(monkeypatch):
    import sys
    mod = FakeTranscribe()
    monkeypatch.setitem(sys.modules, "transcribe_cpp", mod)
    return mod


async def run_gate(frames, **kw):
    stt = TranscribeCppSTTService(model_path="m", warm_up=False)
    down, _ = await run_test(Pipeline([EchoGate(**kw), stt]), frames_to_send=[*frames, SleepFrame(0.1)])
    return down


def kinds(down, cls):
    return [f for f in down if isinstance(f, cls)]


ECHO = [audio(-40, -20) for _ in range(40)]          # playback -20 dBFS, mic 20 dB below


@aio
async def test_echo_while_playing_opens_no_turn_and_no_stream(fake):
    down = await run_gate([*ECHO, start(), *[audio(-40, -20) for _ in range(10)], stop()])
    assert not kinds(down, VADUserStartedSpeakingFrame) and not kinds(down, VADUserStoppedSpeakingFrame)
    assert len(kinds(down, InputAudioRawFrame)) == 50            # audio keeps flowing
    assert "open" not in fake.events


@aio
async def test_louder_voice_over_playback_passes(fake):
    fake.scripts = [["find", "coffee"]]
    voice = [audio(-15, -20) for _ in range(10)]
    down = await run_gate([*ECHO, *voice, start(), audio(-15, -20), stop()])
    assert len(kinds(down, VADUserStartedSpeakingFrame)) == 1
    assert len(kinds(down, VADUserStoppedSpeakingFrame)) == 1
    assert "open" in fake.events


@aio
async def test_voice_over_a_withheld_start_releases_it_late(fake):
    frames = [*ECHO, start(), *[audio(-15, -20) for _ in range(12)], stop()]
    down = await run_gate(frames)
    assert len(kinds(down, VADUserStartedSpeakingFrame)) == 1
    assert len(kinds(down, VADUserStoppedSpeakingFrame)) == 1


@aio
async def test_no_playback_passes_quiet_speech(fake):
    down = await run_gate([*[audio(-60) for _ in range(20)], start(), audio(-45), stop()])
    assert len(kinds(down, VADUserStartedSpeakingFrame)) == 1


@aio
async def test_not_accepting_opens_no_stream_and_accepting_does(fake):
    speech = [*[audio(-30) for _ in range(12)], start(), audio(-30), stop()]
    down = await run_gate(speech, accepting=lambda: False)
    assert not kinds(down, VADUserStartedSpeakingFrame) and not kinds(down, VADUserStoppedSpeakingFrame)
    assert "open" not in fake.events
    await run_gate(speech, accepting=lambda: True)
    assert "open" in fake.events


@aio
async def test_stop_without_a_withheld_start_passes(fake):
    down = await run_gate([audio(-30), stop()])
    assert len(kinds(down, VADUserStoppedSpeakingFrame)) == 1


# ── engine side ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("state,barge_in,handsfree,expected", [
    ("idle", False, True, True), ("idle", False, False, False), ("listening", False, False, True),
    ("speaking", False, True, False), ("thinking", False, True, False),
    ("speaking", True, True, True), ("thinking", True, True, True),
])
@aio
async def test_engine_accepting_turns(state, barge_in, handsfree, expected):
    eng = listening_engine()
    eng.state, eng.barge_in, eng.handsfree = state, barge_in, handsfree
    assert eng.accepting_turns() is expected
    eng.voice_ok = False
    assert eng.accepting_turns() is (state == "listening")


@aio
async def test_engine_passes_the_playback_level_with_each_chunk():
    eng = listening_engine()
    eng.player.playing, eng.player.level_db = True, -22.0
    eng._on_frame(np.full(320, 0.1, np.float32))
    assert eng.listener.playback == -22.0
    eng.player.playing = False
    eng._on_frame(np.full(320, 0.1, np.float32))
    assert eng.listener.playback is None


@aio
async def test_utterance_longer_than_the_cap_ends_once():
    eng = listening_engine()
    eng.voice_started()
    eng._listen_started = time.monotonic() - eng.vad.cfg.max_utterance_s - 1
    for _ in range(5):
        eng._on_frame(np.full(320, 0.1, np.float32))
    assert eng.listener.ended == 1
    eng.voice_stopped()
    eng.voice_dropped()
    eng.voice_started()
    assert eng.listener.ended == 1
    eng._listen_started = time.monotonic() - eng.vad.cfg.max_utterance_s - 1
    eng._on_frame(np.full(320, 0.1, np.float32))
    assert eng.listener.ended == 2                               # a new utterance gets its own cut


@aio
async def test_short_utterance_is_not_cut():
    eng = listening_engine()
    eng.voice_started()
    eng._on_frame(np.full(320, 0.1, np.float32))
    assert eng.listener.ended == 0


@aio
async def test_software_aec_keeps_listening_on_the_legacy_path(monkeypatch, caplog):
    eng = sim_engine(VOICE_PIPELINE="pipecat")
    called = []
    monkeypatch.setattr("cabin.frontend.aec.echo_mode", lambda cfg: "on")
    monkeypatch.setattr("cabin.pipeline.listener.build_listener", lambda cfg, e, **kw: called.append(1))
    with caplog.at_level(logging.INFO):
        await eng._start_listener()
    assert eng.listener is None and not called
    assert "software echo cancellation" in caplog.text


@pytest.mark.parametrize("mode", ["hardware", "off"])
@aio
async def test_hardware_or_no_aec_still_builds_the_pipeline(monkeypatch, mode):
    eng = sim_engine(VOICE_PIPELINE="pipecat")
    called = []
    monkeypatch.setattr("cabin.frontend.aec.echo_mode", lambda cfg: mode)
    monkeypatch.setattr("cabin.pipeline.listener.build_listener", lambda cfg, e, **kw: called.append(1))
    await eng._start_listener()
    assert called == [1]


# ── logging ─────────────────────────────────────────────────────────────────────────

class RefusingEngine(FakeEngine):
    def voice_respond(self, text):
        return False


async def final_log(engine, words, caplog):
    stt = TranscribeCppSTTService(model_path="m", warm_up=False)
    frames = [start(), pcm(), pcm(), stop(), SleepFrame(0.1)]
    with caplog.at_level(logging.INFO, logger="pipeline.listener"):
        await run_test(Pipeline([stt, EngineBridge(engine)]), frames_to_send=frames)
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("listener final")]


@aio
async def test_each_final_logs_state_and_use(fake, caplog):
    fake.scripts = [["turn", "it", "up"]]
    msgs = await final_log(FakeEngine(), None, caplog)
    assert msgs == ["listener final state=thinking used=True text_len=10"]


@aio
async def test_final_the_engine_refuses_logs_unused(fake, caplog):
    fake.scripts = [["turn", "it", "up"]]
    eng = RefusingEngine(barge_in=False)
    eng.state = "speaking"
    msgs = await final_log(eng, None, caplog)
    assert msgs == ["listener final state=speaking used=False text_len=10"]


@aio
async def test_short_final_logs_unused(fake, caplog):
    fake.scripts = [["a"]]
    msgs = await final_log(FakeEngine(), None, caplog)
    assert msgs == ["listener final state=thinking used=False text_len=1"]


@aio
@pytest.mark.parametrize("bearing,blocks,expected", [(0, 0, 0), (0, 5, 0), (120, 16, 0), (0, 16, 1)])
async def test_playback_gap_requires_sustained_driver(bearing, blocks, expected):
    from types import SimpleNamespace
    from cabin.frontend.gate import DriverGate
    gate = EchoGate()
    gate.direction = SimpleNamespace(read=lambda: bearing, close=lambda: None)
    gate.zone = DriverGate()
    frames = [*ECHO, start(), *[audio(-15, -20) for _ in range(blocks)],
              *[audio(-65) for _ in range(30)], stop(), SleepFrame(.1)]
    down, _ = await run_test(Pipeline([gate]), frames_to_send=frames)
    assert len(kinds(down, VADUserStartedSpeakingFrame)) == expected
    assert len(kinds(down, VADUserStoppedSpeakingFrame)) == expected
