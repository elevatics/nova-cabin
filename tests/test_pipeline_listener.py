"""Listener pipeline: bridge into the engine, wake gate, barge-in, fallback, fixture replay."""
import asyncio
import functools
import json
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pipecat.frames.frames import (
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from cabin import frontend
from cabin.config import Settings
from cabin.engine import Engine
from cabin.pipeline import listener as lm
from cabin.pipeline.frontend import Frontend
from cabin.pipeline.listener import EngineBridge, build_listener
from cabin.pipeline.stt_transcribe import TranscribeCppSTTService
from cabin.pipeline.wake_gate import WakeGate
from cabin.providers.wake import WakeMatcher, split_phrases
from test_pipeline_stt_transcribe import FakeTranscribe, pcm

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "audio" / "XVF3800"


def aio(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        return asyncio.run(fn(*a, **kw))
    return wrapper


class FakeEngine:
    """Follows the engine's state changes for the calls the bridge makes."""

    def __init__(self, *, barge_in=True, voice_ok=True, handsfree=True, wake_needed=True):
        self.state, self.barge_in, self.voice_ok, self.handsfree = "idle", barge_in, voice_ok, handsfree
        self.wake_needed = wake_needed
        self.responded, self.barged, self.events, self.stopped_at = [], 0, [], []

    def emit(self, kind, value):
        self.events.append((kind, value))

    def wake_required(self):
        return self.wake_needed

    def voice_barges_in(self):
        return self.barge_in and self.voice_ok

    def voice_opens_turn(self):
        return self.handsfree and self.voice_ok

    def voice_started(self):
        if self.state == "idle":
            self.state = "listening"

    def voice_stopped(self):
        self.state = "thinking"

    def voice_barge_in(self):
        self.barged += 1
        self.state = "listening"

    def voice_respond(self, text):
        self.responded.append(text)
        self.state = "idle"

    def voice_dropped(self):
        self.state = "idle"


def utterance(n_audio=3):
    return [VADUserStartedSpeakingFrame(start_secs=0.2), *[pcm() for _ in range(n_audio)],
            VADUserStoppedSpeakingFrame(stop_secs=0.2), SleepFrame(0.1)]


async def run_bridge(engine, frames, *, wake=None, **kw):
    stt = TranscribeCppSTTService(model_path="m", warm_up=False)
    chain = [stt]
    if wake:
        chain.append(WakeGate(WakeMatcher(split_phrases(wake)), required=engine.wake_required))
    bridge = EngineBridge(engine, **kw)
    from pipecat.pipeline.pipeline import Pipeline
    await run_test(Pipeline([*chain, bridge]), frames_to_send=frames)
    return bridge


@pytest.fixture
def fake(monkeypatch):
    mod = FakeTranscribe()
    monkeypatch.setitem(sys.modules, "transcribe_cpp", mod)
    return mod


# ── bridge ──────────────────────────────────────────────────────────────────────────

@aio
async def test_speech_interim_final_responds_once(fake):
    fake.scripts = [["turn", "the", "heat", "up"]]
    eng = FakeEngine()
    await run_bridge(eng, utterance())
    assert eng.responded == ["turn the heat up"]


@aio
async def test_interims_emit_while_listening(fake):
    fake.scripts = [["turn", "the", "heat"]]
    eng = FakeEngine()
    eng.state = "listening"
    await run_bridge(eng, [VADUserStartedSpeakingFrame(start_secs=0.2), pcm(), pcm(), SleepFrame(0.1)],
                     final_timeout_s=5)
    assert ("user", {"text": "turn", "partial": True}) in eng.events
    assert ("user", {"text": "turn the", "partial": True}) in eng.events


@aio
async def test_wake_word_missing_goes_back_to_idle(fake):
    fake.scripts = [["what", "is", "the", "weather"]]
    eng = FakeEngine()
    await run_bridge(eng, utterance(), wake="hey nova")
    assert eng.responded == [] and eng.state == "idle"


@aio
async def test_wake_word_present_is_stripped(fake):
    fake.scripts = [["hey", "nova", "find", "coffee"]]
    eng = FakeEngine()
    await run_bridge(eng, utterance(), wake="hey nova")
    assert eng.responded == ["find coffee"]


@aio
async def test_bare_wake_word_goes_back_to_idle(fake):
    fake.scripts = [["hey", "nova"]]
    eng = FakeEngine()
    await run_bridge(eng, utterance(), wake="hey nova")
    assert eng.responded == [] and eng.state == "idle"


@aio
async def test_tap_to_talk_skips_the_wake_word(fake):
    fake.scripts = [["find", "coffee"]]
    eng = FakeEngine(wake_needed=False)
    await run_bridge(eng, utterance(), wake="hey nova")
    assert eng.responded == ["find coffee"]


@aio
async def test_short_final_goes_back_to_idle(fake):
    fake.scripts = [["a"]]
    eng = FakeEngine()
    await run_bridge(eng, utterance())
    assert eng.responded == [] and eng.state == "idle"


@aio
async def test_empty_transcript_times_out_to_idle(fake):
    fake.scripts = [[]]
    eng = FakeEngine()
    await run_bridge(eng, [*utterance(), SleepFrame(0.3)], final_timeout_s=0.1)
    assert eng.responded == [] and eng.state == "idle"


@pytest.mark.parametrize("state", ["thinking", "speaking"])
@pytest.mark.parametrize("barge_in,voice_ok,expected", [(True, True, 1), (False, True, 0), (True, False, 0)])
@aio
async def test_speech_over_the_assistant(fake, state, barge_in, voice_ok, expected):
    fake.scripts = [["stop"]]
    eng = FakeEngine(barge_in=barge_in, voice_ok=voice_ok)
    eng.state = state
    await run_bridge(eng, [VADUserStartedSpeakingFrame(start_secs=0.2), pcm(), SleepFrame(0.1)],
                     final_timeout_s=5)
    assert eng.barged == expected


@aio
async def test_speech_while_idle_needs_handsfree(fake):
    fake.scripts = [["hello"]]
    eng = FakeEngine(handsfree=False)
    await run_bridge(eng, [VADUserStartedSpeakingFrame(start_secs=0.2), pcm(), SleepFrame(0.1)])
    assert eng.state == "idle"


@aio
async def test_latency_is_recorded(fake):
    fake.scripts = [["hello", "there"]]
    eng = FakeEngine()
    bridge = await run_bridge(eng, utterance())
    assert bridge.last_final_ms is not None and bridge.last_final_ms >= 0


# ── build and fallback ──────────────────────────────────────────────────────────────

def test_no_model_configured_is_unavailable():
    assert build_listener(Settings({}), FakeEngine()) is None


@aio
async def test_model_load_failure_reports_unavailable(monkeypatch):
    broken = type(sys)("transcribe_cpp")

    def boom(path):
        raise OSError("no such model")
    broken.Model = boom
    monkeypatch.setitem(sys.modules, "transcribe_cpp", broken)
    monkeypatch.setattr(lm, "build_frontend", lambda s, wake_required=None: Frontend())
    listener = build_listener(Settings({"NEMOTRON_MODEL": "/m.gguf"}), FakeEngine())
    assert listener is not None
    assert await listener.start(timeout=5) is False


def sim_engine(**env):
    cfg = Settings({**Settings.load(ROOT / "tests" / "empty.env").raw, **env})
    emitted = []
    eng = Engine(cfg, lambda k, v: emitted.append((k, v)), Path(tempfile.mkdtemp()), sim=True)
    eng.emitted = emitted
    return eng


@aio
async def test_engine_stays_legacy_when_the_listener_is_unavailable(monkeypatch):
    eng = sim_engine(VOICE_PIPELINE="pipecat", AEC="off")
    monkeypatch.setattr("cabin.pipeline.listener.build_listener", lambda cfg, e, **kw: None)
    await eng._start_listener()
    assert eng.listener is None
    assert any(k == "toast" for k, _ in eng.emitted)


@aio
async def test_engine_stays_legacy_when_start_fails(monkeypatch):
    class Dead:
        async def start(self):
            return False
    eng = sim_engine(AEC="off")
    monkeypatch.setattr("cabin.pipeline.listener.build_listener", lambda cfg, e, **kw: Dead())
    await eng._start_listener()
    assert eng.listener is None


# ── engine side of the bridge ───────────────────────────────────────────────────────

class StubListener:
    def __init__(self):
        self.pcm, self.ended = [], 0

    def push_pcm(self, b, playback_db=None):
        self.pcm.append(b)
        self.playback = playback_db

    def end_utterance(self):
        self.ended += 1


def listening_engine(**env):
    eng = sim_engine(**env)
    eng.listener = StubListener()
    eng.voice_ok = True
    eng.player = SimpleNamespace(playing=False, level_db=-90.0, flush=lambda: None)
    eng.said = []

    async def respond(text):
        eng.said.append(text)
    eng._respond = respond
    return eng


@aio
async def test_engine_voice_turn_runs_respond_as_its_own_task():
    eng = listening_engine()
    eng.voice_started()
    assert eng.state == "listening" and eng._listen_session is None
    eng.voice_stopped()
    assert eng.state == "thinking"
    eng.voice_respond("find coffee")
    await eng._turn
    assert eng.said == ["find coffee"]


@aio
async def test_engine_final_before_stop_still_runs_the_turn():
    eng = listening_engine()
    eng.voice_started()
    eng.voice_respond("find coffee")
    await eng._turn
    assert eng.said == ["find coffee"]


@aio
async def test_engine_dropped_returns_to_idle_but_never_interrupts_a_turn():
    eng = listening_engine()
    eng.voice_started()
    eng.voice_stopped()
    eng.voice_dropped()
    assert eng.state == "idle"
    eng.state = "thinking"
    eng._turn = asyncio.create_task(asyncio.sleep(0.2))
    eng.voice_dropped()
    assert eng.state == "thinking"
    eng._turn.cancel()


@aio
async def test_engine_ignores_a_stale_final_while_typed_turn_runs():
    eng = listening_engine()
    eng.state = "thinking"
    eng._turn = asyncio.create_task(asyncio.sleep(0.2))
    eng.voice_respond("late words")
    assert eng.said == []
    eng._turn.cancel()


@aio
async def test_tap_to_talk_in_pipeline_mode():
    eng = listening_engine()
    eng.tap()
    assert eng.state == "listening" and eng._from_tap and eng.wake_required() is False
    eng.voice_started()
    assert eng._heard_speech
    eng.tap()
    assert eng.listener.ended == 1
    eng.voice_stopped()
    assert eng.state == "thinking" and not eng._from_tap


@aio
async def test_tap_without_speech_aborts():
    eng = listening_engine()
    eng.tap()
    eng.tap()
    assert eng.state == "idle"


@aio
async def test_submit_text_aborts_pipeline_listening():
    eng = listening_engine()
    eng.tap()
    eng.submit_text("navigate home")
    await asyncio.sleep(0.1)
    assert eng.state != "listening"
    await eng._turn
    assert eng.said == ["navigate home"]


@aio
async def test_mic_frames_feed_the_listener_and_level_while_listening():
    eng = listening_engine()
    eng.tap()
    for _ in range(4):
        eng._on_frame(np.full(320, 0.1, np.float32))
    assert len(eng.listener.pcm) == 4 and len(eng.listener.pcm[0]) == 640
    assert any(k == "level" for k, _ in eng.emitted)


@aio
async def test_barge_in_through_the_engine():
    eng = listening_engine()
    eng.state = "speaking"
    eng.voice_barge_in()
    await asyncio.sleep(0.05)
    assert eng.state == "listening" and eng._heard_speech


# ── fixture replay ──────────────────────────────────────────────────────────────────

def _manifest():
    return json.loads((FIXTURES / "manifest.json").read_text())["clips"] if FIXTURES.exists() else {}


def _silero_ready():
    try:
        from cabin.providers.turn import models_present
        return models_present()
    except Exception:
        return False


@pytest.mark.skipif(not (_manifest() and _silero_ready()), reason="fixtures or Silero model missing")
@aio
async def test_driver_commands_replay_answers_each_turn(fake):
    expected = _manifest()["driver_commands"]["expected_starts"]
    fake.scripts = [["turn", "the", "heat", "up"] for _ in range(expected + 6)]
    eng = FakeEngine(wake_needed=False)
    listener = build_listener(Settings({"NEMOTRON_MODEL": "/m.gguf"}), eng)
    assert listener is not None and await listener.start(timeout=30)
    with wave.open(str(FIXTURES / "driver_commands.wav"), "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    for i in range(0, len(data) - 319, 320):
        listener.push_pcm(data[i:i + 320].tobytes())
        if (i // 320) % 25 == 0:
            await asyncio.sleep(0)
    await asyncio.sleep(2.0)
    await listener.stop()
    assert abs(len(eng.responded) - expected) <= 1, f"{len(eng.responded)} turns, expected {expected}"


def test_voice_turn_reaches_the_model_and_speaks_its_reply(brain):
    from respond_rig import ScriptedLLM, said, text
    from respond_rig import run as rig_run
    rig = brain(llm=ScriptedLLM([text("Good morning to you.")]))
    eng = rig.eng
    eng.listener, eng.voice_ok = StubListener(), True

    async def go():
        await rig.ready()
        eng.voice_started()
        eng.voice_stopped()
        assert eng.voice_respond("good morning") is True
        await eng._turn
    rig_run(go())
    assert said(rig) == ["Good morning to you."] and rig.messages[0]["content"] == "good morning"
    assert eng.state == "idle" and len(rig.llm.seen) == 1


# ── dropped-utterance callback ──────────────────────────────────────────────────────

@aio
async def test_dropped_callback_fires_once_for_wake_word_missing(fake):
    fake.scripts = [["what", "is", "the", "weather"]]
    dropped = []
    await run_bridge(FakeEngine(), utterance(), wake="hey nova", on_dropped=lambda: dropped.append(1))
    assert dropped == [1]


@aio
async def test_dropped_callback_fires_once_for_bare_wake_word(fake):
    fake.scripts = [["hey", "nova"]]
    dropped = []
    await run_bridge(FakeEngine(), utterance(), wake="hey nova", on_dropped=lambda: dropped.append(1))
    assert dropped == [1]


@aio
async def test_dropped_callback_fires_once_for_short_final(fake):
    fake.scripts = [["a"]]
    dropped = []
    await run_bridge(FakeEngine(), utterance(), on_dropped=lambda: dropped.append(1))
    assert dropped == [1]


@aio
async def test_dropped_callback_fires_once_for_final_timeout(fake):
    fake.scripts = [[]]
    dropped = []
    await run_bridge(FakeEngine(), [*utterance(), SleepFrame(0.3)], final_timeout_s=0.1,
                     on_dropped=lambda: dropped.append(1))
    assert dropped == [1]


@aio
async def test_dropped_callback_fires_once_for_short_noise_turn(fake):
    fake.scripts = [["oh"]]
    dropped = []
    eng = FakeEngine()
    await run_bridge(eng, utterance(), short_noise_guard_s=5.0, on_dropped=lambda: dropped.append(1))
    assert eng.responded == [] and dropped == [1]


@aio
async def test_dropped_callback_not_fired_for_an_accepted_turn(fake):
    fake.scripts = [["turn", "the", "heat", "up"]]
    dropped = []
    eng = FakeEngine()
    await run_bridge(eng, utterance(), on_dropped=lambda: dropped.append(1))
    assert eng.responded == ["turn the heat up"] and dropped == []


@aio
async def test_dropped_callback_failure_does_not_break_the_bridge(fake):
    fake.scripts = [["a"]]
    eng = FakeEngine()

    def boom():
        raise RuntimeError("x")
    await run_bridge(eng, utterance(), on_dropped=boom)
    assert eng.state == "idle"


# ── voice hint wiring ───────────────────────────────────────────────────────────────

def _built_processors(monkeypatch, **env):
    from pipecat.pipeline.pipeline import Pipeline
    seen = []

    def spy(processors, *a, **kw):
        seen.append(list(processors))
        return Pipeline(processors, *a, **kw)

    monkeypatch.setattr(lm, "Pipeline", spy)
    monkeypatch.setattr(lm, "build_frontend", lambda s, wake_required=None: Frontend())
    listener = build_listener(Settings({"NEMOTRON_MODEL": "/m.gguf", **env}), FakeEngine())
    assert listener is not None
    return listener, seen[0]


def test_voice_hint_tap_follows_the_echo_gate_with_the_trt_provider(monkeypatch):
    from cabin.pipeline.echo import EchoGate
    from cabin.pipeline.voice_hint import VoiceHintTap
    listener, procs = _built_processors(monkeypatch, LLM_PROVIDER="trt_edgellm")
    i = next(n for n, p in enumerate(procs) if isinstance(p, EchoGate))
    assert isinstance(procs[i + 1], VoiceHintTap)
    assert listener.bridge._on_dropped == procs[i + 1].release


def test_no_voice_hint_tap_with_another_provider(monkeypatch):
    from cabin.pipeline.voice_hint import VoiceHintTap
    listener, procs = _built_processors(monkeypatch, LLM_PROVIDER="openrouter")
    assert not any(isinstance(p, VoiceHintTap) for p in procs)
    assert listener.bridge._on_dropped is None
