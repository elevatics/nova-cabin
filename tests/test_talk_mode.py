"""TALK_MODE=ptt: untapped cold speech opens no turn; follow-ups and open confirmations still listen."""
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from cabin.config import Settings
from cabin.engine import Engine

def engine(mode):
    cfg = Settings({"TALK_MODE": mode})
    eng = Engine(cfg, lambda k, v: None, Path(tempfile.mkdtemp()), sim=True)
    eng.handsfree, eng.voice_ok = True, True
    return eng


def test_ptt_drops_untapped_cold_speech():
    assert engine("ptt").voice_opens_turn() is False


def test_handsfree_opens_cold_speech():
    assert engine("handsfree").voice_opens_turn() is True


def test_ptt_tap_opens_a_turn():
    eng = engine("ptt")
    eng._begin_listen(heard=False)
    assert eng.state == "listening" and eng._from_tap
    assert eng.wake_required() is False


def test_ptt_followup_window_listens():
    eng = engine("ptt")
    eng._playback_ended_at = time.monotonic()
    assert eng.voice_opens_turn() is True
    eng._playback_ended_at = time.monotonic() - 60
    assert eng.voice_opens_turn() is False


def test_ptt_open_checkout_listens():
    eng = engine("ptt")
    eng.payment = SimpleNamespace(co=object(), snapshot=lambda: {})
    assert eng.voice_opens_turn() is True


def test_ptt_otp_listens():
    eng = engine("ptt")
    eng.payment = SimpleNamespace(co=None, snapshot=lambda: {"otp_pending": True})
    assert eng.voice_opens_turn() is True


def test_talk_mode_defaults_to_handsfree():
    eng = Engine(Settings({}), lambda k, v: None, Path(tempfile.mkdtemp()), sim=True)
    assert eng.ptt is False


def _speaking(mode):
    import asyncio

    import numpy as np

    from cabin.audio import Frame
    eng = engine(mode)
    eng.barge_in = True
    eng.state = "speaking"
    eng.player = SimpleNamespace(playing=True, level_db=-30.0, flush=lambda: None)
    eng.stt = SimpleNamespace(session=lambda partial: None)
    eng.vad = SimpleNamespace(cfg=SimpleNamespace(preroll_ms=800, max_utterance_s=1e9), last_onset_t=0.0,
                              update=lambda f, p: ("start", 0.5))
    calls = []
    eng._hold_reply = lambda *a, **k: calls.append("hold") or True

    async def barge(onset=0.0):
        calls.append("barge")
    eng._barge_in = barge
    f = np.zeros(320, np.float32).view(Frame)
    f.t = 1.0

    async def go():
        eng._on_frame(f)
        await asyncio.sleep(0)
    asyncio.run(go())
    return calls


def test_ptt_untapped_speech_does_not_barge_in():
    assert _speaking("ptt") == []


def test_handsfree_speech_still_barges_in():
    assert _speaking("handsfree") != []


def test_ptt_barge_in_allowed_with_open_checkout():
    eng = engine("ptt")
    eng.barge_in = True
    assert eng.voice_barges_in() is False
    eng.payment = SimpleNamespace(co=object(), snapshot=lambda: {})
    assert eng.voice_barges_in() is True


def test_ptt_tap_interrupts_playback():
    import asyncio
    eng = engine("ptt")
    eng.state = "speaking"
    hit = []

    async def interrupt(only_if_busy=False):
        hit.append(only_if_busy)
    eng._interrupt_to_idle = interrupt

    async def go():
        eng.tap()
        await asyncio.sleep(0)
    asyncio.run(go())
    assert hit == [True]


def test_ptt_idle_accepting_turns_follows_tap_rule():
    eng = engine("ptt")
    eng.state = "idle"
    assert eng.accepting_turns() is False
    eng._playback_ended_at = time.monotonic()
    assert eng.accepting_turns() is True


def test_talk_mode_env_overrides_dotenv(monkeypatch, tmp_path):
    f = tmp_path / ".env"
    f.write_text("TALK_MODE=handsfree\n")
    monkeypatch.setenv("TALK_MODE", "ptt")
    assert Settings.load(f).get("TALK_MODE") == "ptt"
