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
