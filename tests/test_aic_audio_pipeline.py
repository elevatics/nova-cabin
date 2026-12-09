"""Unit tests for the ai-coustics audio spine, XVF3800 beam selection, and wake-free HITL followup."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np


def test_mic_channel_defaults_xvf3800_to_clean_asr_beam(monkeypatch):
    from cabin.audio import mic_channel

    monkeypatch.setattr("cabin.audio.pipewire_default_source", lambda: "")
    assert mic_channel("reSpeaker XVF3800 USB Mic", "auto") == 1
    assert mic_channel("reSpeaker XVF3800 4-Mic Array", "mix") is None
    assert mic_channel("USB Audio Device", "auto") is None
    monkeypatch.setattr("cabin.audio.pipewire_default_source", lambda: "alsa_input.usb-Seeed_Studio_reSpeaker_XVF3800")
    assert mic_channel("", "auto") == 1


def test_frontend_elicitation_followup_bypasses_wake_word(monkeypatch):
    from cabin.frontend.plugin import elicitation_open, followup

    eng = SimpleNamespace(
        orchestrator=SimpleNamespace(broker=SimpleNamespace(is_pending=True)),
        google_gate=None,
        payment=None,
        follow_up_until=0.0,
    )
    assert elicitation_open(eng) is True
    assert followup(eng) is True

    eng_idle = SimpleNamespace(
        orchestrator=SimpleNamespace(broker=SimpleNamespace(is_pending=False)),
        google_gate=None,
        payment=None,
        follow_up_until=0.0,
    )
    assert elicitation_open(eng_idle) is False
    assert followup(eng_idle) is False


def test_resettable_aic_vad_falls_back_when_license_missing(monkeypatch):
    from cabin.pipeline.frontend import build_vad_analyzer

    class _Cfg:
        def get(self, key, default=""):
            if key == "VAD_ENGINE":
                return "auto"
            return "" if key == "AIC_SDK_LICENSE" else default

        def flag(self, _k, default=False):
            return default

        def num(self, _k, default=0.0):
            return default

    called = []
    monkeypatch.setattr("cabin.pipeline.frontend._build_aic_vad", lambda *a, **kw: called.append("aic") or object())
    monkeypatch.setattr("cabin.pipeline.frontend.SileroOnnxVADAnalyzer", lambda **kw: "silero-fallback")
    assert build_vad_analyzer(_Cfg()) == "silero-fallback"
    assert called == []


def test_aic_enhance_processor_passthrough_and_mocked_filter():
    from pipecat.frames.frames import InputAudioRawFrame
    from pipecat.tests.utils import SleepFrame, run_test

    from cabin.pipeline.enhance import AICEnhanceProcessor

    async def _run():
        class _FakeFilter:
            _aic_ready = True
            _frames_per_block = 240

            def __init__(self, **_kw):
                self.calls = 0

            async def start(self, _sr):
                return None

            async def stop(self):
                return None

            async def filter(self, buf: bytes) -> bytes:
                self.calls += 1
                arr = np.frombuffer(buf, dtype=np.int16)
                return (arr // 2).astype(np.int16).tobytes()

        # Pass-through when unavailable / no license
        proc_off = AICEnhanceProcessor(license_key="", enhancement_level=0.8)
        raw = (np.ones(320, dtype=np.int16) * 1000).tobytes()
        frame = InputAudioRawFrame(audio=raw, sample_rate=16000, num_channels=1)
        out, _ = await run_test(
            proc_off,
            frames_to_send=[frame, SleepFrame(0.05)],
            expected_down_frames=[InputAudioRawFrame],
        )
        assert out[0].audio == raw

        # With injected filter factory: processes audio cleanly without corrupting byte length
        created: list[_FakeFilter] = []

        def _mk(**kw):
            inst = _FakeFilter(**kw)
            created.append(inst)
            return inst

        proc_on = AICEnhanceProcessor(license_key="dummy-lic", enhancement_level=0.8, filter_factory=_mk)
        out2, _ = await run_test(
            proc_on,
            frames_to_send=[InputAudioRawFrame(audio=raw, sample_rate=16000, num_channels=1), SleepFrame(0.05)],
            expected_down_frames=[InputAudioRawFrame, InputAudioRawFrame],
        )
        assert created and created[0].calls >= 1
        assert len(out2[0].audio) == len(raw)

    asyncio.run(_run())


def test_vad_min_volume_and_voice_focus_default_level():
    from cabin.config import Settings
    from cabin.pipeline.frontend import _enhancement_level, vad_params

    s = Settings({"VAD_MIN_VOLUME": "0.35", "VAD_SENSITIVITY": "0.45"})
    p = vad_params(s)
    assert p.min_volume == 0.35
    assert _enhancement_level(Settings({}), "quail-vf-2.3-s-16khz") == 1.0
    assert _enhancement_level(Settings({"AIC_ENHANCEMENT_LEVEL": "0.7"}), "quail-vf-2.3-s-16khz") == 0.7


def test_speaker_gate_drops_passenger_handsfree_and_keeps_driver_or_tap(tmp_path):
    from cabin.config import Settings
    from cabin.engine import Engine

    emitted = []
    eng = Engine(Settings({"SPEAKER_GATE": "on"}), lambda k, v: emitted.append((k, v)), tmp_path, sim=True, autopilot=False)
    eng.llm = None
    eng.state = "thinking"

    async def _run():
        # 1. Passenger voice score in handsfree -> dropped cleanly
        eng.speaker = SimpleNamespace(tag="passenger", last_score=0.12)
        eng._turn_was_tap = False
        await eng._respond("some background tv dialogue")
        assert eng.state == "idle"
        assert ("toast", "No LLM configured — add a key to .env") not in emitted

        # 2. Driver voice score -> proceeds normally (reaches llm None toast cleanly)
        emitted.clear()
        eng.state = "thinking"
        eng.speaker = SimpleNamespace(tag="driver", last_score=0.71)
        eng._turn_was_tap = False
        await eng._respond("check my email")
        assert ("toast", "No LLM configured — add a key to .env") in emitted

        # 3. Tap-to-talk bypasses speaker gate even if score was low
        emitted.clear()
        eng.state = "thinking"
        eng.speaker = SimpleNamespace(tag="passenger", last_score=0.10)
        eng._turn_was_tap = True
        await eng._respond("navigate home")
        assert ("toast", "No LLM configured — add a key to .env") in emitted

    asyncio.run(_run())


def test_aic_env_toggles_and_summary(monkeypatch):
    from cabin.config import Settings
    from cabin.pipeline import frontend as fe

    monkeypatch.setattr(fe, "QuailEnhancer", lambda *a, **k: object())
    monkeypatch.setattr(fe, "SileroOnnxVADAnalyzer", lambda **kw: SimpleNamespace(kind="silero", params=kw.get("params")))
    monkeypatch.setattr(fe, "_build_aic_vad", lambda *a, **k: SimpleNamespace(kind="aic"))

    # VAD_ENHANCE=on|true|1|quail-vf-s enables EnhancedVADAnalyzer; off disables it
    for val in ("on", "true", "1", "quail-vf-s"):
        vad = fe.build_vad_analyzer(Settings({"VAD_ENGINE": "silero", "VAD_ENHANCE": val, "AIC_SDK_LICENSE": "lic"}))
        assert isinstance(vad, fe.EnhancedVADAnalyzer)
    vad_off = fe.build_vad_analyzer(Settings({"VAD_ENGINE": "silero", "VAD_ENHANCE": "off", "AIC_SDK_LICENSE": "lic"}))
    assert getattr(vad_off, "kind", None) == "silero"

    # AIC_ENHANCE_MODEL=off disables pre-STT AICEnhanceProcessor; default/model enables it
    front_on = fe.build_frontend(Settings({
        "VAD_ENGINE": "aic",
        "AIC_SDK_LICENSE": "lic",
        "AIC_ENHANCE_MODEL": "quail-vf-2.3-s-16khz",
        "AIC_TYTO_ENABLED": "false",
    }))
    assert len(front_on.pre_stt_enhance) == 1
    assert getattr(front_on.pre_stt_enhance[0], "_model_id", None) == "quail-vf-2.3-s-16khz"

    front_off = fe.build_frontend(Settings({
        "VAD_ENGINE": "silero",
        "VAD_ENHANCE": "off",
        "AIC_SDK_LICENSE": "lic",
        "AIC_ENHANCE_MODEL": "off",
        "AIC_TYTO_ENABLED": "false",
    }))
    assert front_off.pre_stt_enhance == []

    summary_on = fe.aic_config_summary(Settings({
        "VAD_ENGINE": "aic",
        "VAD_ENHANCE": "on",
        "AIC_ENHANCE_MODEL": "quail-vf-2.3-s-16khz",
        "AIC_SDK_LICENSE": "lic",
    }))
    assert summary_on["aic_enabled"] is True
    assert summary_on["aic_vad_active"] is True
    assert summary_on["aic_enhance_active"] is True

    summary_off = fe.aic_config_summary(Settings({
        "VAD_ENGINE": "silero",
        "VAD_ENHANCE": "off",
        "AIC_ENHANCE_MODEL": "off",
        "AIC_SDK_LICENSE": "lic",
    }))
    assert summary_off["aic_enabled"] is False
    assert summary_off["aic_vad_active"] is False
    assert summary_off["aic_enhance_active"] is False
