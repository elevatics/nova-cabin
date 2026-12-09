"""Unit tests for Thor CUDA STT wiring and AIC short-noise turn guard."""
from __future__ import annotations

import asyncio

import numpy as np

from cabin.config import Settings
from cabin.pipeline.frontend import Frontend
from cabin.pipeline.listener import EngineBridge, build_listener, is_short_noise_turn
from cabin.pipeline.stt_parakeet_service import ParakeetCppSTTService
from cabin.providers.stt_cuda import (
    DEFAULT_COHERE_MODEL,
    DEFAULT_NEMOTRON_MODEL,
    CudaSTT,
    load_cuda_stt,
)
from cabin.stt import make_stt


def _pcm16(sec: float = 0.5) -> bytes:
    t = np.arange(int(16000 * sec)) / 16000.0
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


class _FakeListenerEngine:
    def __init__(self) -> None:
        self.state = "idle"
        self.handsfree = True
        self.barge_in = True
        self.voice_ok = True
        self.awaiting_confirmation = False
        self.wake_active = False
        self.replies: list[str] = []
        self.dropped = 0

    def emit(self, _kind: str, _value: object) -> None:
        return None

    def wake_required(self) -> bool:
        return False

    def voice_started(self) -> None:
        self.state = "listening"

    def voice_stopped(self) -> None:
        return None

    def voice_barge_in(self) -> None:
        return None

    def voice_respond(self, text: str) -> bool:
        self.replies.append(text)
        self.state = "idle"
        return True

    def accepting_turns(self) -> bool:
        return True

    def voice_dropped(self) -> None:
        self.dropped += 1
        self.state = "idle"


def test_cuda_stt_session_and_make_stt_selection(monkeypatch):
    monkeypatch.setattr(
        "cabin.providers.stt_cuda.load_cuda_stt",
        lambda kind="cuda_cohere", model=None, lang="en": CudaSTT(
            kind=kind,
            model=model,
            lang=lang,
            transcribe_fn=lambda pcm: f"{kind}:{len(pcm)}",
        ),
    )

    s_cohere = Settings({"STT_PROVIDER": "cuda_cohere"})
    assert s_cohere.stt_cuda() == {
        "provider": "cuda_cohere",
        "cohere_model": DEFAULT_COHERE_MODEL,
        "nemotron_model": DEFAULT_NEMOTRON_MODEL,
    }
    p1 = make_stt(s_cohere, None)
    assert isinstance(p1, CudaSTT)
    assert p1.kind == "cuda_cohere"
    assert p1.model == DEFAULT_COHERE_MODEL
    assert "Cohere" in p1.label

    s_nem = Settings({
        "STT_PROVIDER": "cuda_nemotron",
        "CUDA_NEMOTRON_MODEL": "nvidia/custom-nemotron",
    })
    p2 = make_stt(s_nem, None)
    assert isinstance(p2, CudaSTT)
    assert p2.kind == "cuda_nemotron"
    assert p2.model == "nvidia/custom-nemotron"

    async def _run_session():
        sess = p1.session(None)
        await sess.feed(_pcm16(0.4))
        out = await sess.finish()
        sess2 = p1.session(None)
        await sess2.feed(_pcm16(0.1))
        short_out = await sess2.finish()
        sess3 = p1.session(None)
        await sess3.feed(_pcm16(0.4))
        await sess3.cancel()
        return out, short_out, await sess3.finish()

    out, short_out, cancelled_out = asyncio.run(_run_session())
    assert out == f"cuda_cohere:{len(_pcm16(0.4))}"
    assert short_out == ""
    assert cancelled_out == ""


def test_load_cuda_stt_rejects_unknown_kind():
    try:
        load_cuda_stt("cuda_unknown", transcribe_fn=lambda _p: "")
    except ValueError as exc:
        assert "cuda_unknown" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unsupported CUDA STT kind")


def test_build_listener_wires_cuda_cohere_and_nemotron_and_aic_guard(monkeypatch):
    monkeypatch.setattr(
        "cabin.pipeline.listener.build_frontend",
        lambda *_a, **_kw: Frontend([], [], [], []),
    )
    eng = _FakeListenerEngine()

    for prov in ("cuda_cohere", "cuda_nemotron"):
        cfg = Settings({
            "STT_PROVIDER": prov,
            "VOICE_PIPELINE": "pipecat",
            "VAD_ENGINE": "aic",
            "AIC_SDK_LICENSE": "lic-test",
            "AIC_ENHANCE_MODEL": "quail-vf-2.3-s-16khz",
            "AIC_SHORT_NOISE_GUARD_S": "0.85",
        })
        cuda_stt = CudaSTT(kind=prov, transcribe_fn=lambda _p: "navigate home")
        listener = build_listener(cfg, eng, fallback=cuda_stt.transcribe_sync)
        assert listener is not None
        assert isinstance(listener.stt, ParakeetCppSTTService)
        assert listener.bridge._short_noise_guard_s == 0.85


def test_short_noise_turn_guard_logic_and_bridge():
    assert is_short_noise_turn("", 0.4) is True
    assert is_short_noise_turn(".", 0.5) is True
    assert is_short_noise_turn("Oh.", 0.45) is True
    assert is_short_noise_turn("Yeah.", 0.60) is True
    assert is_short_noise_turn("Oh.", 1.20) is False
    assert is_short_noise_turn("Stop!", 0.40) is False
    assert is_short_noise_turn("Cancel", 0.50) is False
    assert is_short_noise_turn("Yes", 0.40, active_confirmation=True) is False
    assert is_short_noise_turn("Navigate home", 0.70) is False

    eng = _FakeListenerEngine()
    bridge = EngineBridge(eng, short_noise_guard_s=0.85)
    bridge._speech_s = 0.42
    bridge._on_final("Hmm.")
    assert eng.replies == []
    assert eng.dropped == 1

    eng.awaiting_confirmation = True
    bridge._speech_s = 0.42
    bridge._on_final("Yes")
    assert eng.replies == ["Yes"]
