"""Mic and player callbacks must stay quiet after close, including against a closed loop."""
from __future__ import annotations

import asyncio

import numpy as np

from cabin import audio


class _Stream:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.stopped = False
        self.closed = False
        self.latency = 0.01

    def start(self) -> None:
        return None

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def test_mic_callback_after_close_does_not_reach_the_loop(monkeypatch) -> None:
    seen: list[object] = []
    holder: dict[str, _Stream] = {}

    def input_stream(**kwargs):
        holder["s"] = _Stream(kwargs["callback"])
        return holder["s"]

    monkeypatch.setattr(audio, "sd", type("SD", (), {
        "InputStream": staticmethod(input_stream),
        "query_devices": staticmethod(lambda *a, **k: {"name": "fake", "default_samplerate": 16000}),
    }))
    mic = audio.Microphone(seen.append)
    assert mic.available
    frame = np.zeros((audio.FRAME, 1), np.float32)
    holder["s"].callback(frame, audio.FRAME, None, None)
    assert seen
    mic.close()
    seen.clear()
    holder["s"].callback(frame, audio.FRAME, None, None)
    assert seen == []
    assert holder["s"].closed


def test_player_callback_after_close_is_silent(monkeypatch) -> None:
    monkeypatch.delenv("NOVA_AUDIO_MUTE", raising=False)
    holder: dict[str, _Stream] = {}

    def output_stream(**kwargs):
        holder["s"] = _Stream(kwargs["callback"])
        return holder["s"]

    monkeypatch.setattr(audio, "sd", type("SD", (), {
        "OutputStream": staticmethod(output_stream),
        "query_devices": staticmethod(lambda *a, **k: {"default_samplerate": 24000}),
    }))
    player = audio.Player()
    player.enqueue(np.ones(2400, np.float32), final=True)
    player.close()
    out = np.ones((32, 1), np.float32)
    holder["s"].callback(out, 32, None, None)
    assert float(np.max(np.abs(out))) == 0.0


def test_engine_callback_survives_a_closed_loop() -> None:
    loop = asyncio.new_event_loop()
    errors: list[str] = []

    def on_frame(_frame) -> None:
        try:
            loop.call_soon_threadsafe(lambda: None)
        except RuntimeError as exc:
            errors.append(str(exc))

    guarded = audio.guard_loop_callback(loop, on_frame)
    loop.close()
    guarded(np.zeros(audio.FRAME, np.float32))
    assert errors == []


def test_loop_closes_during_callback_dispatch() -> None:
    loop = asyncio.new_event_loop()

    def dispatch():
        loop.close()
        loop.call_soon_threadsafe(lambda: None)

    audio.guard_loop_callback(loop, dispatch)()


def test_system_output_is_independent_of_input():
    assert audio.resolve_device("system", kind="output") is None
    assert audio.resolve_device("default", kind="output") is None
    assert audio.resolve_device("7", kind="output") == 7
