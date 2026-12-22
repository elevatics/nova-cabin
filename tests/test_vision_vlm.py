"""Tests for HailoVlm lazy loading, idle unload, question allowlist, redaction, and tool wiring."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cabin.events import EventBus
from cabin.guard.classes import tool_class
from cabin.trt_broker import openai_transport
from cabin.trt_broker.client import TrtError
from cabin.vision import plugin as vision_plugin
from cabin.vision.vlm import MAX_ANSWER_CHARS, HailoVlm, TrtVlm, resolve_vlm_hef


class _FakeWorker:
    def __init__(self, reply: str = "yes<|im_end|>") -> None:
        self.shape = (64, 64, 3)
        self.dtype = "uint8"
        self.reply = reply
        self.calls: list[tuple[list, int]] = []
        self.closed = False

    def generate(self, prompt, frames, max_tokens: int, timeout_s: float = 30.0) -> str:
        self.calls.append((prompt, len(frames)))
        return self.reply

    def close(self) -> None:
        self.closed = True


def _frame() -> np.ndarray:
    return np.zeros((48, 64, 3), dtype=np.uint8)


def test_trt_structured_stream(monkeypatch):
    updates, requests = [], []
    bus = Mock()

    async def chunks(body, **kwargs):
        requests.append(body)
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        for part in ('<thi', 'nk>{"summary":"hidden"}</think>{"sum', 'mary": "A <th',
                     'ink>hidden</think>\\', '"bag\\"\\n', r'\ud83d\u', 'de80", "objects": ['):
            yield {"choices": [{"delta": {"content": part}}]}
        if body["stream"]:
            assert updates == ["A", 'A "bag"', 'A "bag" 🚀']
            bus.publish.assert_not_called()
        yield {"choices": [{"delta": {"content": '{"label":"bag","confidence":1,"box":[0,0,1,1]}]}'}}]}
        yield {"choices": []}

    daemon = SimpleNamespace(chat_completions=chunks)
    monkeypatch.setattr(openai_transport, "shared_trt_client", lambda *_: daemon)

    async def run():
        vlm = TrtVlm(sock_path="unused", bus=bus)
        try:
            result = await vlm.ask_structured_stream(_frame(), "seat_items", on_summary=updates.append)
            assert vlm.loaded and result["summary"] == updates[-1] == 'A "bag" 🚀'
            assert len(updates) == 3 and result["objects"][0]["label"] == "bag"
            bus.publish.assert_called_once_with("vlm.answer", {"question_id": "seat_items", "label": updates[-1]})
            assert result == await vlm.ask_structured(_frame(), "seat_items")
            assert requests[0]["stream"] is True
            assert requests[1] == {**requests[0], "stream": False}
        finally:
            await vlm.close()

    asyncio.run(run())


def test_trt_structured_stream_failure(monkeypatch):
    bus = Mock()
    updates = []

    async def chunks(body, **kwargs):
        yield {"choices": [{"delta": {"content": '{"summary":"partial'}}]}
        raise TrtError("engine_error", "failed")

    daemon = SimpleNamespace(chat_completions=chunks)
    monkeypatch.setattr(openai_transport, "shared_trt_client", lambda *_: daemon)
    vlm = TrtVlm(sock_path="unused", bus=bus, speed_kmh=lambda: 3)
    with pytest.raises(ValueError, match="parked"):
        asyncio.run(vlm.ask_structured_stream(_frame(), "free", free_text="What?", on_summary=updates.append))
    with pytest.raises(RuntimeError, match="stream failed"):
        asyncio.run(vlm.ask_structured_stream(_frame(), "seat_items", on_summary=updates.append))
    assert updates == ["partial"] and not vlm.loaded
    bus.publish.assert_not_called()
    asyncio.run(vlm.close())


def test_vlm_rejects_unknown_question():
    spawned: list[bool] = []

    def factory(_path):
        spawned.append(True)
        return _FakeWorker()

    vlm = HailoVlm(hef="fake.hef", worker_factory=factory)
    with pytest.raises(ValueError):
        asyncio.run(vlm.ask(_frame(), "hack_the_car"))
    assert spawned == []


def test_vlm_free_text_only_when_parked():
    speed = [5.0]
    vlm = HailoVlm(hef="fake.hef", speed_kmh=lambda: speed[0], worker_factory=lambda _p: _FakeWorker("clear"))
    with pytest.raises(ValueError):
        asyncio.run(vlm.ask(_frame(), "free", free_text="What is on the seat?"))

    speed[0] = 0.0
    ans = asyncio.run(vlm.ask(_frame(), "free", free_text="What is on the seat?"))
    assert ans == "clear"
    asyncio.run(vlm.close())


def test_vlm_answer_redacted_and_capped():
    long_pii = "Email driver@example.com or call +1 555-234-5678 " + ("x" * 120) + "<|im_end|>"
    bus = EventBus()
    vlm = HailoVlm(hef="fake.hef", bus=bus, worker_factory=lambda _p: _FakeWorker(long_pii))

    out = asyncio.run(vlm.ask(_frame(), "seat_items"))
    assert "driver@example.com" not in out
    assert "555-234-5678" not in out
    assert "<EMAIL_1>" in out
    assert "<PHONE_1>" in out
    assert len(out) <= MAX_ANSWER_CHARS
    assert bus.last("vlm.answer").data == {"question_id": "seat_items", "label": out}
    asyncio.run(vlm.close())


def test_vlm_lazy_load_and_idle_unload():
    workers: list[_FakeWorker] = []

    def factory(_path):
        w = _FakeWorker("no")
        workers.append(w)
        return w

    async def go():
        vlm = HailoVlm(hef="fake.hef", idle_s=0.05, worker_factory=factory)
        assert not vlm.loaded and workers == []
        out = await vlm.ask(_frame(), "rear_occupied")
        assert out == "no" and vlm.loaded and len(workers) == 1
        await asyncio.sleep(0.15)
        assert not vlm.loaded and workers[0].closed
        # Second ask spawns a fresh worker lazily
        await vlm.ask(_frame(), "driver_holding")
        assert vlm.loaded and len(workers) == 2
        await vlm.close()
        assert not vlm.loaded and workers[1].closed

    asyncio.run(go())


def test_vlm_hef_fallback_to_qwen2_vl(tmp_path, monkeypatch):
    genai = tmp_path / "genai"
    genai.mkdir()
    q2 = genai / "Qwen2-VL-2B-Instruct.hef"
    q2.write_bytes(b"q2")
    monkeypatch.setenv("HAILO_MODELS_DIR", str(tmp_path))

    assert resolve_vlm_hef("qwen3-vl") == q2
    q3 = genai / "Qwen3-VL-2B-Instruct.hef"
    q3.write_bytes(b"q3")
    assert resolve_vlm_hef("qwen3-vl") == q3
    assert resolve_vlm_hef("qwen2-vl") == q2


def test_vlm_tool_is_t0_and_handles_missing_camera(monkeypatch):
    assert tool_class("cabin_scene_ask") == "T0"

    registered = {}

    class _Tools:
        def extend(self, schemas, handlers, status=None):
            registered["schemas"] = schemas
            registered.update(handlers)

    class _Cam:
        ok = True

        def start(self):
            pass

        def stop(self):
            self.ok = False

        def flush_remote_power(self, timeout=None):
            pass

        def latest(self):
            return None

    class _Supervisor:
        def add(self, name, fn, restart="transient"):
            registered["sup"] = name

    class _Tracker:
        ok = False

        def __init__(self, *_factory):
            pass

        async def stop(self):
            pass

    monkeypatch.setattr(vision_plugin, "Camera", _Cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", _Tracker)
    eng = SimpleNamespace(
        cfg=SimpleNamespace(get=lambda _k, d="": d),
        events=EventBus(),
        supervisor=_Supervisor(),
        tools=_Tools(),
        closers=[],
        vehicle=SimpleNamespace(speed_mps=0.0),
    )
    vision_plugin.install(eng)
    assert "cabin_scene_ask" in registered and registered["sup"] == "dms"
    res, _, _ = asyncio.run(registered["cabin_scene_ask"]("rear_occupied"))
    assert "error" in res
    asyncio.run(eng.closers[0]())


def _offline_engine(registered, vision="on"):
    class _Tools:
        def extend(self, schemas, handlers, status=None):
            registered["names"] = [s["function"]["name"] for s in schemas]
            registered.update(handlers)

    return SimpleNamespace(
        cfg=SimpleNamespace(get=lambda k, d="": vision if k == "VISION" else d),
        tools=_Tools(),
        closers=[],
        vehicle=SimpleNamespace(speed_mps=0.0),
    )


class _LateCam:
    """Camera that is not up at install and comes up on a later start()."""

    def __init__(self, *_a, **_k) -> None:
        self.ok = False
        self.up = False
        self.starts = 0
        self.frame = None

    def start(self):
        self.starts += 1
        self.ok = self.up

    def stop(self):
        self.ok = False

    def flush_remote_power(self, timeout=None):
        pass

    def latest(self, max_age_s=2.0):
        return self.frame if self.ok else None


def test_vision_tools_register_when_camera_is_offline_and_retry_on_use(monkeypatch):
    registered: dict = {}
    cams: list = []

    class _Vlm:
        async def ask(self, frame, qid, *, free_text=None):
            return "two bags"

        async def close(self) -> None:
            pass

    class _Cam(_LateCam):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            cams.append(self)

    monkeypatch.setattr(vision_plugin, "Camera", _Cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", lambda *a: _Tracker())
    monkeypatch.setattr(vision_plugin, "make_vlm", lambda *a, **kw: _Vlm())
    eng = _offline_engine(registered)
    vision_plugin.install(eng)
    cam = cams[0]
    assert registered["names"] == ["cabin_scene_ask", "cabin_snapshot_remember"]

    res, _, _ = asyncio.run(registered["cabin_scene_ask"]("rear_occupied"))
    assert res == {"error": "cabin camera unavailable"}
    res, _, _ = asyncio.run(registered["cabin_snapshot_remember"](note="x"))
    assert res == {"error": "cabin camera unavailable"}

    cam.up = True
    cam.frame = np.zeros((8, 8, 3), np.uint8)
    res, _, _ = asyncio.run(registered["cabin_scene_ask"]("rear_occupied"))
    assert res == {"question_id": "rear_occupied", "label": "two bags"}


def test_camera_up_but_no_frame_reports_unavailable(monkeypatch):
    registered: dict = {}

    class _Cam(_LateCam):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.up = True

    monkeypatch.setattr(vision_plugin, "Camera", _Cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", lambda *a: _Tracker())
    eng = _offline_engine(registered)
    vision_plugin.install(eng)
    res, _, _ = asyncio.run(registered["cabin_scene_ask"]("rear_occupied"))
    assert res == {"error": "cabin camera unavailable"}


def test_vision_off_registers_nothing(monkeypatch):
    registered: dict = {}
    monkeypatch.setattr(vision_plugin, "Camera", _LateCam)
    eng = _offline_engine(registered, vision="off")
    vision_plugin.install(eng)
    assert registered == {} and eng.closers == []


class _Tracker:
    ok = False

    def __init__(self, *_factory):
        pass

    async def stop(self):
        pass


def test_muted_camera_is_never_restarted_and_unmute_retries(monkeypatch):
    registered: dict = {}
    cams: list = []

    class _Cam(_LateCam):
        muted = False

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            cams.append(self)

    monkeypatch.setattr(vision_plugin, "Camera", _Cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", _Tracker)
    monkeypatch.setattr(vision_plugin, "make_vlm", lambda *a, **kw: _OkVlm())
    eng = _offline_engine(registered)
    vision_plugin.install(eng)
    cam = cams[0]
    cam.up = True
    cam.frame = np.zeros((8, 8, 3), np.uint8)
    starts = cam.starts

    cam.muted = True
    for tool, args in (("cabin_scene_ask", ("rear_occupied",)), ("cabin_snapshot_remember", ())):
        res, _, _ = asyncio.run(registered[tool](*args))
        assert res == {"error": "cabin camera unavailable"}
    assert cam.starts == starts

    cam.muted = False
    res, _, _ = asyncio.run(registered["cabin_scene_ask"]("rear_occupied"))
    assert res["label"] == "two bags" and cam.starts == starts + 1


def test_concurrent_tool_calls_restart_the_camera_once(monkeypatch):
    registered: dict = {}
    cams: list = []

    class _Cam(_LateCam):
        muted = False

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            cams.append(self)

        def start(self):
            time.sleep(0.05)
            super().start()

    monkeypatch.setattr(vision_plugin, "Camera", _Cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", _Tracker)
    monkeypatch.setattr(vision_plugin, "make_vlm", lambda *a, **kw: _OkVlm())
    eng = _offline_engine(registered)
    vision_plugin.install(eng)
    cam = cams[0]
    cam.up = True
    cam.frame = np.zeros((8, 8, 3), np.uint8)
    boot_starts = cam.starts

    async def both():
        return await asyncio.gather(
            registered["cabin_scene_ask"]("rear_occupied"), registered["cabin_scene_ask"]("rear_occupied")
        )

    results = asyncio.run(both())
    assert all(r[0]["label"] == "two bags" for r in results)
    assert cam.starts == boot_starts + 1


class _OkVlm:
    async def ask(self, frame, qid, *, free_text=None):
        return "two bags"

    async def close(self) -> None:
        pass
