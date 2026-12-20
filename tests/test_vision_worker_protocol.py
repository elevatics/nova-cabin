import asyncio
import time

import pytest

from cabin.vision import hailo_models
from cabin.vision.face_track import HailoFaceTracker
from cabin.vision.scrfd import Face

FRAME = object()


class FakeDetector:
    def __init__(self, fail=False, delay=0.0):
        self.fail, self.delay = fail, delay

    def detect(self, rgb):
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("hailo down")
        return [Face((1.0, 2.0, 3.0, 4.0), 0.9, [(0.0, 0.0)] * 5)]


def test_hef_lookup_finds_cv_and_names_missing_path(tmp_path, monkeypatch):
    (tmp_path / "cv").mkdir()
    (tmp_path / "cv" / "scrfd_10g.hef").write_bytes(b"x")
    monkeypatch.setenv("HAILO_MODELS_DIR", str(tmp_path))
    assert hailo_models.models_dir() == tmp_path
    assert hailo_models.hef("scrfd_10g.hef") == tmp_path / "cv" / "scrfd_10g.hef"
    with pytest.raises(FileNotFoundError) as exc:
        hailo_models.hef("nope.hef")
    assert str(tmp_path / "cv" / "nope.hef") in str(exc.value)


def test_tracker_uses_fake_detector_and_times_out():
    async def go():
        t = HailoFaceTracker(detector_factory=lambda: FakeDetector())
        await t.start()
        assert t.ok
        assert len(await t.faces(FRAME)) == 1
        await t.stop()
        slow = HailoFaceTracker(detector_factory=lambda: FakeDetector(delay=0.4))
        slow.timeout = 0.05
        await slow.start()
        assert await slow.faces(FRAME) == []
        await slow.stop()

    asyncio.run(go())


def test_tracker_rebuilds_once_then_not_ok():
    built = []

    def factory():
        built.append(1)
        return FakeDetector(fail=True)

    async def go():
        t = HailoFaceTracker(detector_factory=factory)
        await t.start()
        for _ in range(3):
            assert await t.faces(FRAME) == []
        assert len(built) == 2 and t.ok
        for _ in range(3):
            assert await t.faces(FRAME) == []
        assert len(built) == 2 and not t.ok
        await t.stop()

    asyncio.run(go())


def test_tracker_not_ok_without_hailo_platform():
    def factory():
        raise ImportError("hailo_platform")

    async def go():
        t = HailoFaceTracker(detector_factory=factory)
        await t.start()
        assert not t.ok
        assert await t.faces(FRAME) == []

    asyncio.run(go())


def test_tracker_hung_detector_goes_not_ok_without_queueing():
    calls = []

    class Hung:
        def detect(self, rgb):
            calls.append(1)
            time.sleep(0.5)
            return []

    async def go():
        t = HailoFaceTracker(detector_factory=Hung)
        t.timeout = 0.02
        await t.start()
        for _ in range(3):
            assert await t.faces(FRAME) == []
        assert not t.ok
        assert len(calls) == 1
        await t.stop()

    asyncio.run(go())


def test_rebuild_closes_old_detector_and_start_is_idempotent():
    made = []

    class D(FakeDetector):
        def __init__(self):
            super().__init__(fail=True)
            self.closed = False
            made.append(self)

        def close(self):
            self.closed = True

    async def go():
        t = HailoFaceTracker(detector_factory=D)
        await t.start()
        await t.start()
        assert len(made) == 1
        for _ in range(3):
            await t.faces(FRAME)
        assert len(made) == 2 and made[0].closed
        await t.stop()

    asyncio.run(go())


def test_plugin_registers_closer(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from cabin.vision import plugin

    class Cam:
        ok = True
        stopped = False

        def start(self):
            pass

        def stop(self):
            Cam.stopped = True

        def flush_remote_power(self, timeout=None):
            pass

    monkeypatch.setattr(plugin, "Camera", Cam)
    eng = SimpleNamespace(cfg=SimpleNamespace(get=lambda k, d="": d), closers=[])
    plugin.install(eng)
    assert len(eng.closers) == 1
    asyncio.run(eng.closers[0]())
    assert Cam.stopped


@pytest.mark.parametrize("mode", ["hang", "raise"])
def test_closer_releases_camera_when_tracker_stop_fails(monkeypatch, mode):
    from types import SimpleNamespace

    from cabin.vision import plugin

    class Cam:
        ok = True
        stopped = False

        def start(self):
            pass

        def stop(self):
            Cam.stopped = True

        def flush_remote_power(self, timeout=None):
            pass

    class Tracker:
        def __init__(self, *_factory):
            pass

        async def stop(self):
            if mode == "hang":
                await asyncio.sleep(10)
            raise RuntimeError("boom")

    monkeypatch.setattr(plugin, "Camera", Cam)
    monkeypatch.setattr(plugin, "HailoFaceTracker", Tracker)
    eng = SimpleNamespace(cfg=SimpleNamespace(get=lambda k, d="": d), closers=[])
    plugin.install(eng)

    async def go():
        with pytest.raises((TimeoutError, RuntimeError)):
            await asyncio.wait_for(eng.closers[0](), 0.1)

    asyncio.run(go())
    assert Cam.stopped
