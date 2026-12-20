import asyncio
from types import SimpleNamespace

import numpy as np
from aio_helper import aio

from cabin.guard.classes import tool_class
from cabin.presence import plugin


class Camera:
    def __init__(self, ok=True):
        self.ok = ok

    def stop(self):
        pass

    def start(self):
        pass

    def latest(self):
        return np.zeros((480, 640, 3), np.uint8) if self.ok else None


class Tracker:
    def __init__(self, ok=True, faces=1):
        self.ok, self.n, self.starts = ok, faces, 0

    async def start(self):
        self.starts += 1
        self.ok = True

    async def stop(self):
        self.ok = False

    async def restart(self):
        await self.stop()
        await self.start()

    async def faces(self, frame):
        from cabin.vision.scrfd import Face
        return [Face((200, 100, 400, 300), 0.9, [])] * self.n


def test_tool_is_t0():
    assert tool_class("cabin_presence_get") == "T0"


@aio
async def test_face_present_none_without_camera():
    assert await plugin.make_face_present(SimpleNamespace())() is None
    eng = SimpleNamespace(camera=Camera(False), face_tracker=Tracker())
    assert await plugin.make_face_present(eng)() is None
    eng = SimpleNamespace(camera=Camera(), face_tracker=Tracker(ok=False))
    clock = [100.0]
    fp = plugin.make_face_present(eng, clock=lambda: clock[0])
    assert await fp() is True and eng.face_tracker.starts == 1   # a dead tracker is restarted
    eng.face_tracker.ok = False
    clock[0] += 5
    assert await fp() is None and eng.face_tracker.starts == 1   # restart attempts are rate limited


@aio
async def test_face_present_reports_driver_face():
    eng = SimpleNamespace(camera=Camera(), face_tracker=Tracker(faces=1))
    assert await plugin.make_face_present(eng)() is True
    eng.face_tracker.n = 0
    assert await plugin.make_face_present(eng)() is False


def test_ui_map_and_prompt_line():
    info = {"state": "driver", "name": "Alex", "since": "18:42", "camera": True, "confirmed_s": 130}
    m = plugin.ui_map(info, 10, True)
    assert m == {"state": "driver", "name": "Alex", "since": "18:42", "recheck_min": 10, "camera": True, "camera_on": True, "f455": True}
    assert plugin.prompt_line(info) == "Cabin: driver Alex present (confirmed 2 min ago)."
    assert plugin.prompt_line({**info, "confirmed_s": 5}) == "Cabin: driver Alex present (confirmed just now)."
    assert plugin.prompt_line({"state": "empty"}) == ""
    assert "unrecognised" in plugin.prompt_line({"state": "unknown"})


def test_install_registers_action_tool_and_off_switch(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.engine import Engine
    emitted = []
    eng = Engine(Settings.load(tmp_path / "e.env"), lambda k, v: emitted.append((k, v)), tmp_path, sim=True,
                 autopilot=False)
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor
    eng.events = EventBus()
    eng.supervisor = Supervisor(eng.events)
    from cabin.tools import Toolbox
    eng.tools = Toolbox(eng.cfg, None, None, None, None, eng.vehicle)
    plugin.install(eng)
    assert "presence_interval" in eng.action_handlers
    assert "camera_toggle" in eng.action_handlers
    assert any(s["function"]["name"] == "cabin_presence_get" for s in eng.tools.schemas)
    assert "presence" in eng.supervisor._children


def test_plugins_off_presence_installs_nothing(monkeypatch, tmp_path):
    from cabin import plugins
    from cabin.config import Settings
    from cabin.engine import Engine
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor
    from cabin.tools import Toolbox

    monkeypatch.setenv("NOVA_PLUGINS_OFF", "presence")
    eng = Engine(Settings.load(tmp_path / "e.env"), lambda k, v: None, tmp_path, sim=True, autopilot=False)
    eng.events = EventBus()
    eng.supervisor = Supervisor(eng.events)
    eng.tools = Toolbox(eng.cfg, None, None, None, None, eng.vehicle)
    monkeypatch.setattr(plugins, "MODULES", ("cabin.presence.plugin",))
    assert plugins.load(eng) == []
    assert "presence_interval" not in eng.action_handlers
    assert "camera_toggle" not in eng.action_handlers
    assert not any(s["function"]["name"] == "cabin_presence_get" for s in eng.tools.schemas)
    assert "presence" not in eng.supervisor._children
    assert getattr(eng, "presence", None) is None


@aio
async def test_tracker_restart_clears_budgets():
    from cabin.vision.face_track import HailoFaceTracker

    class Det:
        def detect(self, frame):
            return []

    tr = HailoFaceTracker(Det)
    await tr.start()
    tr._timeouts, tr._errors, tr._rebuilt = 3, 2, True
    tr.ok = False
    await tr.restart()
    assert tr.ok and (tr._timeouts, tr._errors, tr._rebuilt, tr._pending) == (0, 0, False, None)
    await tr.stop()


@aio
async def test_stop_does_not_wait_on_a_hung_detector():
    import threading
    import time

    from cabin.vision.face_track import HailoFaceTracker

    release = threading.Event()
    built = []

    class Det:
        def __init__(self, hang):
            self.hang = hang

        def detect(self, frame):
            if self.hang:
                release.wait(30)
            return []

        def close(self):
            pass

    def factory():
        built.append(Det(hang=not built))
        return built[-1]

    tr = HailoFaceTracker(factory)
    tr.timeout = 0.1
    try:
        await tr.start()
        assert await tr.faces(np.zeros((8, 8, 3), np.uint8)) == []       # the call hangs and times out
        t0 = time.monotonic()
        await tr.stop()                                                   # the closer path
        assert time.monotonic() - t0 < 2.6 and not tr.ok
        await tr.start()                                                  # a fresh worker, not queued behind
        assert tr.ok and len(built) == 2 and built[1].hang is False
        assert await tr.faces(np.zeros((8, 8, 3), np.uint8)) == []
        assert tr.ok
    finally:
        release.set()
        await tr.stop()


@aio
async def test_restart_is_skipped_while_the_old_call_is_still_hung():
    import threading

    from cabin.vision.face_track import HailoFaceTracker

    release = threading.Event()
    built = []

    class Det:
        def detect(self, frame):
            release.wait(30)
            return []

        def close(self):
            pass

    def factory():
        built.append(Det())
        return built[-1]

    tr = HailoFaceTracker(factory)
    tr.timeout = 0.1
    try:
        await tr.start()
        await tr.faces(np.zeros((8, 8, 3), np.uint8))     # hangs, times out, stays pending
        for _ in range(3):
            await tr.restart()
        assert len(built) == 1 and not tr.ok              # nothing rebuilt, no handle abandoned
        release.set()
        await asyncio.sleep(0.2)
        await tr.restart()
        assert tr.ok and len(built) == 2
    finally:
        release.set()
        await tr.stop()


def test_profiles_announce_face_link_changes(tmp_path):
    from cabin.config import Settings
    from cabin.driver.profiles import Profiles
    from cabin.events import EventBus

    bus = EventBus()
    q = bus.subscribe("profiles.")
    eng = SimpleNamespace(events=bus)
    prof = Profiles(tmp_path, vault_root=tmp_path, cfg=Settings.load(tmp_path / "e.env"), engine=eng)
    prof.upsert("alex", "Alex", "driver")
    prof.link_face("alex", "face1")
    prof.unlink_face("alex")
    assert [q.get_nowait().kind for _ in range(q.qsize())] == ["profiles.changed", "profiles.changed"]


@aio
async def test_stalled_stream_flips_to_no_camera_after_3s():
    class Stalled(Camera):
        def latest(self):
            return None

        def frame_age_s(self):
            return 9.0

    clock = [100.0]
    eng = SimpleNamespace(camera=Stalled(), face_tracker=Tracker())
    fp = plugin.make_face_present(eng, clock=lambda: clock[0])
    assert await fp() is None                           # nothing sampled yet: no verdict, not "present"
    clock[0] += 2.9
    assert await fp() is None
    clock[0] += 0.2
    assert await fp() is None                           # more than 3 s without a frame: camera mode off
    assert fp.stats() == {"faces": 0, "frame_age_ms": 9000}


@aio
async def test_short_frame_gap_keeps_the_last_verdict():
    class Flaky(Camera):
        frame = True

        def latest(self):
            return super().latest() if self.frame else None

    cam = Flaky()
    eng = SimpleNamespace(camera=cam, face_tracker=Tracker())
    clock = [0.0]
    fp = plugin.make_face_present(eng, clock=lambda: clock[0])
    assert await fp() is True
    cam.frame = False
    clock[0] += 1.0
    assert await fp() is True
    clock[0] += 3.1
    assert await fp() is None


@aio
async def test_camera_is_reopened_at_most_every_30s():
    class Reopenable(Camera):
        def __init__(self):
            super().__init__(ok=False)
            self.starts = self.stops = 0
            self.works = False

        def stop(self):
            self.stops += 1

        def start(self):
            self.starts += 1
            self.ok = self.works

    cam = Reopenable()
    eng = SimpleNamespace(camera=cam, face_tracker=Tracker())
    clock = [0.0]
    fp = plugin.make_face_present(eng, clock=lambda: clock[0])
    assert await fp() is None and (cam.stops, cam.starts) == (1, 1)
    clock[0] += 29
    assert await fp() is None and cam.starts == 1
    cam.works = True
    clock[0] += 2
    assert await fp() is True and cam.starts == 2 and cam.ok


class Reopenable(Camera):
    def __init__(self, ok=True, age=None):
        super().__init__(ok)
        self.age = age
        self.starts = 0
        self.stops = 0
        self.works = True

    def stop(self):
        self.stops += 1

    def start(self):
        self.starts += 1
        self.ok = self.works

    def frame_age_s(self):
        return self.age


@aio
async def test_camera_with_a_wedged_grab_is_reopened():
    cam = Reopenable(ok=True, age=9.0)
    eng = SimpleNamespace(camera=cam, face_tracker=Tracker())
    clock = [0.0]
    fp = plugin.make_face_present(eng, clock=lambda: clock[0])
    assert await fp() is True and cam.starts == 0       # 9 s old: still within tolerance
    cam.age = 11.0
    assert await fp() is True and cam.starts == 1       # ok=True but no frame for >10 s: reopened


@aio
async def test_wedged_camera_open_does_not_stall_presence(monkeypatch):
    import threading
    release = threading.Event()

    class Wedged(Reopenable):
        def start(self):
            self.starts += 1
            release.wait(5)

    monkeypatch.setattr(plugin, "CAMERA_OPEN_TIMEOUT_S", 0.2)
    cam = Wedged(ok=False)
    eng = SimpleNamespace(camera=cam, face_tracker=Tracker())
    clock = [0.0]
    fp = plugin.make_face_present(eng, clock=lambda: clock[0])
    try:
        assert await asyncio.wait_for(fp(), 2.0) is None
        clock[0] += 31
        assert await fp() is None and cam.starts == 1   # the first open is still stuck: no second one
    finally:
        release.set()
        await asyncio.sleep(0.1)


@aio
async def test_reopen_in_flight_at_shutdown_stops_the_camera_again():
    cam = Reopenable(ok=False)
    closed = [False]
    eng = SimpleNamespace(camera=cam, face_tracker=Tracker())
    fp = plugin.make_face_present(eng, clock=lambda: 0.0, closed=lambda: closed[0])
    orig = cam.start

    def start_then_close():
        orig()
        closed[0] = True

    cam.start = start_then_close
    assert await fp() is None
    assert cam.starts == 1 and cam.stops == 2


@aio
async def test_camera_toggle_stops_and_restarts_camera_and_suppresses_reopen(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor
    from cabin.presence.identity import IdResult

    class FakeCam(Reopenable):
        def stop(self):
            super().stop()
            self.ok = False

    class FakeIdentity:
        available = True

        def __init__(self):
            self.calls = 0

        async def check(self):
            self.calls += 1
            return IdResult(matched=False, user_id=None, spoof=False, available=True)

    class FakeTools:
        def extend(self, *_args, **_kwargs):
            pass

    cam = FakeCam(ok=True)
    ident = FakeIdentity()
    monkeypatch.setattr(plugin, "F455Identity", lambda _eng: ident)
    emitted = []
    bus = EventBus()
    eng = SimpleNamespace(
        cfg=Settings.load(tmp_path / "e.env"),
        events=bus,
        supervisor=Supervisor(bus),
        tools=FakeTools(),
        camera=cam,
        face_tracker=Tracker(),
        system_extra=[],
        action_handlers={},
        closers=[],
        emit=lambda k, v: emitted.append((k, v)),
    )
    plugin.install(eng)

    await eng.action_handlers["camera_toggle"]({})
    assert cam.stops == 1
    assert cam.ok is False
    presence_events = [v for k, v in emitted if k == "presence"]
    assert presence_events[-1]["camera"] is False

    await eng.presence.step()
    await eng.presence.step()
    assert cam.starts == 0
    assert ident.calls == 0

    await eng.action_handlers["camera_toggle"]({})
    assert cam.starts == 1
    assert cam.ok is True
    presence_events = [v for k, v in emitted if k == "presence"]
    assert presence_events[-1]["camera"] is True


@aio
async def test_camera_toggle_explicit_enabled_payload(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor
    from cabin.presence.identity import IdResult

    class FakeCam(Reopenable):
        def stop(self):
            super().stop()
            self.ok = False

    class FakeIdentity:
        available = True

        async def check(self):
            return IdResult(matched=False, user_id=None, spoof=False, available=True)

    class FakeTools:
        def extend(self, *_args, **_kwargs):
            pass

    cam = FakeCam(ok=True)
    monkeypatch.setattr(plugin, "F455Identity", lambda _eng: FakeIdentity())
    emitted = []
    bus = EventBus()
    eng = SimpleNamespace(
        cfg=Settings.load(tmp_path / "e.env"),
        events=bus,
        supervisor=Supervisor(bus),
        tools=FakeTools(),
        camera=cam,
        face_tracker=Tracker(),
        system_extra=[],
        action_handlers={},
        closers=[],
        emit=lambda k, v: emitted.append((k, v)),
    )
    plugin.install(eng)

    await eng.action_handlers["camera_toggle"]({"enabled": False})
    await eng.action_handlers["camera_toggle"]({"enabled": False})
    assert cam.ok is False
    assert [v for k, v in emitted if k == "presence"][-1]["camera"] is False

    await eng.action_handlers["camera_toggle"]({"enabled": True})
    await eng.action_handlers["camera_toggle"]({"enabled": True})
    assert cam.ok is True
    assert [v for k, v in emitted if k == "presence"][-1]["camera"] is True


@aio
async def test_presence_interval_emits_toast_and_persists_across_reinstall(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor

    monkeypatch.setenv("NOVA_CABIN_DATA", str(tmp_path))
    monkeypatch.setattr(plugin, "F455Identity", lambda _eng: SimpleNamespace(available=True))
    emitted = []
    bus = EventBus()

    def make_eng():
        return SimpleNamespace(
            cfg=Settings.load(tmp_path / "e.env"),
            events=bus,
            supervisor=Supervisor(bus),
            tools=SimpleNamespace(extend=lambda *_a, **_kw: None),
            system_extra=[],
            action_handlers={},
            closers=[],
            emit=lambda k, v: emitted.append((k, v)),
        )

    eng1 = make_eng()
    plugin.install(eng1)
    await eng1.action_handlers["presence_interval"]({"minutes": 15})
    assert eng1.presence.recheck_min == 15
    assert ("toast", "Presence re-check every 15 min") in emitted

    eng2 = make_eng()
    plugin.install(eng2)
    assert eng2.presence.recheck_min == 15


@aio
async def test_camera_toggle_mutes_the_scene_tools(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor
    from cabin.vision import plugin as vision_plugin

    class FakeCam(Reopenable):
        def stop(self):
            super().stop()
            self.ok = False

        def latest(self, max_age_s=2.0):
            return np.zeros((8, 8, 3), np.uint8) if self.ok else None

    class FakeTools:
        def __init__(self):
            self.handlers = {}

        def extend(self, _schemas, handlers, _status=None):
            self.handlers.update(handlers)

    class Vlm:
        async def ask(self, frame, qid, *, free_text=None):
            return "bag"

        async def close(self):
            pass

    cam = FakeCam(ok=True)
    monkeypatch.setattr(vision_plugin, "Camera", lambda *a, **k: cam)
    monkeypatch.setattr(vision_plugin, "HailoFaceTracker", Tracker)
    monkeypatch.setattr(vision_plugin, "make_vlm", lambda *a, **k: Vlm())
    bus = EventBus()
    tools = FakeTools()
    eng = SimpleNamespace(
        cfg=Settings.load(tmp_path / "e.env"), events=bus, supervisor=Supervisor(bus), tools=tools,
        face_tracker=Tracker(), system_extra=[], action_handlers={}, closers=[],
        emit=lambda k, v: None, vehicle=SimpleNamespace(speed_mps=0.0),
    )
    vision_plugin.install(eng)
    plugin.install(eng)
    starts = cam.starts

    await eng.action_handlers["camera_toggle"]({"enabled": False})
    res, _, _ = await tools.handlers["cabin_scene_ask"]("rear_occupied")
    assert res == {"error": "cabin camera unavailable"}
    assert cam.starts == starts

    await eng.action_handlers["camera_toggle"]({"enabled": True})
    res, _, _ = await tools.handlers["cabin_scene_ask"]("rear_occupied")
    assert res["label"] == "bag"


class _SlowCamera(Camera):
    """A remote camera whose frame fetch blocks, like an HTTP GET to an unreachable peripheral."""

    def latest(self):
        import time
        time.sleep(0.4)
        return super().latest()


async def _ticks_during(coro, period=0.02):
    ticks = 0
    task = asyncio.ensure_future(coro)
    while not task.done():
        await asyncio.sleep(period)
        ticks += 1
    return await task, ticks


@aio
async def test_face_present_fetches_frame_off_the_event_loop():
    eng = SimpleNamespace(camera=_SlowCamera(), face_tracker=Tracker(faces=1))
    found, ticks = await _ticks_during(plugin.make_face_present(eng)())
    assert found is True
    assert ticks >= 10          # the loop kept running while the frame was fetched


def test_ui_map_reports_camera_power_apart_from_the_tracker():
    info = {"state": "unknown", "name": "", "since": 0, "camera": False}
    m = plugin.ui_map(info, 10, True, camera_on=True)
    assert m["camera"] is False and m["camera_on"] is True
    assert plugin.ui_map(info, 10, True)["camera_on"] is False


@aio
async def test_camera_without_tracker_publishes_on_and_a_tap_switches_it_off(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor

    class FakeCam(Reopenable):
        def stop(self):
            super().stop()
            self.ok = False

    class FakeTools:
        def extend(self, *_args, **_kwargs):
            pass

    cam = FakeCam(ok=True)
    monkeypatch.setattr(plugin, "F455Identity", lambda _eng: SimpleNamespace(available=True))
    emitted = []
    bus = EventBus()
    eng = SimpleNamespace(
        cfg=Settings.load(tmp_path / "e.env"), events=bus, supervisor=Supervisor(bus), tools=FakeTools(),
        camera=cam, face_tracker=None, system_extra=[], action_handlers={}, closers=[],
        emit=lambda k, v: emitted.append((k, v)),
    )
    plugin.install(eng)
    eng.presence._on_change()
    last = [v for k, v in emitted if k == "presence"][-1]
    assert last["camera_on"] is True

    await eng.action_handlers["camera_toggle"]({})
    assert cam.stops == 1
    last = [v for k, v in emitted if k == "presence"][-1]
    assert last["camera_on"] is False

    await eng.action_handlers["camera_toggle"]({})
    assert cam.starts == 1
    assert [v for k, v in emitted if k == "presence"][-1]["camera_on"] is True


@aio
async def test_tap_on_a_camera_that_is_down_but_not_muted_turns_it_on(monkeypatch, tmp_path):
    from cabin.config import Settings
    from cabin.events import EventBus
    from cabin.orchestra import Supervisor

    class FakeTools:
        def extend(self, *_args, **_kwargs):
            pass

    cam = Reopenable(ok=False)
    monkeypatch.setattr(plugin, "F455Identity", lambda _eng: SimpleNamespace(available=True))
    bus = EventBus()
    eng = SimpleNamespace(
        cfg=Settings.load(tmp_path / "e.env"), events=bus, supervisor=Supervisor(bus), tools=FakeTools(),
        camera=cam, face_tracker=None, system_extra=[], action_handlers={}, closers=[], emit=lambda k, v: None,
    )
    plugin.install(eng)
    await eng.action_handlers["camera_toggle"]({})
    assert cam.starts == 1 and cam.stops == 0
