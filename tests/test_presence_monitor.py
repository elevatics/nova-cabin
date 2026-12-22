import asyncio

import pytest
from aio_helper import aio

from cabin.events import EventBus
from cabin.guard import get_redactor
from cabin.presence.identity import IdResult
from cabin.presence.monitor import PresenceMonitor


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Face:
    def __init__(self, present=True):
        self.present = present
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        return self.present


class Identity:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    async def check(self, timeout_s=3.0):
        self.calls += 1
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


ALEX = {"id": "alex", "name": "Alex", "role": "driver"}
PRIYA = {"id": "priya", "name": "Priya", "role": "driver"}
PROFILES = {"u-alex": ALEX, "u-priya": PRIYA}


def miss(status):
    return IdResult(False, None, False, True, status)


def match(uid):
    return IdResult(True, uid, False, True)


def rig(face, identity, **kw):
    clock = Clock()
    bus = EventBus()
    q = bus.subscribe("presence.")
    mon = PresenceMonitor(bus, face, identity, lambda: PROFILES, clock=clock, **kw)
    return mon, clock, q


def kinds(q):
    out = []
    while not q.empty():
        ev = q.get_nowait()
        out.append((ev.kind, ev.data))
    return out


@aio
async def test_arrival_requires_two_samples_then_f455():
    face, ident = Face(True), Identity(match("u-alex"))
    mon, clock, q = rig(face, ident)
    await mon.step()
    assert ident.calls == 0 and mon.state == "empty" and kinds(q) == []
    clock.now += 0.5
    await mon.step()
    assert ident.calls == 1 and mon.state == "driver"
    ev = kinds(q)
    assert [k for k, _ in ev] == ["presence.arrived"]
    assert ev[0][1]["pid"] == "alex" and ev[0][1]["role"] == "driver"
    assert ev[0][1]["method"] == "f455" and "confidence" in ev[0][1]


@aio
async def test_unknown_face_publishes_unknown():
    mon, clock, q = rig(Face(True), Identity(IdResult(False, None, False, True)))
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "unknown"
    assert [k for k, _ in kinds(q)] == ["presence.unknown"]


@aio
async def test_spoof_publishes_spoof():
    mon, clock, q = rig(Face(True), Identity(IdResult(False, None, True, True)))
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "spoof"
    assert [k for k, _ in kinds(q)] == ["presence.spoof_suspected"]


@aio
async def test_left_after_20s_absent():
    face = Face(True)
    mon, clock, q = rig(face, Identity(match("u-alex")))
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    kinds(q)
    face.present = False
    clock.now += 0.5
    await mon.step()
    clock.now += 18
    await mon.step()
    assert mon.state == "driver" and kinds(q) == []
    clock.now += 1.5
    await mon.step()
    assert mon.state == "empty"
    ev = kinds(q)
    assert [k for k, _ in ev] == ["presence.left"]
    assert ev[0][1]["pid"] == "alex" and ev[0][1]["absent_s"] >= 20


@aio
async def test_recheck_interval_and_switch_user():
    ident = Identity(match("u-alex"), match("u-alex"), match("u-priya"))
    mon, clock, q = rig(Face(True), ident, recheck_min=10)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert ident.calls == 1
    clock.now += 590
    await mon.step()
    assert ident.calls == 1
    clock.now += 11
    await mon.step()
    assert ident.calls == 2 and mon.state == "driver"
    kinds(q)
    get_redactor().redact("write to me@example.com")
    clock.now += 601
    await mon.step()
    assert ident.calls == 3
    ev = kinds(q)
    assert [k for k, _ in ev] == ["presence.left", "presence.arrived"]
    assert ev[0][1]["pid"] == "alex" and ev[1][1]["pid"] == "priya"


@aio
async def test_profile_switch_resets_the_redactor():
    red = get_redactor()
    ident = Identity(match("u-alex"), match("u-priya"))
    mon, clock, _q = rig(Face(True), ident, recheck_min=5)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    red.reset()
    red.redact("mail me at someone@example.com")
    assert red._by_placeholder
    clock.now += 301
    await mon.step()
    assert mon.state == "driver" and not red._by_placeholder


@aio
async def test_same_user_recheck_keeps_the_redactor():
    red = get_redactor()
    mon, clock, _q = rig(Face(True), Identity(match("u-alex")), recheck_min=5)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    red.reset()
    red.redact("mail me at someone@example.com")
    clock.now += 301
    await mon.step()
    assert red._by_placeholder
    red.reset()


@aio
async def test_no_camera_falls_back_to_polling():
    async def no_camera():
        return None

    ident = Identity(match("u-alex"))
    mon, clock, q = rig(no_camera, ident, recheck_min=10)
    await mon.step()
    assert ident.calls == 1 and mon.state == "driver" and not mon.camera
    assert [k for k, _ in kinds(q)] == ["presence.arrived"]
    clock.now += 1
    await mon.step()
    assert ident.calls == 1
    clock.now += 1.5
    await mon.step()
    assert ident.calls == 2
    clock.now += 30
    await mon.step()
    assert ident.calls == 3
    clock.now += 40                                     # past the first minute: only every interval now
    await mon.step()
    calls = ident.calls
    clock.now += 100
    await mon.step()
    assert ident.calls == calls
    clock.now += 600
    await mon.step()
    assert ident.calls == calls + 1


@aio
async def test_unavailable_identity_does_not_arrive_and_retries():
    ident = Identity(IdResult(False, None, False, False), match("u-alex"))
    mon, clock, q = rig(Face(True), ident)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "someone" and ident.calls == 1 and kinds(q) == []
    clock.now += 6
    await mon.step()
    assert mon.state == "driver" and ident.calls == 2


def test_interval_rejects_7():
    mon, _, _ = rig(Face(), Identity(match("u-alex")))
    with pytest.raises(ValueError):
        mon.set_interval(7)
    mon.set_interval(15)
    assert mon.recheck_min == 15
    with pytest.raises(ValueError):
        PresenceMonitor(EventBus(), Face(), Identity(), dict, recheck_min=3)


@aio
async def test_run_loop_stops_on_cancel():
    mon, _, _ = rig(Face(False), Identity(match("u-alex")))
    task = asyncio.ensure_future(mon.run())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@aio
async def test_transient_misses_retry_on_a_backoff_until_matched():
    ident = Identity(miss("Timeout"), miss("NoFaceDetected"), miss("Timeout"), miss("Timeout"), match("u-alex"))
    mon, clock, q = rig(Face(True), ident, recheck_min=10)
    await mon.step()
    clock.now += 0.5
    await mon.step()
    assert mon.state == "someone" and ident.calls == 1 and kinds(q) == []
    for gap, calls in ((1.5, 1), (0.6, 2), (3.5, 2), (0.6, 3), (7.5, 3), (0.6, 4), (14.5, 4), (0.6, 5)):
        clock.now += gap
        await mon.step()
        assert ident.calls == calls, (gap, calls)
    assert mon.state == "driver"
    assert [k for k, _ in kinds(q)] == ["presence.arrived"]


@aio
async def test_real_non_match_waits_for_the_recheck():
    ident = Identity(miss("Success"), match("u-alex"))
    mon, clock, _q = rig(Face(True), ident, recheck_min=10)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "unknown"
    clock.now += 300
    await mon.step()
    assert ident.calls == 1
    clock.now += 301
    await mon.step()
    assert ident.calls == 2 and mon.state == "driver"


@aio
async def test_spoof_is_rechecked_once_after_10s():
    ident = Identity(IdResult(False, None, True, True, "SpoofDetected"))
    mon, clock, q = rig(Face(True), ident, recheck_min=10)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert ident.calls == 1
    clock.now += 10
    await mon.step()
    assert ident.calls == 2
    clock.now += 60
    await mon.step()
    assert ident.calls == 2
    assert [k for k, _ in kinds(q)] == ["presence.spoof_suspected"]


@aio
async def test_no_camera_next_poll_starts_after_the_scan():
    clock = Clock()

    class Slow:
        calls = 0

        async def check(self, timeout_s=3.0):
            self.calls += 1
            clock.now += 3.0
            return IdResult(False, None, False, True, "Timeout")

    async def no_camera():
        return None

    slow = Slow()
    mon = PresenceMonitor(EventBus(), no_camera, slow, dict, clock=clock)
    await mon.step()
    clock.now += 1.0                                    # 1 s after the scan ended: inside the 2 s gap
    await mon.step()
    assert slow.calls == 1
    clock.now += 1.5
    await mon.step()
    assert slow.calls == 2


@aio
async def test_transitions_are_logged_with_arrival_latency(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="presence.monitor")
    mon, clock, _q = rig(Face(True), Identity(match("u-alex")))
    await mon.step()
    clock.now += 0.5
    await mon.step()
    lines = [r.getMessage() for r in caplog.records][1:]            # the first line is the start line
    assert lines == ["presence arrived pid=alex method=f455 arrival_ms=500"]
    assert "Alex" not in lines[0]


@aio
async def test_returning_driver_gets_the_short_retries_again():
    face = Face(True)
    ident = Identity(miss("Timeout"), miss("Timeout"), miss("Timeout"), miss("Timeout"), match("u-alex"),
                     miss("Timeout"))
    mon, clock, _q = rig(face, ident)
    await mon.step()
    clock.now += 0.5
    await mon.step()                                    # miss 1 (retry in 2 s)
    for gap in (2.1, 4.1, 8.1):
        clock.now += gap
        await mon.step()
    assert mon.state == "someone" and ident.calls == 4 and mon._retries == 4
    face.present = False
    clock.now += 21
    await mon.step()
    assert mon.state == "empty" and mon._retries == 0


@aio
async def test_face_link_change_rechecks_an_unknown_person_at_once():
    face = Face(True)
    ident = Identity(miss("Success"), match("u-alex"))
    mon, clock, q = rig(face, ident, recheck_min=10)
    mon._bus.publish("profiles.changed", {})                # no one in the seat yet: nothing to re-check
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "unknown" and ident.calls == 1
    kinds(q)
    mon._bus.publish("profiles.changed", {})
    await mon.step()
    assert ident.calls == 2 and mon.state == "driver"
    assert [k for k, _ in kinds(q)] == ["presence.arrived"]


@aio
async def test_face_link_change_is_ignored_for_a_confirmed_driver():
    ident = Identity(match("u-alex"))
    mon, clock, _q = rig(Face(True), ident)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    mon._bus.publish("profiles.changed", {})
    await mon.step()
    assert ident.calls == 1


@aio
async def test_mode_lines_and_unknown_reasons(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="presence.monitor")
    seq = [True, True, None, True]

    async def face():
        return seq.pop(0) if len(seq) > 1 else seq[0]

    ident = Identity(miss("Timeout"), miss("Success"), IdResult(True, "u-other", False, True))
    mon, clock, _q = rig(face, ident, recheck_min=10)
    for _ in range(4):
        await mon.step()
        clock.now += 3
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == "presence started camera=on recheck_min=10"
    assert "presence waiting pid=- reason=transient:Timeout" in lines
    assert "presence camera=off (no frames or tracker not ok)" in lines
    assert "presence camera=on" in lines


@aio
async def test_unknown_reason_not_matched_and_matched_unlinked(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="presence.monitor")
    for ident, reason in ((Identity(miss("Success")), "not_matched"),
                          (Identity(IdResult(True, "u-other", False, True, "Success")), "matched_unlinked")):
        caplog.clear()
        mon, clock, _q = rig(Face(True), ident)
        for _ in range(2):
            await mon.step()
            clock.now += 0.5
        assert f"presence unknown pid=- reason={reason}" in [r.getMessage() for r in caplog.records]


@aio
async def test_left_from_unknown_state_after_20s():
    face = Face(True)
    mon, clock, q = rig(face, Identity(miss("Success")))
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "unknown"
    kinds(q)
    face.present = False
    clock.now += 19
    await mon.step()
    assert mon.state == "unknown"
    clock.now += 2
    await mon.step()
    assert mon.state == "empty"
    ev = kinds(q)
    assert [k for k, _ in ev] == ["presence.left"] and ev[0][1]["pid"] is None and ev[0][1]["absent_s"] >= 20


@aio
async def test_sampling_continues_after_arrival_through_a_recheck_and_leaves():
    face = Face(True)
    ident = Identity(match("u-alex"))
    mon, clock, q = rig(face, ident, recheck_min=5)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    for _ in range(700):                                # 350 s with a face: crosses the 5 min recheck
        await mon.step()
        clock.now += 0.5
    assert face.calls == 702 and ident.calls == 2 and mon.state == "driver"
    kinds(q)
    face.present = False
    for _ in range(50):                                 # 25 s of empty samples
        await mon.step()
        clock.now += 0.5
    assert mon.state == "empty"
    assert [k for k, _ in kinds(q)] == ["presence.left"]


@aio
async def test_heartbeat_line_every_60s(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="presence.monitor")
    mon = PresenceMonitor(EventBus(), Face(False), Identity(match("u-alex")), dict, clock=(clock := Clock()),
                          stats=lambda: {"faces": 0, "frame_age_ms": 420})
    for _ in range(130):
        await mon.step()
        clock.now += 0.5
    ticks = [r.getMessage() for r in caplog.records if "presence tick" in r.getMessage()]
    assert len(ticks) == 1
    assert ticks[0] == ("presence tick state=empty camera=on faces=0 frame_age_ms=420 samples=121 absent_s=0")


@aio
async def test_losing_the_camera_restarts_the_fast_poll_window(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="presence.monitor")
    mode = {"cam": True}

    async def face():
        return True if mode["cam"] else None

    ident = Identity(match("u-alex"))
    mon, clock, _q = rig(face, ident, recheck_min=15)
    for _ in range(2):
        await mon.step()
        clock.now += 0.5
    clock.now += 200                                    # long past the first minute
    mode["cam"] = False
    await mon.step()
    calls = ident.calls
    assert calls == 2                                   # polled immediately on the flip
    clock.now += 2.1
    await mon.step()
    assert ident.calls == calls + 1                     # and again after 2 s, not after 15 min


@aio
async def test_a_failing_stats_callback_never_stops_the_loop():
    def boom():
        raise RuntimeError("x")

    clock = Clock()
    mon = PresenceMonitor(EventBus(), Face(False), Identity(match("u-alex")), dict, clock=clock, stats=boom)
    for _ in range(130):
        await mon.step()
        clock.now += 0.5
    assert mon.state == "empty"


@aio
async def test_set_interval_extends_and_shortens_next_check():
    ident = Identity(match("u-alex"))
    mon, clock, _q = rig(Face(True), ident, recheck_min=5)
    await mon.step()
    clock.now += 0.5
    await mon.step()
    assert ident.calls == 1
    confirmed = clock.now
    mon.set_interval(15)
    assert mon.recheck_min == 15
    assert mon._next_check == pytest.approx(confirmed + 15 * 60.0)
    clock.now = confirmed + 6 * 60.0
    await mon.step()
    assert ident.calls == 1
    mon.set_interval(5)
    assert mon._next_check == pytest.approx(confirmed + 5 * 60.0)
    await mon.step()
    assert ident.calls == 2


@aio
async def test_unlinked_greeting_is_local_and_never_grants_a_session():
    from types import SimpleNamespace
    from cabin.presence.plugin import greet

    mon, clock, _ = rig(Face(), Identity(match("fixture")))
    await mon.step()
    await mon.step()
    spoken = []

    async def speak(queue):
        spoken.append(await queue.get())
        assert await queue.get() is None

    engine = SimpleNamespace(driver_sheet=SimpleNamespace(greeting_name=lambda uid: "Pilot", consent={"face": True}),
                             emit=lambda *_: None, _speak_loop=speak)
    assert await greet(engine, mon, "Hello there, good morning.")
    assert spoken == ["Good morning, Pilot."]
    assert await greet(engine, mon, "Nova, good evening. Can you recognize me?")
    assert spoken.pop() == "Good evening, Pilot."
    assert not await greet(engine, mon, "Open the door. Can you recognize me?")
    assert mon.info()["pid"] is None and mon.state == "unknown"
    assert not await greet(engine, mon, "Hello, open the door")
    engine.driver_sheet.consent["face"] = False
    assert not await greet(engine, mon, "Hello")
    assert await greet(engine, mon, "Do you recognize me?")
    assert spoken.pop() == "I can't confirm who you are right now."
    assert len(spoken) == 1
    clock.now += 60 * mon.recheck_min
    assert not mon.greeting_match()
    mon._apply(match("fixture"), clock())
    mon.set_camera_muted(True)
    assert not mon.greeting_match()
