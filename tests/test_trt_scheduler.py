import asyncio

import pytest
from aio_helper import aio

from cabin.trt_broker.scheduler import (
    NATIVE_PRIORITY,
    Lane,
    LaneScheduler,
    SliceDecision,
    parse_lane,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@aio
async def test_bg_waits_while_voice_active_and_resumes():
    s = LaneScheduler()
    v = await s.admit(Lane.VOICE_RT, "main")
    task = asyncio.create_task(s.admit(Lane.BG_BOT, "main"))
    await asyncio.sleep(0.02)
    assert not task.done() and s.gate_open is False
    assert s.snapshot()["waiting_bg"] == 1
    s.release(v)
    t = await asyncio.wait_for(task, 0.5)
    assert t.lane is Lane.BG_BOT
    assert s.snapshot()["waiting_bg"] == 0


@aio
async def test_other_lanes_never_wait():
    s = LaneScheduler()
    await s.admit(Lane.VOICE_RT, "main")
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    await asyncio.wait_for(s.admit(Lane.VOICE_RT, "main"), 0.1)


@aio
async def test_slice_yield_only_at_boundary_when_gate_closed():
    s = LaneScheduler()
    bg = await s.admit(Lane.BG_BOT, "vlm")
    assert s.on_tokens(bg, 10) is SliceDecision.CONTINUE
    await s.admit(Lane.VOICE_RT, "main")
    assert s.on_tokens(bg, 5) is SliceDecision.CONTINUE
    assert s.on_tokens(bg, 1) is SliceDecision.YIELD
    assert s.snapshot()["yields"] == 1 and len(s.snapshot()["pause_ms"]) == 1


@aio
async def test_bg_yields_at_next_report_when_voice_shares_engine():
    s = LaneScheduler()
    bg = await s.admit(Lane.BG_BOT, "main")
    assert s.on_tokens(bg, 3) is SliceDecision.CONTINUE
    v = await s.admit(Lane.VOICE_RT, "main")
    assert s.on_tokens(bg, 1) is SliceDecision.YIELD
    s.release(v)


@aio
async def test_native_pause_tickets_never_yield():
    s = LaneScheduler()
    bg = await s.admit(Lane.BG_BOT, "main", native_pause=True)
    await s.admit(Lane.VOICE_RT, "main")
    assert all(s.on_tokens(bg, 16) is SliceDecision.CONTINUE for _ in range(4))


@aio
async def test_voice_and_omni_never_yield():
    s = LaneScheduler()
    v = await s.admit(Lane.VOICE_RT, "main")
    o = await s.admit(Lane.OMNI_INTERACTIVE, "main")
    assert s.on_tokens(v, 32) is SliceDecision.CONTINUE
    assert s.on_tokens(o, 32) is SliceDecision.CONTINUE


@aio
async def test_large_report_crossing_several_boundaries_yields_once():
    s = LaneScheduler()
    bg = await s.admit(Lane.BG_BOT, "vlm")
    await s.admit(Lane.VOICE_RT, "main")
    assert s.on_tokens(bg, 40) is SliceDecision.YIELD
    assert s.snapshot()["yields"] == 1


@aio
async def test_pause_latency_measured_from_gate_close():
    clock = FakeClock()
    s = LaneScheduler(clock=clock)
    bg = await s.admit(Lane.BG_BOT, "vlm")
    s.set_voice_hint(True)
    assert s.gate_open is False
    clock.now += 0.145
    assert s.on_tokens(bg, 16) is SliceDecision.YIELD
    assert s.snapshot()["pause_ms"] == [pytest.approx(145.0)]


@aio
async def test_same_engine_pause_latency_from_voice_admit():
    clock = FakeClock()
    s = LaneScheduler(clock=clock)
    bg = await s.admit(Lane.BG_BOT, "main")
    clock.now += 5.0
    await s.admit(Lane.VOICE_RT, "main")
    clock.now += 0.02
    assert s.on_tokens(bg, 1) is SliceDecision.YIELD
    assert s.snapshot()["pause_ms"] == [pytest.approx(20.0)]


@aio
async def test_voice_hint_closes_gate():
    s = LaneScheduler()
    assert s.gate_open is True
    s.set_voice_hint(True)
    assert s.gate_open is False
    assert s.snapshot()["voice_hint"] is True
    s.set_voice_hint(False)
    assert s.gate_open is True


@aio
async def test_voice_hint_release_wakes_waiting_bg():
    s = LaneScheduler()
    s.set_voice_hint(True)
    task = asyncio.create_task(s.admit(Lane.BG_BOT, "main"))
    await asyncio.sleep(0.02)
    assert not task.done()
    s.set_voice_hint(False)
    await asyncio.wait_for(task, 0.5)


@aio
async def test_release_is_idempotent():
    s = LaneScheduler()
    v = await s.admit(Lane.VOICE_RT, "main")
    s.release(v)
    s.release(v)
    assert s.snapshot()["active"]["voice_rt"] == 0
    assert s.gate_open is True


@aio
async def test_thermal_hold_blocks_bg_admission_until_cool():
    temps = [80.0]
    s = LaneScheduler(temp_c=lambda: temps[0])
    task = asyncio.create_task(s.admit(Lane.BG_BOT, "main"))
    await asyncio.sleep(0.02)
    assert not task.done()
    temps[0] = 60.0
    await asyncio.wait_for(task, 0.5)


def test_thermal_hold_with_hysteresis():
    temps = [79.0]
    s = LaneScheduler(temp_c=lambda: temps[0])
    assert s.gate_open is False
    temps[0] = 76.0
    assert s.gate_open is False
    temps[0] = 74.9
    assert s.gate_open is True


def test_temperature_none_or_raising_never_holds():
    assert LaneScheduler(temp_c=lambda: None).gate_open is True

    def boom():
        raise OSError("sensor")

    assert LaneScheduler(temp_c=boom).gate_open is True


def test_native_priority_and_parse_lane():
    assert NATIVE_PRIORITY[Lane.VOICE_RT] == -1 and NATIVE_PRIORITY[Lane.BG_BOT] == 1
    assert NATIVE_PRIORITY[Lane.OMNI_INTERACTIVE] == 0
    assert parse_lane("omni_interactive") is Lane.OMNI_INTERACTIVE
    with pytest.raises(ValueError):
        parse_lane("fast")


@aio
async def test_snapshot_shape():
    s = LaneScheduler(temp_c=lambda: 61.5)
    await s.admit(Lane.VOICE_RT, "main")
    snap = s.snapshot()
    assert set(snap) == {"active", "waiting_bg", "gate_open", "voice_hint", "thermal_c",
                         "thermal_hold", "yields", "pause_ms"}
    assert snap["active"] == {"voice_rt": 1, "omni_interactive": 0, "bg_bot": 0}
    assert snap["thermal_c"] == 61.5 and snap["thermal_hold"] is False
    assert snap["gate_open"] is False and snap["yields"] == 0 and snap["pause_ms"] == []
