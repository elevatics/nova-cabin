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
async def test_voice_rt_never_waits():
    s = LaneScheduler()
    await s.admit(Lane.VOICE_RT, "main")
    await asyncio.wait_for(s.admit(Lane.VOICE_RT, "main"), 0.1)
    s2 = LaneScheduler(interactive_hold="turn")
    await s2.admit(Lane.OMNI_INTERACTIVE, "vlm")
    await asyncio.wait_for(s2.admit(Lane.VOICE_RT, "main"), 0.1)


@aio
async def test_interactive_waits_for_voice_prefill_then_admits():
    s = LaneScheduler()
    v = await s.admit(Lane.VOICE_RT, "main")
    task = asyncio.create_task(s.admit(Lane.OMNI_INTERACTIVE, "vlm"))
    await asyncio.sleep(0.05)
    assert not task.done()
    assert s.snapshot()["waiting_interactive"] == 1
    s.on_first_token(v)
    t = await asyncio.wait_for(task, 0.1)
    assert t.lane is Lane.OMNI_INTERACTIVE
    snap = s.snapshot()
    assert snap["waiting_interactive"] == 0
    assert snap["interactive_holds"] == 1 and len(snap["interactive_hold_ms"]) == 1


@aio
async def test_interactive_turn_mode_waits_until_release():
    s = LaneScheduler(interactive_hold="turn")
    v = await s.admit(Lane.VOICE_RT, "main")
    task = asyncio.create_task(s.admit(Lane.OMNI_INTERACTIVE, "vlm"))
    s.on_first_token(v)
    await asyncio.sleep(0.15)
    assert not task.done()
    s.release(v)
    await asyncio.wait_for(task, 0.1)


@aio
async def test_interactive_hold_is_bounded():
    s = LaneScheduler(interactive_hold="turn", interactive_hold_max_s=0.05)
    await s.admit(Lane.VOICE_RT, "main")
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.3)
    snap = s.snapshot()
    assert snap["interactive_holds"] == 1
    assert len(snap["interactive_hold_ms"]) == 1 and snap["interactive_hold_ms"][0] >= 50


@aio
async def test_interactive_hold_deadline_counts_from_own_wait_start():
    clock = FakeClock()
    s = LaneScheduler(interactive_hold="turn", interactive_hold_max_s=1.0, clock=clock)
    await s.admit(Lane.VOICE_RT, "main")
    clock.now += 50.0
    task = asyncio.create_task(s.admit(Lane.OMNI_INTERACTIVE, "vlm"))
    await asyncio.sleep(0.15)
    assert not task.done()
    clock.now += 1.0
    await asyncio.wait_for(task, 0.3)
    assert s.snapshot()["interactive_hold_ms"] == [pytest.approx(1000.0)]


@aio
async def test_interactive_off_mode_never_waits():
    s = LaneScheduler(interactive_hold="off")
    await s.admit(Lane.VOICE_RT, "main")
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    snap = s.snapshot()
    assert snap["interactive_holds"] == 0 and snap["interactive_hold_ms"] == []


@aio
async def test_interactive_without_voice_does_not_wait_or_record():
    s = LaneScheduler()
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    assert s.snapshot()["interactive_holds"] == 0


@aio
async def test_voice_hint_and_thermal_do_not_hold_interactive():
    s = LaneScheduler(temp_c=lambda: 90.0)
    s.set_voice_hint(True)
    assert s.gate_open is False
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    assert s.snapshot()["interactive_holds"] == 0


def test_unknown_interactive_hold_mode_is_rejected():
    with pytest.raises(ValueError):
        LaneScheduler(interactive_hold="sometimes")


@aio
async def test_slice_yield_only_at_boundary_when_gate_closed():
    temps = [50.0]
    s = LaneScheduler(temp_c=lambda: temps[0])
    bg = await s.admit(Lane.BG_BOT, "vlm")
    assert s.on_tokens(bg, 10) is SliceDecision.CONTINUE
    temps[0] = 90.0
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
                         "thermal_hold", "yields", "pause_ms", "waiting_interactive",
                         "interactive_holds", "interactive_hold_ms", "power_hold", "voice_cooldown"}
    assert snap["active"] == {"voice_rt": 1, "omni_interactive": 0, "bg_bot": 0}
    assert snap["thermal_c"] == 61.5 and snap["thermal_hold"] is False
    assert snap["gate_open"] is False and snap["yields"] == 0 and snap["pause_ms"] == []


@aio
async def test_power_alarm_holds_bg_not_voice():
    alarm = [True]
    s = LaneScheduler(power_alarm=lambda: alarm[0], interactive_hold="off")
    task = asyncio.create_task(s.admit(Lane.BG_BOT, "main"))
    await asyncio.sleep(0.02)
    assert not task.done()
    voice = await asyncio.wait_for(s.admit(Lane.VOICE_RT, "main"), 0.1)
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    s.release(voice)
    assert s.snapshot()["power_hold"] is True
    assert s.snapshot()["interactive_holds"] == 0
    alarm[0] = False
    await asyncio.wait_for(task, 0.5)
    assert s.snapshot()["power_hold"] is False


def test_raising_power_alarm_reads_as_no_hold():
    def boom():
        raise OSError("sensor")

    s = LaneScheduler(power_alarm=boom)
    assert s.gate_open is True
    assert s.snapshot()["power_hold"] is False


@aio
async def test_bg_yields_at_slice_on_power_alarm():
    alarm = [False]
    s = LaneScheduler(slice_tokens=4, power_alarm=lambda: alarm[0])
    t = await s.admit(Lane.BG_BOT, "main")
    assert s.on_tokens(t, 4) is SliceDecision.CONTINUE
    alarm[0] = True
    assert s.on_tokens(t, 1) is SliceDecision.CONTINUE
    assert s.on_tokens(t, 3) is SliceDecision.YIELD


@aio
async def test_interactive_hold_max_nonpositive_is_off():
    s = LaneScheduler(interactive_hold="turn", interactive_hold_max_s=0.0)
    await s.admit(Lane.VOICE_RT, "main")
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    snap = s.snapshot()
    assert snap["interactive_holds"] == 0 and snap["interactive_hold_ms"] == []


@aio
async def test_on_first_token_ignores_non_voice_tickets():
    s = LaneScheduler()
    t = await s.admit(Lane.BG_BOT, "main")
    s.on_first_token(t)
    assert t.past_prefill is False


@aio
@pytest.mark.parametrize("mode", ["prefill", "turn"])
async def test_power_alarm_never_holds_interactive(mode):
    s = LaneScheduler(interactive_hold=mode, power_alarm=lambda: True)
    bg = asyncio.create_task(s.admit(Lane.BG_BOT, "main"))
    await asyncio.sleep(0.02)
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    snap = s.snapshot()
    assert snap["interactive_holds"] == 0 and snap["interactive_hold_ms"] == []
    assert snap["power_hold"] is True and not bg.done()
    bg.cancel()


@aio
async def test_voice_hint_expires_after_ttl():
    clock = FakeClock()
    s = LaneScheduler(clock=clock, voice_hint_ttl_s=15.0)
    s.set_voice_hint(True)
    assert s.gate_open is False
    clock.now += 15.01
    assert s.gate_open is True and s.snapshot()["voice_hint"] is False


@aio
async def test_voice_admit_clears_hint_and_release_starts_cooldown():
    clock = FakeClock()
    s = LaneScheduler(clock=clock, bg_cooldown_s=1.0)
    s.set_voice_hint(True)
    v = await s.admit(Lane.VOICE_RT, "main")
    assert s.snapshot()["voice_hint"] is False
    s.release(v)
    snap = s.snapshot()
    assert snap["gate_open"] is False and snap["voice_cooldown"] is True
    clock.now += 1.01
    assert s.gate_open is True and s.snapshot()["voice_cooldown"] is False


@aio
async def test_cooldown_waits_for_last_voice_ticket():
    clock = FakeClock()
    s = LaneScheduler(clock=clock, bg_cooldown_s=1.0)
    a = await s.admit(Lane.VOICE_RT, "main")
    b = await s.admit(Lane.VOICE_RT, "router")
    s.release(a)
    clock.now += 5.0
    assert s.snapshot()["voice_cooldown"] is False and s.gate_open is False   # b still active
    s.release(b)
    assert s.snapshot()["voice_cooldown"] is True


@aio
async def test_bg_admitted_after_cooldown_elapses():
    s = LaneScheduler(bg_cooldown_s=0.15)
    v = await s.admit(Lane.VOICE_RT, "main")
    s.release(v)
    task = asyncio.create_task(s.admit(Lane.BG_BOT, "vlm"))
    await asyncio.sleep(0.05)
    assert not task.done()
    await asyncio.wait_for(task, 0.5)


@aio
async def test_nonpositive_cooldown_is_off():
    for cd in (0.0, -1.0):
        s = LaneScheduler(bg_cooldown_s=cd)
        v = await s.admit(Lane.VOICE_RT, "main")
        s.release(v)
        assert s.gate_open is True and s.snapshot()["voice_cooldown"] is False


@aio
async def test_bg_on_other_engine_yields_at_next_token_when_voice_pending():
    s = LaneScheduler()
    bg = await s.admit(Lane.BG_BOT, "vlm")
    assert s.on_tokens(bg, 3) is SliceDecision.CONTINUE
    s.set_voice_hint(True)
    assert s.on_tokens(bg, 1) is SliceDecision.YIELD


@aio
async def test_hint_and_cooldown_never_hold_interactive():
    s = LaneScheduler(bg_cooldown_s=5.0)
    s.set_voice_hint(True)
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)
    v = await s.admit(Lane.VOICE_RT, "main")
    s.release(v)
    await asyncio.wait_for(s.admit(Lane.OMNI_INTERACTIVE, "vlm"), 0.1)


@aio
async def test_voice_pending_yield_measured_from_voice_not_earlier_thermal_close():
    clock = FakeClock()
    temp = [50.0]
    s = LaneScheduler(clock=clock, temp_c=lambda: temp[0], thermal_limit_c=78.0)
    bg = await s.admit(Lane.BG_BOT, "vlm")
    temp[0] = 90.0
    assert s.gate_open is False
    clock.now += 5.0
    s.set_voice_hint(True)
    clock.now += 0.02
    assert s.on_tokens(bg, 16) is SliceDecision.YIELD
    assert s.snapshot()["pause_ms"] == [pytest.approx(20.0)]
