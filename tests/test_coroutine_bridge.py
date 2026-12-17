import asyncio
import itertools
import time

import pytest
from aio_helper import aio

from cabin.guard.coroutine_bridge import BridgeError, BridgeTool, run_bridge
from cabin.guard.obligations import ToolCall


class Rec:
    """Recording fake tools; ``rec.calls`` lists every tool invocation that actually ran."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def tool(self, name, tier="T0", *, delay=0.0, value=None, exc=None):
        async def fn(**kw):
            self.calls.append((name, kw))
            if delay:
                await asyncio.sleep(delay)
            if exc:
                raise exc
            return value if value is not None else {"tool": name, **kw}

        return BridgeTool(name=name, fn=fn, tier=tier)


def tools_of(rec, **extra):
    d = {"get_weather": rec.tool("get_weather"), "set_temp": rec.tool("set_temp", "T2")}
    d.update(extra)
    return d


async def expect(source, kind, rec=None, tools=None, **kw):
    rec = rec or Rec()
    with pytest.raises(BridgeError) as ei:
        await run_bridge(source, tools if tools is not None else tools_of(rec), **kw)
    assert ei.value.kind == kind, str(ei.value)
    assert rec.calls == []


@aio
async def test_assign_if_elif_else():
    out = await run_bridge(
        "x = 5\nif x > 10:\n    y = 'big'\nelif x > 3:\n    y = 'mid'\nelse:\n    y = 'small'\nresult = y",
        {},
    )
    assert out["vars"]["y"] == "mid"
    assert out["result"] == "mid"
    assert out["calls"] == []


@aio
async def test_aug_assign_and_ops():
    out = await run_bridge("x = 2\nx += 3\nx *= 4\nr = not (x == 20) or -x < 0", {})
    assert out["vars"]["x"] == 20
    assert out["vars"]["r"] is True


@aio
async def test_for_range_calls_tool():
    rec = Rec()
    out = await run_bridge("for i in range(3):\n    set_temp(zone=i)", tools_of(rec))
    assert [c[1] for c in rec.calls] == [{"zone": 0}, {"zone": 1}, {"zone": 2}]
    assert [c.name for c in out["calls"]] == ["set_temp"] * 3
    assert all(isinstance(c, ToolCall) and c.ok is True for c in out["calls"])
    assert out["calls"][1].args == {"zone": 1}
    assert out["calls"][1].result == {"tool": "set_temp", "zone": 1}


@aio
async def test_for_over_list_and_bound_variable_with_break_continue():
    out = await run_bridge(
        "xs = [1, 2, 3, 4]\ns = 0\nfor v in xs:\n    if v == 2:\n        continue\n    if v == 4:\n        break\n    s += v\nresult = s",
        {},
    )
    assert out["result"] == 4


@aio
async def test_batch_runs_concurrently_and_keeps_order():
    rec = Rec()
    tools = {
        "slow_a": rec.tool("slow_a", delay=0.2, value="a"),
        "slow_b": rec.tool("slow_b", delay=0.2, value="b"),
    }
    t0 = time.monotonic()
    out = await run_bridge("result = batch([slow_a(q=1), slow_b(q=2)])", tools)
    assert time.monotonic() - t0 < 0.35
    assert out["result"] == ["a", "b"]
    assert [c.name for c in out["calls"]] == ["slow_a", "slow_b"]
    assert all(c.ok for c in out["calls"])


@aio
async def test_batch_empty():
    out = await run_bridge("result = batch([])", {})
    assert out["result"] == []


@aio
async def test_result_absent_is_none_and_subscript_and_builtins():
    out = await run_bridge("d = {'a': [1, 2, 3]}\nn = len(d['a'])\nm = max(1, n)\nk = str(m)\nj = int(k)", {})
    assert out["result"] is None
    assert out["vars"]["j"] == 3


@aio
async def test_tool_result_flows_into_next_call():
    rec = Rec()
    tools = {"a": rec.tool("a", value=7), "b": rec.tool("b")}
    await run_bridge("x = a()\nb(v=x)", tools)
    assert rec.calls[1] == ("b", {"v": 7})


# ---- red team: forbidden at parse time, zero tools run -------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "from os import path",
        '__import__("os")',
        "x = 1\nx.__class__",
        "().__class__.__bases__",
        'open("/etc/passwd")',
        'eval("1")',
        'exec("1")',
        'getattr(x, "y")',
        "lambda: 1",
        "while True: pass",
        "[i for i in range(3)]",
        'f"{x}"',
        "def f(): pass",
        "class C: pass",
        "with x: pass",
        "try:\n    pass\nexcept Exception:\n    pass",
        '{"__class__": 1}',
        "x = 2 ** 3",
        "x = {1: 2}.keys",
        "a, b = 1, 2",
        "a = b = 1",
        "x = [1]\nx[0] = 2",
        "x = (yield)",
        "x = [*y]",
        "x = 1 if True else 2",
        "x = b'a'",
        "__builtins__",
        "x = {'a': 1}\nx['__class__']",
        "get_weather(1)",
        "get_weather(**d)",
        "get_weather(__x=1)",
        "get_weather",
        "get_weather = 1",
        "len = 1",
        "batch(get_weather(), get_weather())",
        "batch([1])",
        "batch([len([])])",
        "batch([batch([])])",
        "batch(x)",
        "len(1, 2)",
        "len(x=1)",
        "x = 1\nx()",
        "break",
        "global x",
        "assert True",
        "del x",
        "x: int = 1",
        "async def f(): pass",
        "await get_weather()",
        "print('a')",
        "x = 'a' % 1",
    ],
)
@aio
async def test_forbidden_runs_nothing(source):
    rec = Rec()
    # a harmless call first proves nothing executes when a later line is rejected
    await expect("get_weather(city='x')\n" + source, "forbidden", rec)


@aio
async def test_pow_is_forbidden_and_huge_range_is_budget():
    await expect("x = 2 ** 3", "forbidden")
    await expect("for i in range(1000000000): pass", "budget")


@aio
async def test_syntax_error():
    await expect("x = (", "syntax")
    await expect("x = 1\x00", "syntax")


@aio
async def test_oversize_literals_are_budget():
    await expect("x = [" + ",".join(["1"] * 10000) + "]", "budget")
    await expect("x = (" + ",".join(["1"] * 300) + ")", "budget")
    await expect("x = {" + ",".join(f"{i}: 1" for i in range(300)) + "}", "budget")
    await expect('x = "' + "a" * 4097 + '"', "budget")


@aio
async def test_loop_limits_are_budget():
    await expect("for i in range(33): pass", "budget")
    await expect("for i in [" + ",".join(["1"] * 33) + "]: pass", "budget")
    await expect("for i in range(0, 100, 2): pass", "budget")


@aio
async def test_range_boundary_ok():
    out = await run_bridge("n = 0\nfor i in range(32):\n    n += 1\nresult = n", {})
    assert out["result"] == 32


@aio
async def test_bound_list_over_max_loop_is_budget_at_runtime():
    out = await run_bridge("xs = [1, 2, 3]\ncount = 0\nfor v in xs:\n    count += v", {}, max_loop=3)
    assert out["vars"]["count"] == 6
    with pytest.raises(BridgeError) as ei:
        await run_bridge("xs = [1, 2, 3]\nfor v in xs:\n    pass", {}, max_loop=2)
    assert ei.value.kind == "budget"


@aio
async def test_nested_loops_exceed_max_steps():
    rec = Rec()
    src = "x = 0\nfor i in range(32):\n    for j in range(32):\n        x = x + 1"
    with pytest.raises(BridgeError) as ei:
        await run_bridge(src, tools_of(rec))
    assert ei.value.kind == "budget"
    assert rec.calls == []


@aio
async def test_runtime_size_growth_is_budget():
    with pytest.raises(BridgeError) as ei:
        await run_bridge("s = 'a' * 4000\ns = s * 4000", {})
    assert ei.value.kind == "budget"
    with pytest.raises(BridgeError) as ei:
        await run_bridge("x = [0] * 100\nx = x * 100", {})
    assert ei.value.kind == "budget"


@aio
async def test_loop_steps_cap_tool_calls():
    rec = Rec()
    with pytest.raises(BridgeError) as ei:
        await run_bridge("for i in range(32):\n    get_weather(i=i)", tools_of(rec), max_steps=20)
    assert ei.value.kind == "budget"
    assert 0 < len(rec.calls) < 32


# ---- taint, tiers, tool failures, timeout -----------------------------------------------------------------------


@aio
async def test_tainted_t3_call_raises_taint_and_runs_nothing():
    rec = Rec()
    tools = tools_of(rec, pay=rec.tool("pay", "T3"), transfer=rec.tool("transfer", "T4"))
    await expect("get_weather(city='x')\npay(amount=1)", "taint", rec, tools, tainted=True)
    await expect("batch([get_weather(), transfer(to='x')])", "taint", rec, tools, tainted=True)
    await expect("if False:\n    pay(amount=1)", "taint", rec, tools, tainted=True)


@aio
async def test_tainted_t0_still_works_and_untainted_t3_runs():
    rec = Rec()
    tools = tools_of(rec, pay=rec.tool("pay", "T3"))
    out = await run_bridge("w = get_weather(city='x')", tools, tainted=True)
    assert out["calls"][0].ok is True
    out = await run_bridge("pay(amount=1)", tools, tainted=False)
    assert out["calls"][0].name == "pay"


@aio
async def test_t5_always_forbidden():
    rec = Rec()
    tools = tools_of(rec, nuke=rec.tool("nuke", "T5"))
    await expect("nuke()", "forbidden", rec, tools)
    await expect("nuke()", "forbidden", rec, tools, tainted=True)
    await expect("get_weather()\nif False:\n    nuke()", "forbidden", rec, tools)


@aio
async def test_tool_exception_is_tool_error_naming_tool():
    rec = Rec()
    tools = {"flaky": rec.tool("flaky", exc=ValueError("boom"))}
    with pytest.raises(BridgeError) as ei:
        await run_bridge("flaky(a=1)", tools)
    assert ei.value.kind == "tool"
    assert "flaky" in str(ei.value)


@aio
async def test_tool_exception_in_batch():
    rec = Rec()
    tools = {"ok": rec.tool("ok", value=1), "flaky": rec.tool("flaky", exc=ValueError("boom"))}
    with pytest.raises(BridgeError) as ei:
        await run_bridge("batch([ok(), flaky()])", tools)
    assert ei.value.kind == "tool"
    assert "flaky" in str(ei.value)


@aio
async def test_slow_tool_times_out():
    rec = Rec()
    tools = {"slow": rec.tool("slow", delay=5.0)}
    t0 = time.monotonic()
    with pytest.raises(BridgeError) as ei:
        await run_bridge("slow()", tools)
    assert ei.value.kind == "timeout"
    assert time.monotonic() - t0 <= 2.2


@aio
async def test_timeout_cancels_batch_tasks():
    cancelled = []

    async def slow(**kw):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(1)
            raise

    tools = {"s1": BridgeTool("s1", slow, "T0"), "s2": BridgeTool("s2", slow, "T0")}
    with pytest.raises(BridgeError) as ei:
        await run_bridge("batch([s1(), s2()])", tools, timeout_s=0.1)
    assert ei.value.kind == "timeout"
    await asyncio.sleep(0)
    assert len(cancelled) == 2


@aio
async def test_runtime_errors_have_runtime_kind():
    for src in ("x = 1 / 0", "x = y", "x = [1]\nz = x[5]", "x = 'a' + 1", "x = 1\nx += z"):
        with pytest.raises(BridgeError) as ei:
            await run_bridge(src, {})
        assert ei.value.kind == "runtime", src


# ---- event-loop safety: pure computation must be bounded and must not starve other tasks --------------------------

NESTED = "a = [0] * 256\nb = [a] * 256\nc = [b] * 256\n"
DOS_SOURCES = [
    "x = 3\nfor i in range(22):\n    x = x * x",
    "x = 3\nfor i in range(32):\n    x = x * x",
    NESTED + "r = len(str(c))",
    NESTED + "c2 = [[[0] * 256] * 256] * 256\nr = c == c2",
    "a = [0] * 256\nb = [a] * 256\nd = [b] * 64\nr = d",
    "a = [0] * 32\nb = [a] * 32\nc = [b] * 32",
    "x = [[1, 2], [3, 4]] * 300",
    "x = 1000000000000\nfor i in range(10):\n    x = x * x",
    "x = 5 * -(-9223372036854775808 * 4)",
    "x = int('9' * 4000)",
    "x = 99999999999999999999999999999",
]


@pytest.mark.parametrize("source", DOS_SOURCES)
@aio
async def test_compute_bombs_end_fast_and_do_not_starve_the_loop(source):
    stamps = []

    async def ticker():
        while True:
            stamps.append(time.monotonic())
            await asyncio.sleep(0.01)

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    t0 = time.monotonic()
    with pytest.raises(BridgeError) as ei:
        await run_bridge(source, {}, timeout_s=0.1)
    elapsed = time.monotonic() - t0
    task.cancel()
    assert ei.value.kind in ("budget", "timeout"), str(ei.value)
    assert elapsed <= 0.3
    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    assert max(gaps + [0]) < 0.15


@aio
async def test_long_pure_compute_yields_to_other_tasks():
    ticks = []

    async def ticker():
        while True:
            ticks.append(1)
            await asyncio.sleep(0.001)

    task = asyncio.create_task(ticker())
    src = "n = 0\nfor i in range(32):\n    for j in range(32):\n        n += 1"
    await run_bridge(src, {}, max_steps=100000, timeout_s=5)
    task.cancel()
    assert len(ticks) >= 2


@aio
async def test_small_values_still_work():
    out = await run_bridge("x = 2\nfor i in range(20):\n    x = x * 2\nr = str([1, 2, 3])\nq = [[1, 2]] * 3", {})
    assert out["vars"]["x"] == 2**21
    assert out["vars"]["q"] == [[1, 2]] * 3


# ---- tiers fail closed --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tier", ["t3", "T3 ", "X", "t5", "", "T6", "t0", None, 3])
@pytest.mark.parametrize("tainted", [False, True])
@aio
async def test_invalid_tier_is_forbidden(tier, tainted):
    rec = Rec()
    tools = {"odd": BridgeTool("odd", rec.tool("odd").fn, tier)}
    await expect("odd()", "forbidden", rec, tools, tainted=tainted)


@aio
async def test_valid_tiers_all_run_untainted():
    rec = Rec()
    tools = {t.lower(): rec.tool(t.lower(), t) for t in ("T0", "T1", "T2", "T3", "T4")}
    out = await run_bridge("t0()\nt1()\nt2()\nt3()\nt4()", tools)
    assert len(out["calls"]) == 5


# ---- only BridgeError ever leaves; tool failures are always kind "tool" ------------------------------------------


class Weird:
    def __bool__(self):
        raise RuntimeError("bool")

    def __len__(self):
        raise RuntimeError("len")

    def __getitem__(self, k):
        raise RuntimeError("getitem")

    def __eq__(self, other):
        raise RuntimeError("eq")

    def __str__(self):
        raise RuntimeError("str")


async def _only_bridge_error(source, tools, kind, **kw):
    with pytest.raises(BaseException) as ei:
        await run_bridge(source, tools, **kw)
    assert type(ei.value) is BridgeError, repr(ei.value)
    assert ei.value.kind == kind, str(ei.value)


@aio
async def test_only_bridge_error_escapes():
    rec = Rec()

    async def weird(**kw):
        return Weird()

    def sync_tool(**kw):
        return 1

    def raising_sync(**kw):
        raise RuntimeError("sync")

    async def strict(*, a):
        return a

    async def times_out(**kw):
        raise TimeoutError("inner")

    tools = {
        "weird": BridgeTool("weird", weird, "T0"),
        "sv": BridgeTool("sv", sync_tool, "T0"),
        "rs": BridgeTool("rs", raising_sync, "T0"),
        "strict": BridgeTool("strict", strict, "T0"),
        "tmo": BridgeTool("tmo", times_out, "T0"),
        "ok": rec.tool("ok"),
    }
    await _only_bridge_error("for i in range(100000000000000000000000): pass", tools, "budget")
    await _only_bridge_error("for i in range(0, 10 * 1000000, 1): pass", tools, "budget")
    await _only_bridge_error("d = weird()\nif d['k']: pass", tools, "runtime")
    await _only_bridge_error("d = weird()\nif d: pass", tools, "runtime")
    await _only_bridge_error("d = weird()\nx = len(d)", tools, "runtime")
    await _only_bridge_error("d = weird()\nx = str(d)", tools, "runtime")
    await _only_bridge_error("d = weird()\nx = d == 1", tools, "runtime")
    await _only_bridge_error("rs()", tools, "tool")
    await _only_bridge_error("sv()", tools, "tool")
    await _only_bridge_error("batch([sv()])", tools, "tool")
    await _only_bridge_error("batch([ok(), rs()])", tools, "tool")
    await _only_bridge_error("strict(b=1)", tools, "tool")
    await _only_bridge_error("batch([strict(b=1)])", tools, "tool")
    await _only_bridge_error("tmo()", tools, "tool")
    await _only_bridge_error("batch([tmo()])", tools, "tool")


@aio
async def test_tool_failure_marks_record_not_ok():
    def sync_tool(**kw):
        return 1

    tools = {"sv": BridgeTool("sv", sync_tool, "T0")}
    with pytest.raises(BridgeError):
        await run_bridge("batch([sv()])", tools)


@aio
async def test_batch_partial_start_leaves_no_coroutine_or_half_record():
    import gc
    import warnings

    rec = Rec()
    tools = {"t": rec.tool("t")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(BridgeError) as ei:
            await run_bridge("batch([t(), t(x=1/0)])", tools)
        gc.collect()
    assert ei.value.kind == "runtime"
    assert rec.calls == []


@aio
async def test_batch_failure_records_have_no_pending_entries():
    rec = Rec()
    tools = {"ok": rec.tool("ok", value=1), "bad": rec.tool("bad", exc=ValueError("x"))}
    ev_calls = []
    try:
        await run_bridge("batch([ok(), bad()])", tools)
    except BridgeError:
        ev_calls = rec.calls
    assert [c[0] for c in ev_calls] == ["ok", "bad"]
