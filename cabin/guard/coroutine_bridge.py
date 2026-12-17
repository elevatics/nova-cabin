"""Run a tiny model-written program that calls several allowlisted tools in one turn.

The model emits a Python subset instead of one tool call per round trip. Model output is untrusted, so the source is
parsed with ``ast.parse`` and every node is checked against an allowlist before anything runs; the program is then
interpreted by walking those same nodes. The source is never compiled or executed by Python. Violations by shape
(disallowed syntax, names, attributes, dunders) raise ``forbidden``, size and iteration limits raise ``budget``,
unparsable source raises ``syntax``, and any failure while the program runs (bad arithmetic, undefined name, a
misbehaving value) raises ``runtime``. Only ``BridgeError`` ever leaves ``run_bridge``. Tool tiers are decided from the static call names, so a tainted run that mentions
a T3/T4 tool or any run that mentions a T5 tool is rejected with zero tools called.
"""
from __future__ import annotations

import ast
import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .obligations import ToolCall

MAX_STR = 4096
MAX_ITEMS = 256
MAX_SOURCE = 16384
MAX_INT_BITS = 64
MAX_TOTAL_ITEMS = 1024
YIELD_EVERY = 64
VALID_TIERS = frozenset({"T0", "T1", "T2", "T3", "T4", "T5"})

_BUILTINS: dict[str, tuple[int, int | None]] = {
    "len": (1, 1), "range": (1, 3), "min": (1, None), "max": (1, None), "str": (1, 1), "int": (1, 1),
}
_BINOPS = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
}
_CMPOPS = {
    ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
_CONST_TYPES = (str, int, float, bool, type(None))


@dataclass
class BridgeTool:
    name: str
    fn: Callable[..., Awaitable[Any]]
    tier: str


class BridgeError(Exception):
    """``kind`` is one of syntax, forbidden, budget, timeout, tool, taint, runtime."""

    def __init__(self, kind: str, message: str = ""):
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind


def _forbid(node: ast.AST, what: str = "") -> BridgeError:
    line = getattr(node, "lineno", "?")
    return BridgeError("forbidden", f"{what or type(node).__name__} not allowed (line {line})")


def _is_dunder(name: str) -> bool:
    return name.startswith("__")


def _measure(value: Any, max_chars: int | None = None) -> int:
    """Walk ``value`` without recursion and raise ``budget`` once it holds too many items (or too many characters)."""
    items = chars = 0
    stack = [value]
    while stack:
        v = stack.pop()
        items += 1
        if items > MAX_TOTAL_ITEMS:
            raise BridgeError("budget", f"value holds more than {MAX_TOTAL_ITEMS} elements")
        if isinstance(v, str):
            chars += len(v) + 4
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
            chars += 2 * len(v) + 2
        elif isinstance(v, dict):
            stack.extend(v.keys())
            stack.extend(v.values())
            chars += 4 * len(v) + 2
        else:
            chars += 8
        if max_chars is not None and chars > max_chars:
            raise BridgeError("budget", f"text would exceed {max_chars} chars")
    return items


def _check_int(v: Any) -> Any:
    if type(v) is int and v.bit_length() > MAX_INT_BITS:
        raise BridgeError("budget", f"integer wider than {MAX_INT_BITS} bits")
    return v


def _range_len(args: list[int]) -> int:
    try:
        return len(range(*args))
    except OverflowError as exc:
        raise BridgeError("budget", "range too large") from exc


def _const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_int(node.operand)
        return None if inner is None else -inner
    return None


class _Validator:
    def __init__(self, tools: Mapping[str, BridgeTool], max_loop: int):
        self.tools = tools
        self.max_loop = max_loop
        self.called: set[str] = set()

    def check(self, tree: ast.Module) -> set[str]:
        if not isinstance(tree, ast.Module):
            raise _forbid(tree)
        self.block(tree.body, in_loop=False)
        return self.called

    def block(self, body: list[ast.stmt], in_loop: bool) -> None:
        for stmt in body:
            self.stmt(stmt, in_loop)

    def reserved(self, name: str) -> bool:
        return name in self.tools or name in _BUILTINS or name == "batch"

    def target(self, node: ast.AST) -> None:
        if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Store):
            raise _forbid(node, "assignment target")
        if _is_dunder(node.id) or self.reserved(node.id):
            raise _forbid(node, f"name {node.id!r}")

    def stmt(self, node: ast.stmt, in_loop: bool) -> None:
        t = type(node)
        if t is ast.Expr:
            self.expr(node.value)
        elif t is ast.Assign:
            if len(node.targets) != 1:
                raise _forbid(node, "chained assignment")
            self.target(node.targets[0])
            self.expr(node.value)
        elif t is ast.AugAssign:
            self.target(node.target)
            if type(node.op) not in _BINOPS:
                raise _forbid(node.op)
            self.expr(node.value)
        elif t is ast.If:
            self.expr(node.test)
            self.block(node.body, in_loop)
            self.block(node.orelse, in_loop)
        elif t is ast.For:
            if node.orelse:
                raise _forbid(node, "for-else")
            self.target(node.target)
            self.loop_iter(node.iter)
            self.block(node.body, True)
        elif t in (ast.Break, ast.Continue):
            if not in_loop:
                raise _forbid(node, "break/continue outside a loop")
        elif t is ast.Pass:
            pass
        else:
            raise _forbid(node)

    def loop_iter(self, node: ast.expr) -> None:
        if isinstance(node, (ast.List, ast.Tuple)):
            self.expr(node)
            if len(node.elts) > self.max_loop:
                raise BridgeError("budget", f"loop over more than {self.max_loop} items")
        elif isinstance(node, ast.Name) or (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range"
        ):
            self.expr(node)
        else:
            raise _forbid(node, "loop iterable")

    def expr(self, node: ast.expr) -> None:
        t = type(node)
        if t is ast.Constant:
            if not isinstance(node.value, _CONST_TYPES):
                raise _forbid(node, "constant")
            if isinstance(node.value, str) and len(node.value) > MAX_STR:
                raise BridgeError("budget", f"string constant over {MAX_STR} chars")
            _check_int(node.value)
        elif t is ast.Name:
            if not isinstance(node.ctx, ast.Load) or _is_dunder(node.id):
                raise _forbid(node, f"name {node.id!r}")
            if self.reserved(node.id):
                raise _forbid(node, f"bare name {node.id!r}")
        elif t in (ast.List, ast.Tuple):
            if len(node.elts) > MAX_ITEMS:
                raise BridgeError("budget", f"collection over {MAX_ITEMS} elements")
            for e in node.elts:
                self.expr(e)
        elif t is ast.Dict:
            if len(node.keys) > MAX_ITEMS:
                raise BridgeError("budget", f"collection over {MAX_ITEMS} elements")
            for k, v in zip(node.keys, node.values, strict=True):
                if k is None:
                    raise _forbid(node, "dict unpacking")
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and _is_dunder(k.value):
                    raise _forbid(k, "dunder key")
                self.expr(k)
                self.expr(v)
        elif t is ast.BinOp:
            if type(node.op) not in _BINOPS:
                raise _forbid(node.op)
            if isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                raise _forbid(node, "string formatting")
            self.expr(node.left)
            self.expr(node.right)
        elif t is ast.UnaryOp:
            if type(node.op) not in (ast.Not, ast.USub):
                raise _forbid(node.op)
            self.expr(node.operand)
        elif t is ast.BoolOp:
            for v in node.values:
                self.expr(v)
        elif t is ast.Compare:
            if any(type(op) not in _CMPOPS for op in node.ops):
                raise _forbid(node, "comparison")
            self.expr(node.left)
            for c in node.comparators:
                self.expr(c)
        elif t is ast.Subscript:
            idx = node.slice
            if not isinstance(node.ctx, ast.Load) or not isinstance(idx, (ast.Constant, ast.Name)):
                raise _forbid(node, "subscript")
            if isinstance(idx, ast.Constant) and isinstance(idx.value, str) and _is_dunder(idx.value):
                raise _forbid(idx, "dunder key")
            self.expr(node.value)
            self.expr(idx)
        elif t is ast.Call:
            self.call(node)
        else:
            raise _forbid(node)

    def call(self, node: ast.Call, *, in_batch: bool = False) -> None:
        if not isinstance(node.func, ast.Name):
            raise _forbid(node, "call target")
        name = node.func.id
        if name in self.tools and not _is_dunder(name):
            if node.args:
                raise _forbid(node, f"positional arguments to tool {name!r}")
            for kw in node.keywords:
                if kw.arg is None or _is_dunder(kw.arg):
                    raise _forbid(node, "keyword argument")
                self.expr(kw.value)
            self.called.add(name)
        elif name in _BUILTINS:
            lo, hi = _BUILTINS[name]
            if node.keywords or not lo <= len(node.args) <= (hi if hi is not None else len(node.args)):
                raise _forbid(node, f"arguments to {name}()")
            for a in node.args:
                self.expr(a)
            if name == "range":
                self.check_const_range(node.args)
        elif name == "batch" and not in_batch:
            if node.keywords or len(node.args) != 1 or not isinstance(node.args[0], (ast.List, ast.Tuple)):
                raise _forbid(node, "batch() argument")
            elts = node.args[0].elts
            if len(elts) > MAX_ITEMS:
                raise BridgeError("budget", f"collection over {MAX_ITEMS} elements")
            for e in elts:
                if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in self.tools):
                    raise _forbid(e, "batch element")
                self.call(e)
        else:
            raise _forbid(node, f"call to {name!r}")

    def check_const_range(self, args: list[ast.expr]) -> None:
        vals = [_const_int(a) for a in args]
        if any(v is None for v in vals):
            return
        if len(vals) == 3 and vals[2] == 0:
            raise _forbid(args[2], "range step 0")
        if _range_len(vals) > self.max_loop:
            raise BridgeError("budget", f"range over more than {self.max_loop} items")


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Evaluator:
    def __init__(self, tools: Mapping[str, BridgeTool], max_loop: int, max_steps: int, deadline: float):
        self.deadline = deadline
        self.tools = tools
        self.max_loop = max_loop
        self.max_steps = max_steps
        self.steps = 0
        self.env: dict[str, Any] = {}
        self.calls: list[ToolCall] = []

    async def tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise BridgeError("budget", f"more than {self.max_steps} steps")
        if time.monotonic() > self.deadline:
            raise BridgeError("timeout", "run exceeded its time limit")
        if self.steps % YIELD_EVERY == 0:
            await asyncio.sleep(0)

    @staticmethod
    def size_ok(value: Any) -> Any:
        if isinstance(value, str) and len(value) > MAX_STR:
            raise BridgeError("budget", f"string over {MAX_STR} chars")
        if isinstance(value, (list, tuple, dict)):
            if len(value) > MAX_ITEMS:
                raise BridgeError("budget", f"collection over {MAX_ITEMS} elements")
            _measure(value)
        return _check_int(value)

    async def block(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            await self.stmt(stmt)

    async def stmt(self, node: ast.stmt) -> None:
        await self.tick()
        t = type(node)
        if t is ast.Expr:
            await self.expr(node.value)
        elif t is ast.Assign:
            self.env[node.targets[0].id] = await self.expr(node.value)
        elif t is ast.AugAssign:
            name = node.target.id
            if name not in self.env:
                raise BridgeError("runtime", f"name {name!r} is not defined")
            self.env[name] = self.binop(type(node.op), self.env[name], await self.expr(node.value))
        elif t is ast.If:
            await self.block(node.body if await self.expr(node.test) else node.orelse)
        elif t is ast.For:
            await self.for_loop(node)
        elif t is ast.Break:
            raise _Break
        elif t is ast.Continue:
            raise _Continue

    async def for_loop(self, node: ast.For) -> None:
        items = await self.expr(node.iter)
        if not isinstance(items, (list, tuple)):
            raise BridgeError("forbidden", "loop iterable must be a list")
        if len(items) > self.max_loop:
            raise BridgeError("budget", f"loop over more than {self.max_loop} items")
        for item in list(items):
            await self.tick()
            self.env[node.target.id] = item
            try:
                await self.block(node.body)
            except _Break:
                break
            except _Continue:
                continue

    def binop(self, op: type, a: Any, b: Any) -> Any:
        if op is ast.Mod and isinstance(a, str):
            raise BridgeError("forbidden", "string formatting")
        if op is ast.Mult:
            for seq, n in ((a, b), (b, a)):
                if isinstance(seq, (str, list, tuple)) and type(n) is int:
                    if len(seq) * max(n, 0) > (MAX_STR if isinstance(seq, str) else MAX_ITEMS):
                        raise BridgeError("budget", "repeated sequence too large")
                    if not isinstance(seq, str):
                        weight = _measure(seq)
                        if weight * max(n, 0) > MAX_TOTAL_ITEMS:
                            raise BridgeError("budget", "repeated sequence too large")
        return self.size_ok(_BINOPS[op](a, b))

    async def expr(self, node: ast.expr) -> Any:
        await self.tick()
        t = type(node)
        if t is ast.Constant:
            return node.value
        if t is ast.Name:
            if node.id not in self.env:
                raise BridgeError("runtime", f"name {node.id!r} is not defined")
            return self.env[node.id]
        if t is ast.List:
            return self.size_ok([await self.expr(e) for e in node.elts])
        if t is ast.Tuple:
            return self.size_ok(tuple([await self.expr(e) for e in node.elts]))
        if t is ast.Dict:
            return self.size_ok(
                {await self.expr(k): await self.expr(v) for k, v in zip(node.keys, node.values, strict=True)}
            )
        if t is ast.BinOp:
            return self.binop(type(node.op), await self.expr(node.left), await self.expr(node.right))
        if t is ast.UnaryOp:
            v = await self.expr(node.operand)
            return (not v) if isinstance(node.op, ast.Not) else _check_int(-v)
        if t is ast.BoolOp:
            is_and = isinstance(node.op, ast.And)
            v: Any = None
            for sub in node.values:
                v = await self.expr(sub)
                if bool(v) != is_and:
                    return v
            return v
        if t is ast.Compare:
            left = await self.expr(node.left)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = await self.expr(comp)
                _measure(left)
                _measure(right)
                if not _CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if t is ast.Subscript:
            return (await self.expr(node.value))[await self.expr(node.slice)]
        if t is ast.Call:
            return await self.call(node)
        raise BridgeError("forbidden", type(node).__name__)

    async def call(self, node: ast.Call) -> Any:
        name = node.func.id
        if name in self.tools:
            (rec, kwargs), = await self.prepare([node])
            return await self.invoke(rec, kwargs)
        if name == "batch":
            prepared = await self.prepare(node.args[0].elts)
            tasks = [asyncio.ensure_future(self.invoke(rec, kwargs)) for rec, kwargs in prepared]
            try:
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            for out in outcomes:
                if isinstance(out, BaseException):
                    raise out
            return list(outcomes)
        args = [await self.expr(a) for a in node.args]
        return self.builtin(name, args)

    def builtin(self, name: str, a: list[Any]) -> Any:
        if name == "range":
            if not all(type(x) is int for x in a) or (len(a) == 3 and a[2] == 0):
                raise BridgeError("forbidden", "range() takes integers")
            if _range_len(a) > self.max_loop:
                raise BridgeError("budget", f"range over more than {self.max_loop} items")
            return list(range(*a))
        if name == "len":
            return len(a[0])
        if name == "min":
            return min(*a) if len(a) > 1 else min(a[0])
        if name == "max":
            return max(*a) if len(a) > 1 else max(a[0])
        if name == "str":
            _measure(a[0], MAX_STR)
            return self.size_ok(str(a[0]))
        return _check_int(int(a[0]))

    async def prepare(self, nodes: list[ast.expr]) -> list[tuple[ToolCall, dict]]:
        """Evaluate every call's keyword arguments first, then record the calls, so a failure leaves no half-started set."""
        evaluated = []
        for node in nodes:
            kwargs = {kw.arg: await self.expr(kw.value) for kw in node.keywords}
            evaluated.append((node.func.id, kwargs))
        prepared = []
        for name, kwargs in evaluated:
            rec = ToolCall(name=name, args=dict(kwargs))
            self.calls.append(rec)
            prepared.append((rec, kwargs))
        return prepared

    async def invoke(self, rec: ToolCall, kwargs: dict) -> Any:
        """Call and await one tool; every failure from the call or the await becomes a ``tool`` error."""
        try:
            value = await self.tools[rec.name].fn(**kwargs)
        except Exception as exc:
            rec.ok = False
            raise BridgeError("tool", f"tool {rec.name!r} failed: {type(exc).__name__}: {exc}") from exc
        rec.ok, rec.result = True, value
        return value


async def run_bridge(
    source: str,
    tools: Mapping[str, BridgeTool],
    *,
    tainted: bool = False,
    timeout_s: float = 2.0,
    max_loop: int = 32,
    max_steps: int = 2000,
) -> dict:
    """Validate ``source`` against the allowlist, then run it. Nothing runs unless validation passes in full."""
    if len(source) > MAX_SOURCE:
        raise BridgeError("budget", f"source over {MAX_SOURCE} chars")
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise BridgeError("syntax", f"{type(exc).__name__}: {exc}") from exc
    try:
        called = _Validator(tools, max_loop).check(tree)
    except (RecursionError, OverflowError, ValueError) as exc:
        raise BridgeError("budget", f"limit exceeded: {type(exc).__name__}") from exc
    tiers = {name: tools[name].tier for name in called}
    # an unrecognised tier is treated as T5
    if any(tier == "T5" or tier not in VALID_TIERS for tier in tiers.values()):
        raise BridgeError("forbidden", "tool in class T5 (or with no valid class) is never allowed")
    if tainted and any(tier in ("T3", "T4") for tier in tiers.values()):
        raise BridgeError("taint", "T3/T4 tool in a run with untrusted content")

    ev = _Evaluator(tools, max_loop, max_steps, time.monotonic() + timeout_s)
    cm = asyncio.timeout(timeout_s)
    try:
        async with cm:
            await ev.block(tree.body)
    except BridgeError:
        raise
    except TimeoutError as exc:
        if cm.expired():
            raise BridgeError("timeout", f"run exceeded {timeout_s}s") from exc
        raise BridgeError("runtime", f"{type(exc).__name__}: {exc}") from exc
    except MemoryError as exc:
        raise BridgeError("budget", "out of memory") from exc
    except (_Break, _Continue) as exc:
        raise BridgeError("forbidden", "break/continue outside a loop") from exc
    except Exception as exc:
        raise BridgeError("runtime", f"{type(exc).__name__}: {exc}") from exc
    return {"vars": dict(ev.env), "calls": ev.calls, "result": ev.env.get("result")}
