"""The engine daemon: Unix socket server, op dispatch, lane scheduling and cancellation."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
import stat
import sys

from cabin.thor_hw import OverCurrentWatch
from cabin.trt_broker.client import TrtError, health_sync
from cabin.trt_broker.engines import (
    EdgeLLMEngine,
    Engine,
    FakeEngine,
    specs_from_settings,
    warn_spec_method_defaulted,
)
from cabin.trt_broker.protocol import (
    ProtocolError,
    read_frame,
    validate_request,
    write_frame,
)
from cabin.trt_broker.scheduler import (
    NATIVE_PRIORITY,
    Lane,
    LaneScheduler,
    SliceDecision,
    parse_lane,
)

log = logging.getLogger("nova.trt")

ROLES = ("main", "vlm", "router")
_SAMPLE_MS = 500


class SocketPathError(RuntimeError):
    pass


class SocketInUse(SocketPathError):
    pass


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fake", action="store_true", help="serve scripted engines instead of loading models")
    parser.add_argument("--roles", default="", help="comma-separated engines to load (default: TRT_ROLES)")
    parser.add_argument("--check", action="store_true", help="report the health of a running daemon and exit")


def _delta_tokens(chunk: dict, counted: int) -> int:
    usage = chunk.get("usage")
    if usage and usage.get("completion_tokens") is not None:
        return max(0, int(usage["completion_tokens"]) - counted)
    for choice in chunk.get("choices") or ():
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("tool_calls") or delta.get("reasoning_content") or delta.get("reasoning"):
            return 1
    return 0


def _is_terminal(chunk: dict) -> bool:
    if chunk.get("usage") or not chunk.get("choices"):
        return True
    return any(choice.get("finish_reason") for choice in chunk["choices"])


class TrtDaemon:
    def __init__(self, engines: dict[str, Engine], scheduler: LaneScheduler, sock_path: str) -> None:
        self._engines = engines
        self._sched = scheduler
        self.sock_path = sock_path
        self.active_requests = 0
        self.loaded = False
        self._server: asyncio.Server | None = None
        self._load_task: asyncio.Task | None = None
        self._handlers: set[asyncio.Task] = set()
        self._stop = asyncio.Event()

    async def _claim_socket(self) -> socket.socket:
        try:
            mode = os.lstat(self.sock_path).st_mode
        except FileNotFoundError:
            mode = None
        if mode is not None:
            if not stat.S_ISSOCK(mode):
                raise SocketPathError(f"{self.sock_path} exists and is not a socket; refusing to replace it")
            try:
                _, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.sock_path), 1.0)
            except (OSError, TimeoutError):
                os.unlink(self.sock_path)
            else:
                writer.close()
                with contextlib.suppress(OSError):
                    await writer.wait_closed()
                raise SocketInUse(f"another daemon is listening on {self.sock_path}")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            sock.bind(self.sock_path)
        except BaseException:
            sock.close()
            raise
        finally:
            os.umask(old)
        os.chmod(self.sock_path, 0o600)
        sock.listen(64)
        sock.setblocking(False)
        return sock

    async def start(self) -> None:
        sock = await self._claim_socket()
        self._server = await asyncio.start_unix_server(self._on_connect, sock=sock)
        self._load_task = asyncio.create_task(self._load_engines())

    async def _load_engines(self) -> None:
        for role, engine in self._engines.items():
            try:
                await asyncio.to_thread(engine.load)
                log.info("engine %s ready", role)
            except Exception as e:  # noqa: BLE001 - one engine failing must not stop the others
                log.error("engine %s failed to load: %s", role, e)
        self.loaded = True

    async def serve_forever(self) -> None:
        await self._stop.wait()

    def stop(self) -> None:
        self._stop.set()

    async def close(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.close()
        if self._load_task is not None:
            self._load_task.cancel()
            await asyncio.gather(self._load_task, return_exceptions=True)
        handlers = list(self._handlers)
        for task in handlers:
            task.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.sock_path)
        for engine in self._engines.values():
            await engine.close()

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._handlers.add(task)
        try:
            await _Connection(self, reader, writer).run()
        finally:
            self._handlers.discard(task)

    def health(self) -> dict:
        engines = {role: e.health() for role, e in self._engines.items()}
        return {"ok": all(h["ready"] for h in engines.values()), "engines": engines}

    def stats(self) -> dict:
        return {"scheduler": self._sched.snapshot(), "engines": {r: e.stats() for r, e in self._engines.items()}}

    def set_voice_hint(self, active: bool) -> None:
        self._sched.set_voice_hint(active)

    async def stream_chat(self, req: dict, send) -> None:
        body = req["body"]
        engine = self._engines.get(body.get("model"))
        if engine is None:
            raise ProtocolError("unknown_model", f"unknown model {body.get('model')!r}")
        if not engine.ready:
            raise ProtocolError("not_ready", f"engine {engine.role} is not ready")
        lane = parse_lane(req["lane"])
        self.active_requests += 1
        ticket = stream = None
        try:
            ticket = await self._sched.admit(lane, engine.role, native_pause=engine.native_pause)
            stream = engine.stream_chat(body, priority=NATIVE_PRIORITY[lane])
            counted = 0
            async for chunk in stream:
                await send({"type": "chunk", "chunk": chunk})
                n = _delta_tokens(chunk, counted)
                counted += n
                if n and lane is Lane.VOICE_RT:
                    self._sched.on_first_token(ticket)
                if n and not _is_terminal(chunk) and self._sched.on_tokens(ticket, n) is SliceDecision.YIELD:
                    raise ProtocolError("preempted", "yielded to a higher-priority request; retry")
            await send({"type": "end"})
        finally:
            if stream is not None:
                await stream.aclose()
            if ticket is not None:
                self._sched.release(ticket)
            self.active_requests -= 1


class _Connection:
    def __init__(self, daemon: TrtDaemon, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._d = daemon
        self._reader = reader
        self._writer = writer
        self._lock = asyncio.Lock()
        self._tasks: dict[str, asyncio.Task] = {}
        self._cancelled_by_op: set[str] = set()

    async def _send(self, rid: str, frame: dict) -> None:
        async with self._lock:
            await write_frame(self._writer, {"id": rid, **frame})

    async def _error(self, rid: str, e: ProtocolError) -> None:
        await self._send(rid, {"type": "error", "code": e.code, "message": e.message})

    async def run(self) -> None:
        try:
            while True:
                try:
                    msg = await read_frame(self._reader)
                except ProtocolError as e:
                    await self._error("", e)
                    return
                if msg is None:
                    return
                try:
                    req = validate_request(msg)
                except ProtocolError as e:
                    await self._error(str(msg.get("id", "")), e)
                    continue
                try:
                    await self._dispatch(req)
                except (OSError, asyncio.CancelledError):
                    raise
                except Exception:
                    log.exception("op %s failed", req["op"])
                    await self._error(req["id"], ProtocolError("engine_error", f"{req['op']} failed"))
        except (OSError, asyncio.IncompleteReadError):
            pass
        finally:
            await self._shutdown()

    async def _shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._writer.close()
        with contextlib.suppress(OSError):
            await self._writer.wait_closed()

    async def _dispatch(self, req: dict) -> None:
        rid, op = req["id"], req["op"]
        if op == "chat_completions":
            if rid in self._tasks:
                await self._error(rid, ProtocolError("bad_request", f"request id {rid!r} is already in flight"))
                return
            task = asyncio.create_task(self._chat(req))
            self._tasks[rid] = task
            task.add_done_callback(lambda _t, rid=rid: self._tasks.pop(rid, None))
        elif op == "cancel":
            target = self._tasks.get(req["target"])
            if target is not None:
                self._cancelled_by_op.add(req["target"])
                target.cancel()
            await self._send(rid, {"type": "result", "result": {"cancelled": target is not None}})
        elif op == "health":
            await self._send(rid, {"type": "result", "result": self._d.health()})
        elif op == "stats":
            await self._send(rid, {"type": "result", "result": self._d.stats()})
        elif op == "voice_hint":
            self._d.set_voice_hint(req["active"])
            await self._send(rid, {"type": "result", "result": {}})
        else:
            await self._error(rid, ProtocolError("unsupported", f"{op} is not available yet"))

    async def _chat(self, req: dict) -> None:
        rid = req["id"]

        async def send(frame: dict) -> None:
            await self._send(rid, frame)

        try:
            await self._d.stream_chat(req, send)
        except asyncio.CancelledError:
            if rid not in self._cancelled_by_op:
                raise
            self._cancelled_by_op.discard(rid)
            with contextlib.suppress(ConnectionError, OSError):
                await send({"type": "end"})
        except ProtocolError as e:
            await self._send_error_quietly(rid, e)
        except (ConnectionError, OSError):
            pass
        except Exception:
            log.exception("chat request failed")
            await self._send_error_quietly(rid, ProtocolError("engine_error", "engine failed while serving the request"))

    async def _send_error_quietly(self, rid: str, e: ProtocolError) -> None:
        with contextlib.suppress(ConnectionError, OSError):
            await self._error(rid, e)


def _check(sock_path: str) -> int:
    try:
        result = health_sync(sock_path)
    except TrtError as e:
        print(f"nova-trt-daemon is not answering on {sock_path}: {e.message}")
        return 1
    print(json.dumps(result))
    return 0 if result.get("ok") else 1


def _temperature_source(sampler):
    def read() -> float | None:
        sample = sampler.latest()
        temps = [t for t in (getattr(sample, "tj_temp_c", None), getattr(sample, "gpu_temp_c", None)) if t is not None]
        return max(temps) if temps else None

    return read


def _power_source(sampler, hold_s: float):
    watch = OverCurrentWatch(hold_s=hold_s)

    def read() -> bool:
        return watch.update(sampler.latest())

    return read


def _build_engines(cfg, fake: bool, roles: list[str] | None) -> dict[str, Engine]:
    if fake:
        wanted = roles or list(cfg.get("TRT_ROLES", "main,vlm,router").replace(" ", "").split(","))
        order = [r for r in ("router", "vlm", "main") if r in wanted]
        return {r: FakeEngine(r, tokens=["fake", " reply"]) for r in order}
    warn_spec_method_defaulted(cfg)
    specs = specs_from_settings(cfg)
    if roles:
        specs = [s for s in specs if s.role in roles]
    cache = cfg.trt_cache_dir()
    return {s.role: EdgeLLMEngine(s, cache_dir=cache) for s in specs}


async def _serve(cfg, engines: dict[str, Engine], sampler) -> int:
    extra = {}
    if sampler is not None:
        extra["temp_c"] = _temperature_source(sampler)
        extra["power_alarm"] = _power_source(sampler, cfg.num("TRT_OC_HOLD_S", 5.0))
    try:
        scheduler = LaneScheduler(
            thermal_limit_c=cfg.num("TRT_THERMAL_LIMIT_C", 78.0),
            interactive_hold=cfg.get("TRT_INTERACTIVE_HOLD", "prefill").lower(),
            interactive_hold_max_s=cfg.num("TRT_INTERACTIVE_HOLD_MAX_MS", 2000.0) / 1000.0,
            bg_cooldown_s=cfg.num("TRT_BG_COOLDOWN_MS", 1000.0) / 1000.0,
            voice_hint_ttl_s=cfg.num("TRT_VOICE_HINT_TTL_MS", 15000.0) / 1000.0,
            **extra,
        )
    except ValueError as e:
        print(f"invalid TRT_INTERACTIVE_HOLD: {e}", file=sys.stderr)
        return 2
    daemon = TrtDaemon(engines, scheduler, cfg.trt_daemon_sock())
    try:
        await daemon.start()
    except SocketPathError as e:
        print(str(e), file=sys.stderr)
        return 2
    log.info("listening on %s", daemon.sock_path)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, daemon.stop)
    try:
        await daemon.serve_forever()
    finally:
        await daemon.close()
    return 0


def run_daemon(cfg, *, fake: bool = False, roles: list[str] | None = None, check: bool = False) -> int:
    if check:
        return _check(cfg.trt_daemon_sock())
    engines = _build_engines(cfg, fake, roles)
    sampler = None
    if not fake:
        try:
            from cabin.thor_hw import ThorHardwareSampler

            sampler = ThorHardwareSampler(interval_ms=_SAMPLE_MS)
            sampler.start()
        except Exception:
            log.warning("hardware sampler unavailable; thermal hold disabled", exc_info=True)
            sampler = None
    try:
        return asyncio.run(_serve(cfg, engines, sampler))
    finally:
        if sampler is not None:
            sampler.stop()


def main_from_args(args: argparse.Namespace, cfg) -> int:
    roles = [r.strip() for r in args.roles.split(",") if r.strip()] or None
    if not args.check:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    return run_daemon(cfg, fake=args.fake, roles=roles, check=args.check)
