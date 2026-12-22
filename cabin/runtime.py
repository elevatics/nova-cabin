"""Hosts the Engine on a dedicated asyncio thread and bridges it to Qt."""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from .config import Settings
from .engine import Engine
from .orchestra import sdnotify

log = logging.getLogger("runtime")


class Bridge(QObject):
    """Created on the GUI thread; emitting from the engine thread is queued."""
    update = Signal(str, object)


class Runtime:
    def __init__(self, cfg: Settings, cache: Path, sim: bool = False, autopilot: bool = False,
                 explicit_sim: bool | None = None) -> None:
        self.bridge = Bridge()
        self.engine = Engine(cfg, self.bridge.update.emit, cache, sim=sim, autopilot=autopilot, explicit_sim=explicit_sim)
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        self.thread.start()
        self._ready.wait(10)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)

        async def boot():
            try:
                await self.engine.start()
                sdnotify.start_watchdog(self.loop)
                sdnotify.notify("READY=1")
            except Exception as e:                       # noqa: BLE001
                log.exception("engine start failed")
                self.bridge.update.emit("toast", f"Startup error: {e}")
            finally:
                self._ready.set()
        self.loop.create_task(boot())
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def call(self, fn, *args) -> None:
        """Run a sync engine method on the engine loop."""
        self.loop.call_soon_threadsafe(fn, *args)

    def shutdown(self) -> None:
        for device in (getattr(self.engine, "mic", None), getattr(self.engine, "player", None)):
            if device is not None:
                try:
                    device.close()
                except Exception:                        # noqa: BLE001
                    log.exception("audio close failed")
        timeout_s = float(self.engine.cfg.num("SHUTDOWN_CLOSER_TIMEOUT_S", 15.0)) + 10.0
        fut = asyncio.run_coroutine_threadsafe(self.engine.stop(), self.loop)
        try:
            fut.result(timeout_s)
        except Exception:                                # noqa: BLE001
            log.exception("engine stop failed")
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2.0)
        if self.thread.is_alive():
            log.warning("engine thread still running after shutdown")
