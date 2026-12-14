"""Engine seam: exposes ``engine.telemetry``, runs the resource sampler, flushes on shutdown."""
from __future__ import annotations

import asyncio
import logging
import math
import shutil
import threading

from ..thor_hw import ThorHardwareSampler, hw_record
from . import _opt
from . import install as _install
from .sampler import Sampler

log = logging.getLogger(__name__)

_HW_MIN_S = 0.05


def install(engine) -> None:
    cfg = getattr(engine, "cfg", None)
    tel = _install(cfg)
    engine.telemetry = tel
    closers = getattr(engine, "closers", None)

    sampler = None
    if tel.enabled and (cfg.get("TELEMETRY_SAMPLER", "on") if cfg is not None else "on").lower() not in (
            "off", "0", "false", "no"):
        try:
            interval = float(cfg.get("TELEMETRY_SAMPLE_S", "5") or 5) if cfg is not None else 5.0
        except ValueError:
            interval = 5.0
        sampler = Sampler(interval, engine=engine, telemetry=tel,
                          emit=lambda k, v: engine.emit(k, v))
        sampler.start()

    hw_sampler = None
    hw_stop = threading.Event()
    hw_thread = None
    if tel.enabled and shutil.which("tegrastats") and _opt(cfg, "TELEMETRY_HW", "on").lower() not in (
            "off", "0", "false", "no"):
        try:
            try:
                hw_s = float(_opt(cfg, "TELEMETRY_HW_S", "1.0"))
            except (ValueError, OverflowError):
                hw_s = 1.0
            if math.isfinite(hw_s) and hw_s > 0:
                hw_s = max(hw_s, _HW_MIN_S)
                hw_sampler = ThorHardwareSampler(interval_ms=int(1000 * hw_s), keep_history=False)
                hw_sampler.start()

                def _hw_writer(sampler=hw_sampler, wait_s=hw_s) -> None:
                    while not hw_stop.wait(wait_s):
                        latest = sampler.latest()
                        if latest is not None:
                            tel.hw(**hw_record(latest))

                hw_thread = threading.Thread(target=_hw_writer, name="thor-hw-writer", daemon=True)
                hw_thread.start()
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail hub startup
            log.warning("thor hw stream disabled: %s: %s", type(exc).__name__, exc)
            hw_stop.set()
            if hw_sampler is not None:
                try:
                    hw_sampler.stop()
                except Exception:  # noqa: BLE001
                    pass
            hw_sampler = None
            hw_thread = None

    async def close() -> None:
        if hw_thread is not None:
            hw_stop.set()
            await asyncio.to_thread(hw_thread.join, 2.0)
        if hw_sampler is not None:
            await asyncio.to_thread(hw_sampler.stop)
        if sampler is not None:
            await asyncio.to_thread(sampler.stop)
        tel.close()

    if closers is not None:
        closers.append(close)
