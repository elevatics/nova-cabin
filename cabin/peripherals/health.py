"""Pi hardware sampler: one ``hw`` record per interval from /proc, /sys, vcgencmd and the provider counters."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cabin.pihost import probe

log = logging.getLogger("peripherals.health")


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _cpu_jiffies(text: str) -> dict[str, tuple[int, int]]:
    """(busy, total) per ``cpu``/``cpuN`` line of /proc/stat."""
    rows: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        m = re.match(r"(cpu\d*)\s+(.*)", line)
        if not m:
            continue
        v = [int(x) for x in m.group(2).split()]
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        total = sum(v[:8])
        rows[m.group(1)] = (total - idle, total)
    return rows


def _pct(prev: tuple[int, int], cur: tuple[int, int]) -> float:
    total = cur[1] - prev[1]
    return round(100.0 * (cur[0] - prev[0]) / total, 1) if total > 0 else 0.0


class HostSampler:
    def __init__(
        self,
        interval_s: float = 1.0,
        *,
        write: Callable[[dict], None],
        provider: Any = None,
        run: Callable[[list[str]], str | None] = probe._run,
        root: Path = Path("/"),
        slow_every: int = 5,
    ) -> None:
        self.interval_s = interval_s
        self._write = write
        self._provider = provider
        self._run = run
        self._root = root
        self._slow_every = max(1, slow_every)
        self._n = 0
        self._prev_cpu: dict[str, tuple[int, int]] = {}
        self._prev_frames: tuple[float, int] | None = None
        self._slow: dict[str, Any] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ── probes ──
    def _cpu(self, rec: dict) -> None:
        cur = _cpu_jiffies(_read(self._root / "proc/stat") or "")
        prev, self._prev_cpu = self._prev_cpu, cur
        if not prev or "cpu" not in cur or "cpu" not in prev:
            return
        rec["cpu_pct"] = _pct(prev["cpu"], cur["cpu"])
        cores = sorted((k for k in cur if k != "cpu"), key=lambda k: int(k[3:]))
        rec["cpu_per_core"] = [_pct(prev[k], cur[k]) for k in cores if k in prev]

    def _load(self, rec: dict) -> None:
        raw = _read(self._root / "proc/loadavg")
        if raw:
            rec["load1"] = float(raw.split()[0])

    def _mem(self, rec: dict) -> None:
        info: dict[str, int] = {}
        for line in (_read(self._root / "proc/meminfo") or "").splitlines():
            m = re.match(r"(\w+):\s+(\d+)\s+kB", line)
            if m:
                info[m.group(1)] = int(m.group(2))
        if "MemTotal" in info and "MemAvailable" in info:
            rec["mem_total_mb"] = info["MemTotal"] // 1024
            rec["mem_used_mb"] = (info["MemTotal"] - info["MemAvailable"]) // 1024

    def _temp(self, rec: dict) -> None:
        raw = _read(self._root / "sys/class/thermal/thermal_zone0/temp")
        if raw:
            rec["temp_c"] = int(raw) / 1000.0

    def _arm_mhz(self, rec: dict) -> None:
        raw = _read(self._root / "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        if raw:
            rec["arm_mhz"] = int(raw) / 1000.0

    def _eth(self, rec: dict) -> None:
        raw = _read(self._root / "sys/class/net/eth0/speed")
        if raw and raw.lstrip("-").isdigit() and int(raw) > 0:
            rec["eth_speed_mbps"] = int(raw)

    def _slow_probes(self) -> None:
        slow: dict[str, Any] = {}
        raw = self._run(["vcgencmd", "get_throttled"])
        bits = probe.parse_throttled(raw) if raw else None
        if bits is not None:
            slow["throttled"] = bits
        wl = probe.parse_proc_wireless(_read(self._root / "proc/net/wireless") or "")
        if wl:
            wifi: dict[str, Any] = {"signal_dbm": wl["signal_dbm"]}
            out = self._run(["iw", "dev", wl["iface"], "link"])
            rate = probe.parse_iw_link(out) if out else None
            if rate is not None:
                wifi["bitrate_mbps"] = rate
            slow["wifi"] = wifi
        self._slow = slow

    def _counters(self, rec: dict) -> None:
        fn = getattr(self._provider, "counters", None)
        if fn is None:
            return
        c = dict(fn())
        now = time.monotonic()
        frames = c.get("camera_frames")
        if isinstance(frames, int):
            if self._prev_frames is not None and now > self._prev_frames[0]:
                fps = (frames - self._prev_frames[1]) / (now - self._prev_frames[0])
                rec["camera_fps"] = round(max(0.0, fps), 1)
            self._prev_frames = (now, frames)
        rec.update(c)

    def sample(self) -> dict:
        rec: dict[str, Any] = {}
        if self._n % self._slow_every == 0:
            self._guard(self._slow_probes)
        self._n += 1
        for probe_fn in (self._cpu, self._load, self._mem, self._temp, self._arm_mhz, self._eth, self._counters):
            self._guard(probe_fn, rec)
        rec.update(self._slow)
        return rec

    @staticmethod
    def _guard(fn: Callable[..., None], *args: Any) -> None:
        try:
            fn(*args)
        except Exception:  # noqa: BLE001
            log.debug("hw probe %s failed", getattr(fn, "__name__", fn), exc_info=True)

    # ── thread ──
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._write(self.sample())
            except Exception:  # noqa: BLE001
                log.debug("hw sample failed", exc_info=True)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pi-hw-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
