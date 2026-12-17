"""100 ms hardware telemetry sampler for NVIDIA Jetson AGX Thor.

Samples GPU/CPU/SoC performance, rail power, cumulative energy (J),
thermals, throttle/over-current alarms, and unified memory without sudo.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_RAM_RE = re.compile(r"\bRAM\s+(\d+)/(\d+)MB")
_CPU_BLOCK_RE = re.compile(r"\bCPU\s+\[([^\]]+)\]")
_CPU_CORE_RE = re.compile(r"(\d+(?:\.\d+)?)%@\d+")
_GR3D_RE = re.compile(r"\bGR3D_FREQ\s+(\d+(?:\.\d+)?)%")
_TEMP_RE = re.compile(r"\b(cpu|tj|soc012|soc345|gpu)@(-?\d+(?:\.\d+)?)C")
_RAIL_MW_RE = re.compile(r"\b(VDD_GPU|VDD_CPU_SOC_MSS|VIN_SYS_5V0|VIN)\s+(\d+)mW")
_OC_RE = re.compile(r"\b(oc[123])_event_cnt\s+(\d+)")


@dataclass(slots=True)
class HwSample:
    """Single hardware telemetry snapshot."""

    ts_s: float
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    cpu_util_pct: float | None = None
    gpu_util_pct: float | None = None
    vin_power_w: float | None = None
    vdd_gpu_w: float | None = None
    vdd_cpu_soc_w: float | None = None
    vin_sys_5v0_w: float | None = None
    gpu_temp_c: float | None = None
    cpu_temp_c: float | None = None
    soc012_temp_c: float | None = None
    soc345_temp_c: float | None = None
    tj_temp_c: float | None = None
    oc_events: dict[str, int] = field(default_factory=dict)
    hwmon_alarms: list[str] = field(default_factory=list)
    source: str = ""


def hw_record(s: HwSample) -> dict[str, Any]:
    """Telemetry fields for a sample: no timestamp or source, None values dropped."""
    out: dict[str, Any] = {}
    for f in fields(s):
        if f.name in ("ts_s", "source"):
            continue
        value = getattr(s, f.name)
        if value is not None:
            out[f.name] = value
    out["src"] = "thor"
    return out


@dataclass(slots=True)
class TempStats:
    """Temperature summary across a sampling window."""

    start_c: float | None = None
    peak_c: float | None = None
    delta_c: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "start_c": _round_opt(self.start_c, 2),
            "peak_c": _round_opt(self.peak_c, 2),
            "delta_c": _round_opt(self.delta_c, 2),
        }


def oc_delta(prev: dict[str, int], cur: dict[str, int]) -> dict[str, int]:
    """Per-counter increase between two readings; counters missing from either side are skipped."""
    return {k: max(0, cur[k] - prev[k]) for k in prev if k in cur}


class OverCurrentWatch:
    """Tracks over-current counter growth and critical hwmon alarms from successive samples."""

    def __init__(self, hold_s: float = 5.0, clock=time.monotonic) -> None:
        self._hold_s = hold_s
        self._clock = clock
        self._prev: dict[str, int] | None = None
        self._last_event_at: float | None = None
        self.events: dict[str, int] = {}
        self.last_alarms: list[str] = []

    def update(self, sample: HwSample | None) -> bool:
        """Fold in a sample; True while within ``hold_s`` of the last over-current evidence."""
        now = self._clock()
        if sample is not None:
            self.last_alarms = list(sample.hwmon_alarms)
            fresh = False
            if self._prev is not None:
                for key, n in oc_delta(self._prev, sample.oc_events).items():
                    if n > 0:
                        self.events[key] = self.events.get(key, 0) + n
                        fresh = True
            self._prev = {**(self._prev or {}), **sample.oc_events}
            if fresh or any("crit_alarm" in a for a in sample.hwmon_alarms):
                self._last_event_at = now
        return self._last_event_at is not None and now - self._last_event_at < self._hold_s


@dataclass(slots=True)
class HwSummary:
    """Aggregated hardware telemetry summary for a benchmark window."""

    sample_count: int = 0
    interval_ms: int = 100
    duration_s: float = 0.0
    idle_baseline_w: float | None = None
    avg_power_w: float | None = None
    peak_power_w: float | None = None
    avg_gpu_power_w: float | None = None
    avg_cpu_soc_power_w: float | None = None
    total_energy_j: float | None = None
    net_energy_j: float | None = None
    output_tokens: int = 0
    turns: int = 0
    output_tok_per_joule: float | None = None
    joules_per_turn: float | None = None
    temps: dict[str, TempStats] = field(default_factory=dict)
    thermal_throttle_flags: list[str] = field(default_factory=list)
    oc_event_deltas: dict[str, int] = field(default_factory=dict)
    avg_gpu_util_pct: float | None = None
    peak_gpu_util_pct: float | None = None
    avg_cpu_util_pct: float | None = None
    peak_cpu_util_pct: float | None = None
    ram_start_mb: float | None = None
    ram_peak_mb: float | None = None
    ram_delta_mb: float | None = None
    ram_total_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "interval_ms": self.interval_ms,
            "duration_s": round(self.duration_s, 3),
            "idle_baseline_w": _round_opt(self.idle_baseline_w, 2),
            "avg_power_w": _round_opt(self.avg_power_w, 2),
            "peak_power_w": _round_opt(self.peak_power_w, 2),
            "avg_gpu_power_w": _round_opt(self.avg_gpu_power_w, 2),
            "avg_cpu_soc_power_w": _round_opt(self.avg_cpu_soc_power_w, 2),
            "total_energy_j": _round_opt(self.total_energy_j, 2),
            "net_energy_j": _round_opt(self.net_energy_j, 2),
            "output_tokens": self.output_tokens,
            "turns": self.turns,
            "output_tok_per_joule": _round_opt(self.output_tok_per_joule, 3),
            "joules_per_turn": _round_opt(self.joules_per_turn, 2),
            "temps": {k: v.to_dict() for k, v in self.temps.items()},
            "thermal_throttle_flags": list(self.thermal_throttle_flags),
            "oc_event_deltas": dict(self.oc_event_deltas),
            "avg_gpu_util_pct": _round_opt(self.avg_gpu_util_pct, 1),
            "peak_gpu_util_pct": _round_opt(self.peak_gpu_util_pct, 1),
            "avg_cpu_util_pct": _round_opt(self.avg_cpu_util_pct, 1),
            "peak_cpu_util_pct": _round_opt(self.peak_cpu_util_pct, 1),
            "ram_start_mb": _round_opt(self.ram_start_mb, 1),
            "ram_peak_mb": _round_opt(self.ram_peak_mb, 1),
            "ram_delta_mb": _round_opt(self.ram_delta_mb, 1),
            "ram_total_mb": _round_opt(self.ram_total_mb, 1),
        }


def _round_opt(val: float | None, digits: int) -> float | None:
    return round(val, digits) if val is not None else None


def percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100) for a list of floats."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def integrate_energy_j(timestamps_s: list[float], powers_w: list[float]) -> float:
    """Integrate power (W) over time (s) using trapezoidal rule, returning Joules."""
    if len(timestamps_s) != len(powers_w) or len(timestamps_s) < 2:
        return 0.0
    total = 0.0
    for idx in range(1, len(timestamps_s)):
        dt = timestamps_s[idx] - timestamps_s[idx - 1]
        if dt > 0:
            total += 0.5 * (powers_w[idx - 1] + powers_w[idx]) * dt
    return total


def parse_tegrastats_line(line: str, ts_s: float | None = None) -> HwSample | None:
    """Parse one `tegrastats` stdout line into an `HwSample`."""
    raw = line.strip()
    if not raw:
        return None

    sample = HwSample(ts_s=time.monotonic() if ts_s is None else ts_s, source="tegrastats")
    matched = False

    if ram_m := _RAM_RE.search(raw):
        sample.ram_used_mb = float(ram_m.group(1))
        sample.ram_total_mb = float(ram_m.group(2))
        matched = True

    if cpu_m := _CPU_BLOCK_RE.search(raw):
        cores = [float(val) for val in _CPU_CORE_RE.findall(cpu_m.group(1))]
        if cores:
            sample.cpu_util_pct = sum(cores) / len(cores)
            matched = True

    if gr3d_m := _GR3D_RE.search(raw):
        sample.gpu_util_pct = float(gr3d_m.group(1))
        matched = True

    for name, val in _TEMP_RE.findall(raw):
        temp = float(val)
        matched = True
        if name == "cpu":
            sample.cpu_temp_c = temp
        elif name == "tj":
            sample.tj_temp_c = temp
        elif name == "gpu":
            sample.gpu_temp_c = temp
        elif name == "soc012":
            sample.soc012_temp_c = temp
        elif name == "soc345":
            sample.soc345_temp_c = temp

    for rail, mw_str in _RAIL_MW_RE.findall(raw):
        watts = float(mw_str) / 1000.0
        matched = True
        if rail == "VIN":
            sample.vin_power_w = watts
        elif rail == "VDD_GPU":
            sample.vdd_gpu_w = watts
        elif rail == "VDD_CPU_SOC_MSS":
            sample.vdd_cpu_soc_w = watts
        elif rail == "VIN_SYS_5V0":
            sample.vin_sys_5v0_w = watts

    for oc_name, count_str in _OC_RE.findall(raw):
        sample.oc_events[oc_name] = int(count_str)
        matched = True

    return sample if matched else None


def parse_nvidia_smi_line(line: str, ts_s: float | None = None) -> HwSample | None:
    """Parse one `nvidia-smi` CSV line (`util, temp, power_w`)."""
    raw = line.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) < 3:
        return None

    def _opt_float(token: str) -> float | None:
        if not token or token.upper() in {"N/A", "[N/A]", "ERR!"}:
            return None
        try:
            return float(token)
        except ValueError:
            return None

    util = _opt_float(parts[0])
    temp = _opt_float(parts[1])
    power = _opt_float(parts[2])
    if util is None and temp is None and power is None:
        return None
    return HwSample(
        ts_s=time.monotonic() if ts_s is None else ts_s,
        gpu_util_pct=util,
        gpu_temp_c=temp,
        vdd_gpu_w=power,
        source="nvidia-smi",
    )


def _read_text_safe(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError as exc:
        log.debug("Failed to read sysfs %s: %s", path, exc)
        return None


def _read_int_safe(path: Path) -> int | None:
    text = _read_text_safe(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def read_sysfs_hwmon(
    hwmon_root: Path = Path("/sys/class/hwmon"),
) -> dict[str, Any]:
    """Read power rails (W) and triggered hwmon alarms from `/sys/class/hwmon`."""
    rails: dict[str, float] = {}
    alarms: list[str] = []
    if not hwmon_root.exists():
        return {"rails_w": rails, "alarms": alarms}

    for dev_dir in sorted(hwmon_root.iterdir()):
        if not dev_dir.is_dir():
            continue
        dev_name = _read_text_safe(dev_dir / "name") or dev_dir.name

        # Direct power*_input (micro-Watts, e.g. ina238 VIN)
        for pwr_file in sorted(dev_dir.glob("power*_input")):
            stem = pwr_file.name[: -len("_input")]
            uw = _read_int_safe(pwr_file)
            if uw is None:
                continue
            label = (
                _read_text_safe(dev_dir / f"{stem}_label")
                or _read_text_safe(dev_dir / "label")
                or ("VIN" if dev_name == "ina238" else f"{dev_name}:{stem}")
            )
            rails[label] = uw / 1_000_000.0

        # Channel voltage * current (mV * mA / 1e6 = W, e.g. ina3221)
        for in_file in sorted(dev_dir.glob("in*_input")):
            idx = in_file.name[len("in") : -len("_input")]
            curr_file = dev_dir / f"curr{idx}_input"
            if not curr_file.exists():
                continue
            mv = _read_int_safe(in_file)
            ma = _read_int_safe(curr_file)
            if mv is None or ma is None:
                continue
            label = _read_text_safe(dev_dir / f"in{idx}_label") or f"{dev_name}:ch{idx}"
            rails.setdefault(label, (mv * ma) / 1_000_000.0)

        # Alarm flags
        for alarm_file in sorted(dev_dir.glob("*_alarm")):
            val = _read_int_safe(alarm_file)
            if val is not None and val > 0:
                alarms.append(f"{dev_name}:{alarm_file.name}={val}")

    return {"rails_w": rails, "alarms": alarms}


def read_thermal_zones(
    thermal_root: Path = Path("/sys/devices/virtual/thermal"),
) -> dict[str, float]:
    """Read thermal zone temperatures (°C) keyed by normalized sensor name."""
    temps: dict[str, float] = {}
    if not thermal_root.exists():
        return temps

    for zone_dir in sorted(thermal_root.glob("thermal_zone*")):
        if not zone_dir.is_dir():
            continue
        ztype = (_read_text_safe(zone_dir / "type") or zone_dir.name).lower()
        mdeg = _read_int_safe(zone_dir / "temp")
        if mdeg is None:
            continue
        temp_c = mdeg / 1000.0
        if "tj" in ztype:
            temps["tj"] = temp_c
        elif "gpu" in ztype:
            temps["gpu"] = temp_c
        elif "cpu" in ztype:
            temps["cpu"] = temp_c
        elif "soc012" in ztype:
            temps["soc012"] = temp_c
        elif "soc345" in ztype:
            temps["soc345"] = temp_c
        else:
            temps[ztype] = temp_c
    return temps


def read_meminfo_mb(
    meminfo_path: Path = Path("/proc/meminfo"),
) -> tuple[float | None, float | None]:
    """Return `(used_mb, total_mb)` from `/proc/meminfo`."""
    text = _read_text_safe(meminfo_path)
    if not text:
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    if total_kb is None:
        return None, None
    total_mb = total_kb / 1024.0
    used_mb = ((total_kb - avail_kb) / 1024.0) if avail_kb is not None else None
    return used_mb, total_mb


def _temp_stats(values: list[float]) -> TempStats:
    if not values:
        return TempStats()
    start = values[0]
    peak = max(values)
    return TempStats(start_c=start, peak_c=peak, delta_c=peak - start)


def summarize_samples(
    samples: list[HwSample],
    *,
    interval_ms: int = 100,
    duration_s: float = 0.0,
    output_tokens: int = 0,
    turns: int = 0,
    idle_baseline_w: float | None = None,
    throttle_tj_c: float = 85.0,
) -> HwSummary:
    """Aggregate raw `HwSample` measurements into a `HwSummary`."""
    if not samples:
        return HwSummary(
            sample_count=0,
            interval_ms=interval_ms,
            duration_s=duration_s,
            idle_baseline_w=idle_baseline_w,
            output_tokens=output_tokens,
            turns=turns,
        )

    eff_duration = duration_s
    if eff_duration <= 0 and len(samples) >= 2:
        eff_duration = max(0.0, samples[-1].ts_s - samples[0].ts_s)

    # Active module power series: prefer VIN, fall back to rail sum if VIN absent.
    power_pairs: list[tuple[float, float]] = []
    gpu_powers: list[float] = []
    cpu_soc_powers: list[float] = []
    gpu_utils: list[float] = []
    cpu_utils: list[float] = []
    rams_used: list[float] = []
    rams_total: list[float] = []
    gpu_temps: list[float] = []
    cpu_temps: list[float] = []
    soc_temps: list[float] = []
    tj_temps: list[float] = []
    oc_first: dict[str, int] = {}
    oc_last: dict[str, int] = {}
    alarm_set: set[str] = set()

    for s in samples:
        total_w = s.vin_power_w
        if total_w is None:
            parts = [p for p in (s.vdd_gpu_w, s.vdd_cpu_soc_w, s.vin_sys_5v0_w) if p is not None]
            if parts:
                total_w = sum(parts)
        if total_w is not None:
            power_pairs.append((s.ts_s, total_w))

        if s.vdd_gpu_w is not None:
            gpu_powers.append(s.vdd_gpu_w)
        if s.vdd_cpu_soc_w is not None:
            cpu_soc_powers.append(s.vdd_cpu_soc_w)
        if s.gpu_util_pct is not None:
            gpu_utils.append(s.gpu_util_pct)
        if s.cpu_util_pct is not None:
            cpu_utils.append(s.cpu_util_pct)
        if s.ram_used_mb is not None:
            rams_used.append(s.ram_used_mb)
        if s.ram_total_mb is not None:
            rams_total.append(s.ram_total_mb)
        if s.gpu_temp_c is not None:
            gpu_temps.append(s.gpu_temp_c)
        if s.cpu_temp_c is not None:
            cpu_temps.append(s.cpu_temp_c)
        if s.tj_temp_c is not None:
            tj_temps.append(s.tj_temp_c)
        soc_vals = [t for t in (s.soc012_temp_c, s.soc345_temp_c) if t is not None]
        if soc_vals:
            soc_temps.append(max(soc_vals))
        for oc_key, oc_val in s.oc_events.items():
            oc_first.setdefault(oc_key, oc_val)
            oc_last[oc_key] = oc_val
        alarm_set.update(s.hwmon_alarms)

    avg_power_w: float | None = None
    peak_power_w: float | None = None
    total_energy_j: float | None = None
    net_energy_j: float | None = None

    if power_pairs:
        ts_list = [p[0] for p in power_pairs]
        pw_list = [p[1] for p in power_pairs]
        avg_power_w = sum(pw_list) / len(pw_list)
        peak_power_w = max(pw_list)
        if len(power_pairs) >= 2 and (ts_list[-1] - ts_list[0]) > 0:
            total_energy_j = integrate_energy_j(ts_list, pw_list)
        elif eff_duration > 0:
            total_energy_j = avg_power_w * eff_duration

        if total_energy_j is not None and idle_baseline_w is not None and eff_duration > 0:
            net_energy_j = max(0.0, total_energy_j - (idle_baseline_w * eff_duration))

    tok_per_j: float | None = None
    j_per_turn: float | None = None
    if total_energy_j is not None and total_energy_j > 0:
        if output_tokens > 0:
            tok_per_j = output_tokens / total_energy_j
        if turns > 0:
            j_per_turn = total_energy_j / turns

    throttle_flags = sorted(alarm_set)
    oc_event_deltas = {k: n for k, n in sorted(oc_delta(oc_first, oc_last).items()) if n > 0}
    throttle_flags.extend(f"{k}_delta:{n}" for k, n in oc_event_deltas.items())
    if tj_temps and max(tj_temps) >= throttle_tj_c:
        throttle_flags.append(f"tj_high:{max(tj_temps):.1f}C")

    ram_start = rams_used[0] if rams_used else None
    ram_peak = max(rams_used) if rams_used else None
    ram_delta = (ram_peak - ram_start) if (ram_start is not None and ram_peak is not None) else None

    return HwSummary(
        sample_count=len(samples),
        interval_ms=interval_ms,
        duration_s=eff_duration,
        idle_baseline_w=idle_baseline_w,
        avg_power_w=avg_power_w,
        peak_power_w=peak_power_w,
        avg_gpu_power_w=(sum(gpu_powers) / len(gpu_powers)) if gpu_powers else None,
        avg_cpu_soc_power_w=(sum(cpu_soc_powers) / len(cpu_soc_powers)) if cpu_soc_powers else None,
        total_energy_j=total_energy_j,
        net_energy_j=net_energy_j,
        output_tokens=output_tokens,
        turns=turns,
        output_tok_per_joule=tok_per_j,
        joules_per_turn=j_per_turn,
        temps={
            "gpu": _temp_stats(gpu_temps),
            "cpu": _temp_stats(cpu_temps),
            "soc": _temp_stats(soc_temps),
            "tj": _temp_stats(tj_temps),
        },
        thermal_throttle_flags=throttle_flags,
        oc_event_deltas=oc_event_deltas,
        avg_gpu_util_pct=(sum(gpu_utils) / len(gpu_utils)) if gpu_utils else None,
        peak_gpu_util_pct=max(gpu_utils) if gpu_utils else None,
        avg_cpu_util_pct=(sum(cpu_utils) / len(cpu_utils)) if cpu_utils else None,
        peak_cpu_util_pct=max(cpu_utils) if cpu_utils else None,
        ram_start_mb=ram_start,
        ram_peak_mb=ram_peak,
        ram_delta_mb=ram_delta,
        ram_total_mb=max(rams_total) if rams_total else None,
    )


class ThorHardwareSampler:
    """Background 100 ms sensor sampler using tegrastats, nvidia-smi, and sysfs."""

    def __init__(
        self,
        *,
        interval_ms: int = 100,
        offline: bool = False,
        throttle_tj_c: float = 85.0,
        keep_history: bool = True,
    ) -> None:
        self.interval_ms = max(50, interval_ms)
        self.keep_history = keep_history
        self.offline = offline
        self.throttle_tj_c = throttle_tj_c

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._running = False
        self._start_ts = 0.0
        self._samples: list[HwSample] = []
        self._latest_tegra: HwSample | None = None
        self._latest_nvsmi: HwSample | None = None
        self._procs: list[subprocess.Popen[str]] = []
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        """Start background hardware telemetry collection."""
        if self._running:
            return
        self._stop_event.clear()
        self._samples = []
        self._latest_tegra = None
        self._latest_nvsmi = None
        self._start_ts = time.monotonic()
        self._running = True

        if self.offline:
            return

        tegrastats_bin = shutil.which("tegrastats")
        nvsmi_bin = shutil.which("nvidia-smi")

        if tegrastats_bin:
            self._spawn_reader(
                [tegrastats_bin, "--interval", str(self.interval_ms)],
                parser="tegrastats",
            )
        if nvsmi_bin:
            self._spawn_reader(
                [
                    nvsmi_bin,
                    "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    str(self.interval_ms),
                ],
                parser="nvidia-smi",
            )

        ticker = threading.Thread(
            target=self._ticker_loop,
            name="thor-hw-ticker",
            daemon=True,
        )
        ticker.start()
        self._threads.append(ticker)

    def _spawn_reader(self, cmd: list[str], *, parser: str) -> None:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            log.debug("Could not launch %s: %s", cmd[0], exc)
            return

        self._procs.append(proc)
        thread = threading.Thread(
            target=self._read_stream_loop,
            args=(proc, parser),
            name=f"thor-hw-{parser}",
            daemon=True,
        )
        thread.start()
        self._threads.append(thread)

    def _read_stream_loop(self, proc: subprocess.Popen[str], parser: str) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            for line in iter(stdout.readline, ""):
                if self._stop_event.is_set():
                    break
                now = time.monotonic()
                if parser == "tegrastats":
                    parsed = parse_tegrastats_line(line, ts_s=now)
                    if parsed is not None:
                        with self._lock:
                            self._latest_tegra = parsed
                else:
                    parsed = parse_nvidia_smi_line(line, ts_s=now)
                    if parsed is not None:
                        with self._lock:
                            self._latest_nvsmi = parsed
        except (OSError, ValueError) as exc:
            log.debug("Stream loop %s ended: %s", parser, exc)

    def _collect_snapshot(self, now: float) -> HwSample:
        sysfs = read_sysfs_hwmon()
        zones = read_thermal_zones()
        mem_used, mem_total = read_meminfo_mb()
        rails = sysfs["rails_w"]

        with self._lock:
            tegra = self._latest_tegra
            nvsmi = self._latest_nvsmi

        use_tegra = tegra is not None and (now - tegra.ts_s) <= 1.0
        use_nvsmi = nvsmi is not None and (now - nvsmi.ts_s) <= 1.0

        sample = HwSample(
            ts_s=now,
            ram_used_mb=(
                tegra.ram_used_mb if (use_tegra and tegra and tegra.ram_used_mb) else mem_used
            ),
            ram_total_mb=(
                tegra.ram_total_mb if (use_tegra and tegra and tegra.ram_total_mb) else mem_total
            ),
            cpu_util_pct=tegra.cpu_util_pct if (use_tegra and tegra) else None,
            gpu_util_pct=(
                nvsmi.gpu_util_pct
                if (use_nvsmi and nvsmi and nvsmi.gpu_util_pct is not None)
                else (tegra.gpu_util_pct if (use_tegra and tegra) else None)
            ),
            vin_power_w=(
                tegra.vin_power_w
                if (use_tegra and tegra and tegra.vin_power_w is not None)
                else rails.get("VIN")
            ),
            vdd_gpu_w=(
                tegra.vdd_gpu_w
                if (use_tegra and tegra and tegra.vdd_gpu_w is not None)
                else (
                    nvsmi.vdd_gpu_w
                    if (use_nvsmi and nvsmi and nvsmi.vdd_gpu_w is not None)
                    else rails.get("VDD_GPU")
                )
            ),
            vdd_cpu_soc_w=(
                tegra.vdd_cpu_soc_w
                if (use_tegra and tegra and tegra.vdd_cpu_soc_w is not None)
                else rails.get("VDD_CPU_SOC_MSS")
            ),
            vin_sys_5v0_w=(
                tegra.vin_sys_5v0_w
                if (use_tegra and tegra and tegra.vin_sys_5v0_w is not None)
                else rails.get("VIN_SYS_5V0")
            ),
            gpu_temp_c=(
                tegra.gpu_temp_c
                if (use_tegra and tegra and tegra.gpu_temp_c is not None)
                else (
                    zones.get("gpu")
                    if zones.get("gpu") is not None
                    else (nvsmi.gpu_temp_c if (use_nvsmi and nvsmi) else None)
                )
            ),
            cpu_temp_c=(
                tegra.cpu_temp_c
                if (use_tegra and tegra and tegra.cpu_temp_c is not None)
                else zones.get("cpu")
            ),
            soc012_temp_c=(
                tegra.soc012_temp_c
                if (use_tegra and tegra and tegra.soc012_temp_c is not None)
                else zones.get("soc012")
            ),
            soc345_temp_c=(
                tegra.soc345_temp_c
                if (use_tegra and tegra and tegra.soc345_temp_c is not None)
                else zones.get("soc345")
            ),
            tj_temp_c=(
                tegra.tj_temp_c
                if (use_tegra and tegra and tegra.tj_temp_c is not None)
                else zones.get("tj")
            ),
            oc_events=dict(tegra.oc_events) if (use_tegra and tegra) else {},
            hwmon_alarms=list(sysfs["alarms"]),
            source="thor-merged",
        )
        return sample

    def _record(self, sample: HwSample) -> None:
        with self._lock:
            if self.keep_history:
                self._samples.append(sample)
            else:
                self._samples = [sample]

    def latest(self) -> HwSample | None:
        """Return the newest recorded sample, or None before the first tick."""
        with self._lock:
            return self._samples[-1] if self._samples else None

    def _ticker_loop(self) -> None:
        step_s = self.interval_ms / 1000.0
        next_t = time.monotonic()
        while not self._stop_event.is_set():
            snap = self._collect_snapshot(time.monotonic())
            self._record(snap)
            next_t += step_s
            wait_s = next_t - time.monotonic()
            if wait_s > 0:
                self._stop_event.wait(wait_s)
            else:
                next_t = time.monotonic()

    def _terminate_processes(self) -> None:
        for proc in self._procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError as exc:
                    log.debug("terminate error: %s", exc)
        for proc in self._procs:
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except OSError as exc:
                    log.debug("kill error: %s", exc)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        self._procs.clear()

    def stop(
        self,
        *,
        output_tokens: int = 0,
        turns: int = 0,
        idle_baseline_w: float | None = None,
    ) -> HwSummary:
        """Stop collection, clean up subprocesses, and return `HwSummary`."""
        end_ts = time.monotonic()
        duration_s = max(0.0, end_ts - self._start_ts) if self._running else 0.0

        if not self._running:
            return HwSummary(
                sample_count=0,
                interval_ms=self.interval_ms,
                duration_s=0.0,
                idle_baseline_w=idle_baseline_w,
                output_tokens=output_tokens,
                turns=turns,
            )

        self._stop_event.set()
        if not self.offline:
            # Capture a final snapshot so very short turns still have endpoints.
            final_snap = self._collect_snapshot(end_ts)
            with self._lock:
                self._samples.append(final_snap)
            self._terminate_processes()
            for th in self._threads:
                th.join(timeout=1.0)
            self._threads.clear()
        else:
            step_s = self.interval_ms / 1000.0
            eff_dur = max(step_s, duration_s)
            n_pts = max(3, min(20, round(eff_dur / step_s) + 1))
            dt = eff_dur / (n_pts - 1)
            synth: list[HwSample] = []
            for idx in range(n_pts):
                t = self._start_ts + idx * dt
                active = output_tokens > 0
                synth.append(
                    HwSample(
                        ts_s=t,
                        ram_used_mb=8200.0 + (24.0 if active else 0.0),
                        ram_total_mb=125747.0,
                        cpu_util_pct=12.0 if active else 2.0,
                        gpu_util_pct=65.0 if active else 0.0,
                        vin_power_w=42.0 if active else 14.5,
                        vdd_gpu_w=24.0 if active else 2.5,
                        vdd_cpu_soc_w=9.5 if active else 6.0,
                        vin_sys_5v0_w=7.5,
                        gpu_temp_c=44.0 + (0.2 * idx if active else 0.0),
                        cpu_temp_c=42.0 + (0.1 * idx if active else 0.0),
                        soc012_temp_c=44.5,
                        soc345_temp_c=41.0,
                        tj_temp_c=45.0 + (0.25 * idx if active else 0.0),
                        oc_events={"oc1": 0, "oc2": 0, "oc3": 0},
                        source="offline-synthetic",
                    )
                )
            duration_s = eff_dur
            with self._lock:
                self._samples = synth

        self._running = False
        with self._lock:
            samples = list(self._samples)

        return summarize_samples(
            samples,
            interval_ms=self.interval_ms,
            duration_s=duration_s,
            output_tokens=output_tokens,
            turns=turns,
            idle_baseline_w=idle_baseline_w,
            throttle_tj_c=self.throttle_tj_c,
        )

    def measure_idle_baseline(self, duration_s: float = 1.0) -> float | None:
        """Sample idle module baseline power (W) for `duration_s` seconds."""
        if self.offline:
            return 14.5
        self.start()
        try:
            time.sleep(max(0.2, duration_s))
        finally:
            summary = self.stop(output_tokens=0, turns=0)
        return summary.avg_power_w

    @contextmanager
    def window(
        self,
        *,
        idle_baseline_w: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Context manager wrapping a benchmark case; populates `state['summary']` on exit."""
        state: dict[str, Any] = {"output_tokens": 0, "turns": 1, "summary": None}
        self.start()
        try:
            yield state
        finally:
            state["summary"] = self.stop(
                output_tokens=int(state.get("output_tokens") or 0),
                turns=int(state.get("turns") or 0),
                idle_baseline_w=idle_baseline_w,
            )


def aggregate_hw_summaries(summaries: list[HwSummary]) -> HwSummary:
    """Roll up per-case `HwSummary` objects into one model/ensemble `HwSummary`."""
    valid = [s for s in summaries if s.sample_count > 0]
    if not valid:
        return HwSummary()

    total_samples = sum(s.sample_count for s in valid)
    total_dur = sum(s.duration_s for s in valid)
    total_tokens = sum(s.output_tokens for s in valid)
    total_turns = sum(s.turns for s in valid)
    idle_vals = [s.idle_baseline_w for s in valid if s.idle_baseline_w is not None]
    idle_baseline = (sum(idle_vals) / len(idle_vals)) if idle_vals else None

    energies = [s.total_energy_j for s in valid if s.total_energy_j is not None]
    total_energy = sum(energies) if energies else None
    net_energies = [s.net_energy_j for s in valid if s.net_energy_j is not None]
    net_energy = sum(net_energies) if net_energies else None

    avg_p_vals = [(s.avg_power_w, max(0.05, s.duration_s)) for s in valid if s.avg_power_w is not None]
    avg_power = (
        sum(p * d for p, d in avg_p_vals) / sum(d for _, d in avg_p_vals)
        if avg_p_vals
        else None
    )
    peak_p_vals = [s.peak_power_w for s in valid if s.peak_power_w is not None]
    gpu_p_vals = [(s.avg_gpu_power_w, max(0.05, s.duration_s)) for s in valid if s.avg_gpu_power_w is not None]
    cpu_p_vals = [
        (s.avg_cpu_soc_power_w, max(0.05, s.duration_s))
        for s in valid
        if s.avg_cpu_soc_power_w is not None
    ]
    gpu_u_vals = [s.avg_gpu_util_pct for s in valid if s.avg_gpu_util_pct is not None]
    gpu_u_peaks = [s.peak_gpu_util_pct for s in valid if s.peak_gpu_util_pct is not None]
    cpu_u_vals = [s.avg_cpu_util_pct for s in valid if s.avg_cpu_util_pct is not None]
    cpu_u_peaks = [s.peak_cpu_util_pct for s in valid if s.peak_cpu_util_pct is not None]

    temps: dict[str, TempStats] = {}
    for key in ("gpu", "cpu", "soc", "tj"):
        starts = [s.temps[key].start_c for s in valid if key in s.temps and s.temps[key].start_c is not None]
        peaks = [s.temps[key].peak_c for s in valid if key in s.temps and s.temps[key].peak_c is not None]
        if starts and peaks:
            start_c = starts[0]
            peak_c = max(peaks)
            temps[key] = TempStats(start_c=start_c, peak_c=peak_c, delta_c=peak_c - start_c)
        else:
            temps[key] = TempStats()

    ram_starts = [s.ram_start_mb for s in valid if s.ram_start_mb is not None]
    ram_peaks = [s.ram_peak_mb for s in valid if s.ram_peak_mb is not None]
    ram_totals = [s.ram_total_mb for s in valid if s.ram_total_mb is not None]
    ram_start = ram_starts[0] if ram_starts else None
    ram_peak = max(ram_peaks) if ram_peaks else None

    flags: list[str] = []
    seen_flags: set[str] = set()
    for s in valid:
        for flag in s.thermal_throttle_flags:
            if flag not in seen_flags:
                seen_flags.add(flag)
                flags.append(flag)
    oc_totals: dict[str, int] = {}
    for s in valid:
        for key, n in s.oc_event_deltas.items():
            oc_totals[key] = oc_totals.get(key, 0) + n

    tok_per_j = (
        total_tokens / total_energy
        if (total_energy is not None and total_energy > 0 and total_tokens > 0)
        else None
    )
    j_per_turn = (
        total_energy / total_turns
        if (total_energy is not None and total_energy > 0 and total_turns > 0)
        else None
    )

    return HwSummary(
        sample_count=total_samples,
        interval_ms=valid[0].interval_ms,
        duration_s=total_dur,
        idle_baseline_w=idle_baseline,
        avg_power_w=avg_power,
        peak_power_w=max(peak_p_vals) if peak_p_vals else None,
        avg_gpu_power_w=(
            sum(p * d for p, d in gpu_p_vals) / sum(d for _, d in gpu_p_vals)
            if gpu_p_vals
            else None
        ),
        avg_cpu_soc_power_w=(
            sum(p * d for p, d in cpu_p_vals) / sum(d for _, d in cpu_p_vals)
            if cpu_p_vals
            else None
        ),
        total_energy_j=total_energy,
        net_energy_j=net_energy,
        output_tokens=total_tokens,
        turns=total_turns,
        output_tok_per_joule=tok_per_j,
        joules_per_turn=j_per_turn,
        temps=temps,
        thermal_throttle_flags=flags,
        oc_event_deltas=oc_totals,
        avg_gpu_util_pct=(sum(gpu_u_vals) / len(gpu_u_vals)) if gpu_u_vals else None,
        peak_gpu_util_pct=max(gpu_u_peaks) if gpu_u_peaks else None,
        avg_cpu_util_pct=(sum(cpu_u_vals) / len(cpu_u_vals)) if cpu_u_vals else None,
        peak_cpu_util_pct=max(cpu_u_peaks) if cpu_u_peaks else None,
        ram_start_mb=ram_start,
        ram_peak_mb=ram_peak,
        ram_delta_mb=(
            (ram_peak - ram_start) if (ram_start is not None and ram_peak is not None) else None
        ),
        ram_total_mb=max(ram_totals) if ram_totals else None,
    )
