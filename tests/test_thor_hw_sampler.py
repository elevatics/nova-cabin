"""Tests for Jetson AGX Thor 100 ms hardware telemetry sampler."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.thor_hw import (
    HwSample,
    HwSummary,
    OverCurrentWatch,
    ThorHardwareSampler,
    aggregate_hw_summaries,
    integrate_energy_j,
    oc_delta,
    parse_nvidia_smi_line,
    parse_tegrastats_line,
    percentile,
    read_meminfo_mb,
    read_sysfs_hwmon,
    read_thermal_zones,
    summarize_samples,
)

VERBATIM_THOR_LINE = (
    "12-11-2026 06:12:14 RAM 90400/125747MB (lfb 239x4MB) SWAP 1644/2048MB "
    "(cached 617MB) CPU [0%@972,0%@972,18%@972,0%@972,0%@972,0%@972,0%@972,"
    "9%@972,0%@1620,10%@1620,18%@972,0%@972,18%@972,0%@972] "
    "cpu@42.281C/42.281C tj@44.968C/44.968C soc012@44.968C/44.968C "
    "gpu@43.937C/43.937C soc345@40.781C/40.781C "
    "VDD_GPU 3942mW/3942mW/3942mW VDD_CPU_SOC_MSS 7881mW/7881mW/7881mW "
    "VIN_SYS_5V0 7463mW/7463mW/7463mW VIN 27150mW/13575mW/27150mW "
    "oc1_event_cnt 0 oc2_event_cnt 0 oc3_event_cnt 0"
)


def test_parse_tegrastats_line_verbatim_thor():
    sample = parse_tegrastats_line(VERBATIM_THOR_LINE, ts_s=10.0)
    assert sample is not None
    assert sample.ram_used_mb == 90400.0
    assert sample.ram_total_mb == 125747.0
    # Average across 14 cores: (18+9+10+18+18)/14 = 73/14 ~= 5.214%
    assert sample.cpu_util_pct is not None
    assert abs(sample.cpu_util_pct - (73.0 / 14.0)) < 1e-6
    assert sample.cpu_temp_c == 42.281
    assert sample.tj_temp_c == 44.968
    assert sample.soc012_temp_c == 44.968
    assert sample.gpu_temp_c == 43.937
    assert sample.soc345_temp_c == 40.781
    assert sample.vdd_gpu_w == 3.942
    assert sample.vdd_cpu_soc_w == 7.881
    assert sample.vin_sys_5v0_w == 7.463
    assert sample.vin_power_w == 27.15
    assert sample.oc_events == {"oc1": 0, "oc2": 0, "oc3": 0}


def test_parse_nvidia_smi_line():
    s1 = parse_nvidia_smi_line("64, 48, 22.50", ts_s=1.0)
    assert s1 is not None
    assert s1.gpu_util_pct == 64.0
    assert s1.gpu_temp_c == 48.0
    assert s1.vdd_gpu_w == 22.50

    s2 = parse_nvidia_smi_line("[N/A], 44, [N/A]", ts_s=1.1)
    assert s2 is not None
    assert s2.gpu_util_pct is None
    assert s2.gpu_temp_c == 44.0
    assert s2.vdd_gpu_w is None
    assert parse_nvidia_smi_line("[N/A], [N/A], [N/A]") is None


def test_mock_sysfs_hwmon_thermals_and_meminfo(tmp_path: Path):
    hwmon_root = tmp_path / "hwmon"
    ina3221 = hwmon_root / "hwmon5"
    ina3221.mkdir(parents=True)
    (ina3221 / "name").write_text("ina3221\n")
    (ina3221 / "in1_label").write_text("VDD_GPU\n")
    (ina3221 / "in1_input").write_text("800\n")
    (ina3221 / "curr1_input").write_text("5000\n")  # 4.0 W
    (ina3221 / "curr1_crit_alarm").write_text("0\n")

    ina238 = hwmon_root / "hwmon6"
    ina238.mkdir(parents=True)
    (ina238 / "name").write_text("ina238\n")
    (ina238 / "power1_input").write_text("29222000\n")  # 29.222 W
    (ina238 / "power1_max_alarm").write_text("1\n")

    res = read_sysfs_hwmon(hwmon_root)
    assert abs(res["rails_w"]["VDD_GPU"] - 4.0) < 1e-6
    assert abs(res["rails_w"]["VIN"] - 29.222) < 1e-6
    assert res["alarms"] == ["ina238:power1_max_alarm=1"]

    troot = tmp_path / "thermal"
    for idx, (ztype, mdeg) in enumerate([("tj-thermal", 45500), ("gpu-thermal", 44000), ("cpu-thermal", 42500)]):
        zd = troot / f"thermal_zone{idx}"
        zd.mkdir(parents=True)
        (zd / "type").write_text(ztype + "\n")
        (zd / "temp").write_text(str(mdeg) + "\n")
    zones = read_thermal_zones(troot)
    assert zones == {"tj": 45.5, "gpu": 44.0, "cpu": 42.5}

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       102400 kB\nMemAvailable:    25600 kB\n")
    used_mb, total_mb = read_meminfo_mb(meminfo)
    assert total_mb == 100.0
    assert used_mb == 75.0


def test_integrate_energy_percentile_and_throttle_summary():
    assert integrate_energy_j([0.0, 0.5, 1.0], [20.0, 40.0, 20.0]) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert abs((percentile([10.0, 20.0, 30.0, 40.0], 95.0) or 0.0) - 38.5) < 1e-6

    samples = [
        HwSample(
            ts_s=0.0,
            vin_power_w=20.0,
            gpu_util_pct=10.0,
            cpu_util_pct=5.0,
            gpu_temp_c=44.0,
            cpu_temp_c=42.0,
            soc012_temp_c=43.0,
            tj_temp_c=45.0,
            ram_used_mb=10000.0,
            ram_total_mb=125747.0,
            oc_events={"oc1": 0},
        ),
        HwSample(
            ts_s=1.0,
            vin_power_w=60.0,
            gpu_util_pct=90.0,
            cpu_util_pct=25.0,
            gpu_temp_c=52.0,
            cpu_temp_c=46.0,
            soc012_temp_c=49.0,
            tj_temp_c=86.0,
            ram_used_mb=10512.0,
            ram_total_mb=125747.0,
            oc_events={"oc1": 2},
            hwmon_alarms=["ina238:power1_max_alarm=1"],
        ),
    ]
    summary = summarize_samples(
        samples,
        interval_ms=100,
        duration_s=1.0,
        output_tokens=80,
        turns=2,
        idle_baseline_w=15.0,
    )
    assert summary.total_energy_j == 40.0
    assert summary.net_energy_j == 25.0
    assert summary.output_tok_per_joule == 2.0
    assert summary.joules_per_turn == 20.0
    assert summary.temps["gpu"].delta_c == 8.0
    assert summary.temps["tj"].peak_c == 86.0
    assert summary.ram_delta_mb == 512.0
    assert "oc1_delta:2" in summary.thermal_throttle_flags
    assert "tj_high:86.0C" in summary.thermal_throttle_flags
    assert "ina238:power1_max_alarm=1" in summary.thermal_throttle_flags


def test_offline_sampler_window_and_aggregation():
    sampler = ThorHardwareSampler(interval_ms=100, offline=True)
    idle = sampler.measure_idle_baseline(duration_s=0.2)
    assert idle == 14.5

    summaries = []
    for tok in (40, 80):
        with sampler.window(idle_baseline_w=idle) as state:
            state["output_tokens"] = tok
            state["turns"] = 1
        assert state["summary"] is not None
        summaries.append(state["summary"])

    agg = aggregate_hw_summaries(summaries)
    assert agg.output_tokens == 120
    assert agg.turns == 2
    assert agg.total_energy_j is not None and agg.total_energy_j > 0
    assert agg.output_tok_per_joule is not None and agg.output_tok_per_joule > 0
    assert agg.joules_per_turn is not None and agg.joules_per_turn > 0


class _Clock:
    def __init__(self) -> None:
        self.now = 10.0

    def __call__(self) -> float:
        return self.now


def test_oc_delta_counts_increase_only():
    assert oc_delta({"oc3": 10, "oc1": 4}, {"oc3": 15, "oc1": 2, "oc2": 9}) == {"oc3": 5, "oc1": 0}


def test_overcurrent_watch_holds_then_clears():
    clock = _Clock()
    w = OverCurrentWatch(hold_s=5.0, clock=clock)
    assert w.update(HwSample(ts_s=0.0, oc_events={"oc3": 0})) is False
    assert w.update(HwSample(ts_s=1.0, oc_events={"oc3": 3})) is True
    clock.now += 2.0
    assert w.update(HwSample(ts_s=2.0, oc_events={"oc3": 3})) is True
    clock.now += 6.0
    assert w.update(HwSample(ts_s=3.0, oc_events={"oc3": 3})) is False
    assert w.events == {"oc3": 3}


def test_overcurrent_watch_stale_sample_keeps_baseline():
    w = OverCurrentWatch(clock=_Clock())
    w.update(HwSample(ts_s=0.0, oc_events={"oc3": 5}))
    w.update(HwSample(ts_s=1.0, oc_events={}))
    w.update(HwSample(ts_s=2.0, oc_events={"oc3": 6}))
    assert w.events == {"oc3": 1}


def test_overcurrent_watch_crit_alarm_holds():
    w = OverCurrentWatch(clock=_Clock())
    alarm = "ina3221:curr1_crit_alarm=1"
    assert w.update(HwSample(ts_s=0.0, hwmon_alarms=[alarm])) is True
    assert w.last_alarms == [alarm]
    assert OverCurrentWatch(clock=_Clock()).update(
        HwSample(ts_s=0.0, hwmon_alarms=["ina3221:curr1_warn_alarm=1"])
    ) is False


def test_overcurrent_watch_counter_reset_is_quiet():
    w = OverCurrentWatch(clock=_Clock())
    assert w.update(HwSample(ts_s=0.0, oc_events={"oc3": 100})) is False
    assert w.update(HwSample(ts_s=1.0, oc_events={"oc3": 5})) is False
    assert w.update(HwSample(ts_s=2.0, oc_events={"oc3": 5})) is False
    assert w.events.get("oc3", 0) == 0
    assert w.update(None) is False


def test_summary_reports_oc_event_deltas():
    samples = [
        HwSample(ts_s=0.0, vin_power_w=20.0, oc_events={"oc3": 0}),
        HwSample(ts_s=1.0, vin_power_w=30.0, oc_events={"oc3": 7}),
    ]
    summary = summarize_samples(samples, interval_ms=100, duration_s=1.0)
    assert summary.oc_event_deltas == {"oc3": 7}
    assert summary.to_dict()["oc_event_deltas"] == {"oc3": 7}
    assert "oc3_delta:7" in summary.thermal_throttle_flags


def test_aggregate_sums_oc_event_deltas():
    parts = [
        HwSummary(sample_count=2, duration_s=1.0, oc_event_deltas={"oc3": 4, "oc1": 2}),
        HwSummary(sample_count=2, duration_s=1.0, oc_event_deltas={"oc3": 3}),
    ]
    agg = aggregate_hw_summaries(parts)
    assert agg.oc_event_deltas == {"oc3": 7, "oc1": 2}
    assert agg.to_dict()["oc_event_deltas"] == {"oc3": 7, "oc1": 2}
