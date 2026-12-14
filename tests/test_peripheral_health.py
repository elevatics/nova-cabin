"""Pi hardware sampler: record shape, slow-probe cadence, failure tolerance, hw stream, provider counters."""
from pathlib import Path

from cabin.peripherals.daemon import LocalPeripheralProvider
from cabin.peripherals.health import HostSampler
from cabin.telemetry import Telemetry
from cabin.telemetry.sink import Sink


def _fixture_root(tmp_path: Path, stat: str) -> Path:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "proc/stat").write_text(stat)
    (tmp_path / "proc/loadavg").write_text("0.52 0.40 0.30 1/200 999\n")
    (tmp_path / "proc/meminfo").write_text(
        "MemTotal:        4096000 kB\nMemAvailable:    3072000 kB\n")
    (tmp_path / "proc/net").mkdir(exist_ok=True)
    (tmp_path / "proc/net/wireless").write_text(
        "Inter-| sta-|   Quality        |   Discarded packets\n"
        " face | tus | link level noise |  nwid\n"
        " wlan0: 0000   60.  -55.  -256        0\n")
    z = tmp_path / "sys/class/thermal/thermal_zone0"
    z.mkdir(parents=True, exist_ok=True)
    (z / "temp").write_text("48500\n")
    f = tmp_path / "sys/devices/system/cpu/cpu0/cpufreq"
    f.mkdir(parents=True, exist_ok=True)
    (f / "scaling_cur_freq").write_text("1800000\n")
    e = tmp_path / "sys/class/net/eth0"
    e.mkdir(parents=True, exist_ok=True)
    (e / "speed").write_text("1000\n")
    return tmp_path


STAT_A = "cpu  100 0 100 800 0 0 0 0\ncpu0 50 0 50 400 0 0 0 0\ncpu1 50 0 50 400 0 0 0 0\n"
STAT_B = "cpu  200 0 200 1000 0 0 0 0\ncpu0 100 0 100 500 0 0 0 0\ncpu1 100 0 100 500 0 0 0 0\n"


class FakeProvider:
    def __init__(self):
        self.frames = 10

    def counters(self):
        return {"camera_frames": self.frames, "gps_fix_ok": True, "faceid_calls": 2}


def _run_factory(calls):
    def run(cmd):
        calls.append(cmd)
        if cmd[0] == "vcgencmd":
            return "throttled=0x50005\n"
        if cmd[0] == "iw":
            return "Connected\n\ttx bitrate: 144.4 MBit/s\n"
        return None
    return run


def test_sampler_record_shape(tmp_path, monkeypatch):
    root = _fixture_root(tmp_path, STAT_A)
    clock = [100.0]
    monkeypatch.setattr("cabin.peripherals.health.time.monotonic", lambda: clock[0])
    prov = FakeProvider()
    s = HostSampler(write=lambda r: None, provider=prov, run=_run_factory([]), root=root)
    s.sample()
    (root / "proc/stat").write_text(STAT_B)
    prov.frames = 40
    clock[0] = 101.0
    rec = s.sample()
    assert rec["cpu_pct"] == 50.0
    assert rec["cpu_per_core"] == [50.0, 50.0]
    assert rec["load1"] == 0.52
    assert rec["mem_total_mb"] == 4000 and rec["mem_used_mb"] == 1000
    assert rec["temp_c"] == 48.5
    assert rec["arm_mhz"] == 1800.0
    assert rec["throttled"] == 0x50005
    assert rec["wifi"] == {"signal_dbm": -55.0, "bitrate_mbps": 144.4}
    assert rec["eth_speed_mbps"] == 1000
    assert rec["camera_fps"] == 30.0
    assert rec["gps_fix_ok"] is True and rec["faceid_calls"] == 2


def test_slow_probes_run_every_fifth_sample(tmp_path):
    root = _fixture_root(tmp_path, STAT_A)
    calls: list = []
    s = HostSampler(write=lambda r: None, run=_run_factory(calls), root=root)
    for _ in range(10):
        s.sample()
    assert sum(1 for c in calls if c[0] == "vcgencmd") == 2


def test_sampler_survives_probe_errors(tmp_path):
    root = _fixture_root(tmp_path, STAT_A)

    def boom(cmd):
        raise RuntimeError("probe failed")

    s = HostSampler(write=lambda r: None, run=boom, root=root)
    rec = s.sample()
    assert rec["temp_c"] == 48.5
    assert rec.get("throttled") is None


def test_telemetry_hw_writes_hw_stream(tmp_path):
    tel = Telemetry(Sink(tmp_path, sqlite=False))
    tel.hw(cpu_pct=5)
    tel.flush()
    assert '"kind": "hw"' in (tmp_path / "hw.jsonl").read_text()


def test_counters_no_device_io():
    opened = []
    prov = LocalPeripheralProvider(start_gpsd=False, video_capture_factory=lambda *a, **k: opened.append(a))
    c = prov.counters()
    for key in ("camera_frames", "camera_frame_age_s", "gps_fix_ok", "gps_fix_age_s", "gps_sats",
                "faceid_calls", "faceid_last_ms"):
        assert key in c
    assert c["camera_frames"] == 0 and c["faceid_calls"] == 0
    assert opened == []
    prov.close()
