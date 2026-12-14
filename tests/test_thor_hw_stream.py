import asyncio
import threading
import types

from cabin import telemetry
from cabin.config import Settings
from cabin.telemetry import plugin
from cabin.thor_hw import HwSample, ThorHardwareSampler, hw_record


def test_keep_history_false_keeps_one_sample():
    s = ThorHardwareSampler(offline=True, keep_history=False)
    s.start()
    for i in range(50):
        s._record(HwSample(ts_s=float(i), vin_power_w=float(i)))
    assert len(s._samples) <= 1
    assert s.latest() is not None
    assert s.latest().vin_power_w == 49.0
    s.stop()


def test_keep_history_true_unchanged():
    s = ThorHardwareSampler(offline=True)
    for i in range(5):
        s._record(HwSample(ts_s=float(i)))
    assert len(s._samples) == 5
    assert s.latest().ts_s == 4.0


def test_latest_none_before_first_sample():
    assert ThorHardwareSampler(offline=True).latest() is None


def test_hw_record_drops_none_and_ts():
    rec = hw_record(HwSample(ts_s=3.0, vin_power_w=20.5, tj_temp_c=None, source="x"))
    assert rec["vin_power_w"] == 20.5
    assert rec["src"] == "thor"
    assert "ts_s" not in rec and "source" not in rec and "tj_temp_c" not in rec


class _FakeSampler:
    instances: list = []

    def __init__(self, **kw):
        self.kw = kw
        self.started = False
        self.stopped = False
        _FakeSampler.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def latest(self):
        return HwSample(ts_s=1.0, vin_power_w=12.0)


def _engine(tmp_path, **raw):
    telemetry.reset()
    cfg = Settings.load(None)
    cfg.raw.update({"NOVA_CABIN_DATA": str(tmp_path), "TELEMETRY_SAMPLER": "off", **raw})
    return types.SimpleNamespace(cfg=cfg, closers=[], emit=lambda k, v: None)


def _writer_alive():
    return [t for t in threading.enumerate() if t.name == "thor-hw-writer" and t.is_alive()]


def test_plugin_starts_hw_only_with_tegrastats(tmp_path, monkeypatch):
    _FakeSampler.instances.clear()
    monkeypatch.setattr(plugin, "ThorHardwareSampler", _FakeSampler)
    try:
        monkeypatch.setattr(plugin.shutil, "which", lambda name: None)
        eng = _engine(tmp_path)
        plugin.install(eng)
        asyncio.run(eng.closers[0]())
        assert _FakeSampler.instances == []
        assert not _writer_alive()
        telemetry.reset()

        monkeypatch.setattr(plugin.shutil, "which", lambda name: "/usr/bin/" + name)
        eng = _engine(tmp_path, TELEMETRY_HW_S="0.05")
        plugin.install(eng)
        assert len(_FakeSampler.instances) == 1
        fake = _FakeSampler.instances[0]
        assert fake.started and fake.kw == {"interval_ms": 50, "keep_history": False}
        assert _writer_alive()
        asyncio.run(eng.closers[0]())
        assert fake.stopped
        assert not _writer_alive()
    finally:
        telemetry.reset()


def test_plugin_hw_off_and_zero_interval(tmp_path, monkeypatch):
    _FakeSampler.instances.clear()
    monkeypatch.setattr(plugin, "ThorHardwareSampler", _FakeSampler)
    monkeypatch.setattr(plugin.shutil, "which", lambda name: "/usr/bin/" + name)
    try:
        for raw in ({"TELEMETRY_HW": "off"}, {"TELEMETRY_HW_S": "0"}):
            eng = _engine(tmp_path, **raw)
            plugin.install(eng)
            asyncio.run(eng.closers[0]())
            assert _FakeSampler.instances == []
            telemetry.reset()
    finally:
        telemetry.reset()


def test_writer_emits_hw_record_and_stops(tmp_path, monkeypatch):
    import time

    _FakeSampler.instances.clear()
    monkeypatch.setattr(plugin, "ThorHardwareSampler", _FakeSampler)
    monkeypatch.setattr(plugin.shutil, "which", lambda name: "/usr/bin/" + name)
    try:
        eng = _engine(tmp_path, TELEMETRY_HW_S="0.05")
        plugin.install(eng)
        got = []
        monkeypatch.setattr(eng.telemetry, "hw", lambda **f: got.append(f))
        deadline = time.time() + 1.0
        while not got and time.time() < deadline:
            time.sleep(0.02)
        asyncio.run(eng.closers[0]())
        assert got
        assert got[0] == hw_record(HwSample(ts_s=1.0, vin_power_w=12.0))
        assert not _writer_alive()
    finally:
        telemetry.reset()


def test_sampler_start_failure_does_not_break_install(tmp_path, monkeypatch):
    class _Boom(_FakeSampler):
        def start(self):
            raise RuntimeError("boom")

    _FakeSampler.instances.clear()
    monkeypatch.setattr(plugin, "ThorHardwareSampler", _Boom)
    monkeypatch.setattr(plugin.shutil, "which", lambda name: "/usr/bin/" + name)
    try:
        eng = _engine(tmp_path)
        plugin.install(eng)
        assert len(_Boom.instances) == 1 and _Boom.instances[0].stopped
        assert not _writer_alive()
        asyncio.run(eng.closers[0]())
    finally:
        telemetry.reset()


def test_non_finite_interval_starts_nothing(tmp_path, monkeypatch):
    _FakeSampler.instances.clear()
    monkeypatch.setattr(plugin, "ThorHardwareSampler", _FakeSampler)
    monkeypatch.setattr(plugin.shutil, "which", lambda name: "/usr/bin/" + name)
    try:
        for val in ("inf", "nan"):
            eng = _engine(tmp_path, TELEMETRY_HW_S=val)
            plugin.install(eng)
            asyncio.run(eng.closers[0]())
            assert _FakeSampler.instances == []
            telemetry.reset()
    finally:
        telemetry.reset()
