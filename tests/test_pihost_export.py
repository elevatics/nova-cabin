"""Export filters (`--day`, `--last`), the hw stream, and the Pi's part of the bundle."""
import io
import json
import time
import zipfile
from pathlib import Path

from cabin import cli
from cabin.pihost import export
from cabin.pihost.profile import PiProfile
from cabin.pihost.remote import Remote, Result
from cabin.telemetry.redact import clear_secrets


def _line(ts, msg="m"):
    return json.dumps({"ts": ts, "kind": "log", "msg": msg})


class ExportRemote(Remote):
    def __init__(self, *, date_rc=0, export_rc=0, copy_rc=0, zip_bytes=None, journal="Jan 01 pi nova: up\n"):
        super().__init__("pi.example")
        self.calls = []
        self.date_rc = date_rc
        self.export_rc = export_rc
        self.copy_rc = copy_rc
        self.zip_bytes = zip_bytes
        self.journal = journal

    def run(self, cmd, *, input=None, timeout=60):
        self.calls.append((cmd, timeout))
        if cmd.startswith("date"):
            return Result(self.date_rc, f"{time.time():.9f}\n" if not self.date_rc else "", "" if not self.date_rc else "ssh: no route")
        if "logs --export" in cmd:
            return Result(self.export_rc, "/home/pi/.nova/exports/pi-x.zip\n" if not self.export_rc else "", "" if not self.export_rc else "boom")
        if cmd.startswith("journalctl"):
            return Result(0, self.journal, "")
        return Result(0, "", "")

    def copy_from(self, remote_path_, local_path, timeout=120):
        self.calls.append((f"copy {remote_path_}", timeout))
        if self.copy_rc:
            return Result(self.copy_rc, "", "scp: connection lost")
        local_path.write_bytes(self.zip_bytes)
        return Result(0, "", "")


def _zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _profile():
    return PiProfile(ssh_target="pi.example", url="https://192.0.2.10:8770", cert_sha256="ab" * 32,
                     source="git", ref="main", python="3.12", paired_at=1.0)


def _data_env(tmp_path, monkeypatch):
    logs = tmp_path / "data" / "logs"
    logs.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("NOVA_CABIN_DATA", str(tmp_path / "data"))
    clear_secrets()
    return logs


def test_filter_day_and_last():
    today = time.mktime((2026, 1, 2, 12, 0, 0, 0, 0, -1))
    yesterday = time.mktime((2026, 1, 1, 23, 59, 0, 0, 0, -1))
    early = time.mktime((2026, 1, 2, 0, 1, 0, 0, 0, -1))
    lines = [_line(yesterday), _line(early), _line(today)]
    kept = cli.filter_records(lines, since_ts=None, day="2026-01-02", last=None)
    assert kept == lines[1:]
    assert cli.filter_records(lines, since_ts=None, day="2026-01-02", last=1) == [lines[2]]


def test_hw_stream_exported(tmp_path, monkeypatch):
    logs = _data_env(tmp_path, monkeypatch)
    (logs / "hw.jsonl").write_text(_line(time.time(), "cpu") + "\n")
    out, _ = cli.export_debug_bundle(tmp_path / "o.zip", env_file=tmp_path / ".env", run_doctor=False)
    assert "logs/hw.jsonl" in zipfile.ZipFile(out).namelist()


def test_explicit_model_home_routes_model_inventory(tmp_path, monkeypatch):
    model_home = tmp_path / "shared-models"
    monkeypatch.setenv("NOVA_MODEL_HOME", str(model_home))
    paths = cli._paths(tmp_path / ".env")
    assert paths["nova_models"] == model_home
    assert paths["driveos_models"] == model_home / "drive-os"


def test_clock_offset():
    off, rtt = export.clock_offset(100.0, 99.5, 100.2)
    assert abs(off - 0.6) < 1e-9 and abs(rtt - 0.2) < 1e-9


def test_journal_since_conversion():
    assert export.journal_since("30m") == "-30min"
    assert export.journal_since("2h") == "-2h"
    assert export.journal_since("7d") == "-7d"
    assert export.journal_since("90s") == "-90s"
    assert export.journal_since("1.5h") == "-5400s"


def test_pi_bundle_extracted_under_pi(tmp_path):
    zb = _zip({"logs/app.jsonl": _line(1.0) + "\n", "../evil.txt": "x", "/abs.txt": "x"})
    remote = ExportRemote(zip_bytes=zb)
    bundle = export.collect_pi_bundle(_profile(), remote, since=None, day=None, last=200,
                                      workdir=tmp_path, env_file=tmp_path / ".env")
    assert "pi/logs/app.jsonl" in bundle.files
    assert "pi/journal.txt" in bundle.files and "pi/check.json" in bundle.files
    assert not any(".." in n or n.startswith("/") for n in bundle.files)
    assert "pi/evil.txt" not in bundle.files and "pi//abs.txt" not in bundle.files
    cmds = [c for c, _ in remote.calls]
    export_cmd = next(c for c in cmds if "logs --export" in c)
    assert "--no-pi --no-doctor --last 200" in export_cmd
    assert "NOVA_CABIN_DATA=" not in export_cmd and "/.nova/nova-cabin/.venv/bin/nova" in export_cmd
    assert cmds.index(next(c for c in cmds if c.startswith("rm -f"))) > cmds.index(export_cmd)
    assert set(bundle.link) >= {"offset_s", "rtt_s", "ssh_target", "url", "cert_sha256", "paired_at"}
    timeouts = dict(remote.calls)
    assert timeouts[export_cmd] == 180 and timeouts["date +%s.%N"] == 10


def test_unreachable_pi_still_exports(tmp_path, monkeypatch):
    logs = _data_env(tmp_path, monkeypatch)
    (logs / "app.jsonl").write_text(_line(time.time()) + "\n")
    bundle = export.collect_pi_bundle(_profile(), ExportRemote(date_rc=255), since=None, day=None, last=None,
                                      workdir=tmp_path, env_file=tmp_path / ".env")
    assert list(bundle.files) == ["pi/UNREACHABLE.txt"] and bundle.link == {}
    out, _ = cli.export_debug_bundle(tmp_path / "o.zip", env_file=tmp_path / ".env", run_doctor=False,
                                     pi_bundle=bundle)
    names = zipfile.ZipFile(out).namelist()
    assert "pi/UNREACHABLE.txt" in names and "logs/app.jsonl" in names


def _collect(remote, **kw):
    args = dict(since=None, day=None, last=None, env_file=kw.pop("tmp") / ".env", workdir=kw.pop("tmp2"))
    args.update(kw)
    return export.collect_pi_bundle(_profile(), remote, **args)


def _assert_partial(bundle, marker="pi/EXPORT_FAILED.txt"):
    assert marker in bundle.files
    assert "pi/UNREACHABLE.txt" not in bundle.files
    assert "pi/journal.txt" in bundle.files and "pi/check.json" in bundle.files
    assert "offset_s" in bundle.link and "rtt_s" in bundle.link


def test_export_failure_keeps_journal_and_checks(tmp_path):
    bundle = _collect(ExportRemote(export_rc=2), tmp=tmp_path, tmp2=tmp_path)
    _assert_partial(bundle)
    assert b"rc 2" in bundle.files["pi/EXPORT_FAILED.txt"]


def test_export_command_removes_partial_zip(tmp_path):
    remote = ExportRemote(export_rc=2)
    _collect(remote, tmp=tmp_path, tmp2=tmp_path)
    export_cmd = next(c for c, _ in remote.calls if "logs --export" in c)
    assert 'rm -f "$p"' in export_cmd


def test_copy_failure_keeps_journal_and_removes_pi_zip(tmp_path):
    remote = ExportRemote(copy_rc=1)
    bundle = _collect(remote, tmp=tmp_path, tmp2=tmp_path)
    _assert_partial(bundle)
    assert any(c.startswith("rm -f") for c, _ in remote.calls)


def test_bad_zip_is_export_failed(tmp_path):
    bundle = _collect(ExportRemote(zip_bytes=b"not a zip"), since="2h", tmp=tmp_path, tmp2=tmp_path)
    _assert_partial(bundle)
    assert b"BadZipFile" in bundle.files["pi/EXPORT_FAILED.txt"]


def test_bad_duration_makes_no_remote_call(tmp_path):
    remote = ExportRemote()
    bundle = _collect(remote, since="soon", tmp=tmp_path, tmp2=tmp_path)
    assert remote.calls == [] and "pi/UNREACHABLE.txt" in bundle.files


def test_zip_member_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "MAX_MEMBER_BYTES", 10)
    monkeypatch.setattr(export, "MAX_TOTAL_BYTES", 16)
    zb = _zip({"big.txt": "x" * 11, "a.txt": "a" * 8, "b.txt": "b" * 8, "c.txt": "c" * 8})
    bundle = _collect(ExportRemote(zip_bytes=zb), tmp=tmp_path, tmp2=tmp_path)
    assert "pi/a.txt" in bundle.files and "pi/b.txt" in bundle.files
    assert "pi/big.txt" not in bundle.files and "pi/c.txt" not in bundle.files
    note = bundle.files["pi/TRUNCATED.txt"].decode()
    assert "big.txt" in note and "c.txt" in note


def _args(**kw):
    import argparse
    base = dict(no_pi=False, since=None, day=None, last=None, env=Path("/nonexistent/.env"))
    base.update(kw)
    return argparse.Namespace(**base)


def test_collect_pi_part_without_profile(tmp_path, monkeypatch, capsys):
    from cabin.pihost import profile as pi_profile
    monkeypatch.setattr(pi_profile, "load", lambda *a, **k: None)
    called = []
    monkeypatch.setattr(export, "collect_pi_bundle", lambda *a, **k: called.append(1))
    assert cli._collect_pi_part(_args()) is None
    assert not called
    assert capsys.readouterr().out == ""


def test_collect_pi_part_with_profile_lands_in_zip(tmp_path, monkeypatch):
    from cabin.pihost import profile as pi_profile
    _data_env(tmp_path, monkeypatch)
    monkeypatch.setattr(pi_profile, "load", lambda *a, **k: _profile())
    seen = {}

    def fake(prof, remote, **kw):
        seen.update(kw)
        return export.PiBundle(files={"pi/journal.txt": b"hello\n"}, link={})
    monkeypatch.setattr(export, "collect_pi_bundle", fake)
    rc = cli.main(["--env", str(tmp_path / ".env"), "logs", "--export", str(tmp_path / "o.zip"),
                   "--no-doctor", "--last", "3"])
    assert rc == 0 and seen["last"] == 3
    assert "pi/journal.txt" in zipfile.ZipFile(tmp_path / "o.zip").namelist()


def test_no_pi_flag_skips_collection(tmp_path, monkeypatch):
    from cabin.pihost import profile as pi_profile
    monkeypatch.setattr(pi_profile, "load", lambda *a, **k: _profile())
    called = []
    monkeypatch.setattr(export, "collect_pi_bundle", lambda *a, **k: called.append(1))
    assert cli._collect_pi_part(_args(no_pi=True)) is None
    assert not called


def test_hub_rescrubs_pi_text(tmp_path, monkeypatch):
    _data_env(tmp_path, monkeypatch)
    secret = "sk-or-v1-" + "a" * 40
    bundle = export.PiBundle(files={"pi/journal.txt": f"key {secret}\n".encode()}, link={"offset_s": 0.1})
    out, _ = cli.export_debug_bundle(tmp_path / "o.zip", env_file=tmp_path / ".env", run_doctor=False,
                                     pi_bundle=bundle)
    zf = zipfile.ZipFile(out)
    assert secret not in zf.read("pi/journal.txt").decode()
    assert json.loads(zf.read("diagnostics/link.json"))["offset_s"] == 0.1


def test_setup_export_contains_full_redacted_setup_log(tmp_path, monkeypatch):
    _data_env(tmp_path, monkeypatch)
    logs = cli._paths(tmp_path / ".env")["logs"]
    source = logs / "setup-20261222-120000.log"
    source.write_text("step 1 started\nfailed with sk-or-v1-" + "a" * 40 + "\nstep 2 done\n")
    out, _ = cli.export_debug_bundle(tmp_path / "setup.zip", env_file=tmp_path / ".env",
                                     run_doctor=False,
                                     thor_setup_files={"setup-20261222-120001.log": b"thor secret scrub\n"},
                                     include_setup=True)
    with zipfile.ZipFile(out) as zf:
        member = "logs/setup/" + source.name
        content = zf.read(member).decode()
        assert "thor/setup/setup-20261222-120001.log" in zf.namelist()
        thor_content = zf.read("thor/setup/setup-20261222-120001.log").decode()
    assert "step 1 started" in content and "step 2 done" in content
    assert "sk-or-v1-" not in content
    assert "thor secret scrub" in thor_content


def test_collect_thor_setup_part_uses_configured_alias_and_scrubs_on_export(tmp_path, monkeypatch):
    _data_env(tmp_path, monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("THOR_SSH_TARGET=thor-test\n")

    class FakeRemote:
        def __init__(self, target):
            assert target == "thor-test"

        def run(self, command, *, timeout=60):
            if command.startswith("printf %s"):
                return Result(0, "/home/test\n", "")
            return Result(0, "/home/test/.nova/logs/setup-20261222-120001.log\t17\n", "")

        def copy_from(self, remote_file, local_path, timeout=120):
            assert remote_file.endswith("/setup-20261222-120001.log")
            local_path.write_text("token sk-or-v1-" + "b" * 40 + "\n")
            return Result(0, "", "")

    monkeypatch.setattr("cabin.pihost.remote.Remote", FakeRemote)
    args = type("Args", (), {"setup": True, "env": env_file})()
    files = cli._collect_thor_setup_part(args)
    out, _ = cli.export_debug_bundle(tmp_path / "thor.zip", env_file=env_file,
                                     run_doctor=False, thor_setup_files=files, include_setup=True)
    with zipfile.ZipFile(out) as zf:
        assert "sk-or-v1-" not in zf.read("thor/setup/setup-20261222-120001.log").decode()


def test_day_and_since_conflict():
    assert cli.main(["logs", "--export", "--day", "2026-01-02", "--since", "2h"]) == 2


def test_default_window_is_24h_for_pi_and_journal(tmp_path):
    remote = ExportRemote(zip_bytes=_zip({"logs/app.jsonl": b"{}\n"}))
    _collect(remote, tmp=tmp_path, tmp2=tmp_path / "w")
    export_cmd = next(c for c, _ in remote.calls if "logs --export" in c)
    journal_cmd = next(c for c, _ in remote.calls if c.startswith("journalctl"))
    assert "--since 24h" in export_cmd and "--since -24h" in journal_cmd
