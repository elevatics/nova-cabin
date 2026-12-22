import json
from pathlib import Path

import httpx

from cabin.pihost import check, cli
from cabin.pihost.profile import PiProfile
from cabin.pihost.remote import Result

GOOD = {
    "os": {"pretty": "Debian", "arch": "aarch64", "model": "Pi 5"},
    "disk_free_gb": 20.0, "mem": {"total_mb": 8000, "avail_mb": 6000}, "temp_c": 50.0,
    "throttled": 0, "psu_max_ma": 5000, "usb_max_current_enable": None, "ext5v_v": 5.1,
    "linger": True, "gpsd_active": True,
    "devices": {"c920e": True, "gps": True, "f455": False},
    "installs": [{"path": "/home/u/.nova/nova-cabin", "commit": "abc1234", "venv_python": "3.12.3"}],
    "service": {"active": True, "enabled": True, "restarts": 0, "since": "x"},
    "port_8770": {"pid": 5, "cmdline": "python", "ours": True},
    "net": {"eth_up": True, "eth_speed_mbps": 1000, "wifi": None},
    "addresses": {"lan": ["192.0.2.10"], "tailscale_ip": "100.64.0.10"},
    "state": {"source": "git", "commit": "abc1234"},
}


def find(checks, name):
    return next(c for c in checks if c.name == name)


def test_check_facts_power():
    assert find(check.check_facts({**GOOD, "throttled": 0x1}), "power").status == "fail"
    assert find(check.check_facts({**GOOD, "throttled": 0x50000}), "power").status == "warn"
    assert find(check.check_facts({**GOOD, "psu_max_ma": 3000}), "power").status == "warn"
    assert find(check.check_facts(GOOD), "power").status == "ok"


def test_check_facts_power_forced_current():
    forced = {**GOOD, "psu_max_ma": 3000, "usb_max_current_enable": True}
    c = find(check.check_facts(forced), "power")
    assert c.status == "ok" and "forced on; supply reports 3000 mA" in c.detail and "5.10" in c.detail
    seen = {**forced, "throttled": 0x10000}
    assert find(check.check_facts(seen), "power").status == "warn"


def test_check_facts_disk_thresholds():
    assert find(check.check_facts({**GOOD, "disk_free_gb": 1.5}), "disk").status == "warn"
    assert find(check.check_facts({**GOOD, "disk_free_gb": 0.3}), "disk").status == "fail"
    assert find(check.check_facts(GOOD), "disk").status == "ok"


def test_check_facts_missing_devices():
    facts = {**GOOD, "devices": {"c920e": False, "gps": False, "f455": False}}
    cam = find(check.check_facts(facts), "camera")
    assert cam.status == "fail" and "plug the C920e into a blue USB 3 port" in cam.fix


def test_check_facts_linger_off():
    c = find(check.check_facts({**GOOD, "linger": False}), "linger")
    assert c.status == "warn" and "nova pi setup" in c.fix


def _profile():
    return PiProfile(ssh_target="pi.example", url="https://192.0.2.10:8770", cert_sha256="AA:BB",
                     addresses={"tailscale_ip": "100.64.0.10"})


SECRET = "s" * 48


def _client(seen, frame=5000, gps_ok=True):
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.path, req.headers.get("authorization")))
        if req.url.path == "/api/camera/frame":
            return httpx.Response(200, content=b"x" * frame)
        if req.url.path == "/api/gps":
            return httpx.Response(200, json={"fix_ok": gps_ok, "satellites": 7})
        return httpx.Response(200, json={"ok": True})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_check_live_fingerprint_mismatch_fails(tmp_path):
    seen = []
    out = check.check_live(_profile(), secret=SECRET, bundle=tmp_path / "b.crt", client=_client(seen),
                           fetch_cert=lambda h, p: ("pem", "CC:DD"))
    assert find(out, "certificate").status == "fail"
    assert not seen


def test_check_live_frame_not_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen: list = []
    out = check.check_live(_profile(), secret=SECRET, bundle=tmp_path / "b.crt", client=_client(seen),
                           fetch_cert=lambda h, p: ("pem", "aa:bb"))
    assert find(out, "certificate").status == "ok"
    assert "5.0 KB" in find(out, "camera frame").detail
    assert not any(p for p in tmp_path.iterdir())
    auth = dict(seen)
    assert auth["/healthz"] is None
    for path in ("/api/peripherals/status", "/api/gps", "/api/camera/frame", "/api/faceid/status"):
        assert auth[path].startswith("Bearer ")


def test_check_link():
    class R:
        def run(self, cmd, **kw):
            assert cmd == "head -c 33554432 /dev/zero"
            return Result(0, "", "")
    out = check.check_link(_profile(), R(), ping=lambda h: 3.0, tcp=lambda h, p: True)
    assert find(out, "round trip").status == "ok" and "MB/s" in find(out, "ssh throughput").detail
    assert find(out, "tailscale port").status == "ok"
    out = check.check_link(_profile(), R(), ping=lambda h: None, tcp=lambda h, p: False)
    assert find(out, "round trip").status == "fail" and find(out, "tailscale port").status == "warn"


def test_render_groups_sections():
    checks = [check.Check("Pi", "disk", "ok", "20 GB"), check.Check("Service", "active", "fail", "down", "run x"),
              check.Check("Pi", "power", "warn", "low")]
    text = check.render(checks)
    assert text.index("Pi\n") < text.index("Service\n")
    assert text.count("Pi\n") == 1 and "fix: run x" in text
    assert check.exit_code(checks) == 1 and check.exit_code(checks[:1]) == 0
    assert json.loads(check.to_json(checks))[0]["name"] == "disk"


def test_cli_no_profile_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert cli.main(["status"], env_file=tmp_path / ".env") == 2
    assert "No Pi paired yet. Run: nova pi setup <ssh-target>" in capsys.readouterr().out
    assert cli.main(["update"], env_file=tmp_path / ".env") == 2


def test_cli_logs_and_service(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    calls = []

    class FakeRemote:
        def __init__(self, target):
            calls.append(target)

        def interactive(self, cmd):
            calls.append(cmd)
            return 0

        def run(self, cmd, **kw):
            calls.append(cmd)
            return Result(0, "", "")
    monkeypatch.setattr(cli, "Remote", FakeRemote)
    assert cli.main(["--pi", "pi.example", "logs", "-f", "-n", "20"], env_file=tmp_path / ".env") == 0
    assert calls[1] == "journalctl --user-unit nova-peripheral -n 20 --no-pager -f"
    assert cli.main(["--pi", "pi.example", "restart"], env_file=tmp_path / ".env") == 0
    assert calls[-1] == "systemctl --user restart nova-peripheral"


def test_nova_pi_dispatch(monkeypatch):
    import cabin.cli
    import cabin.pihost.cli as pcli
    got = {}
    monkeypatch.setattr(pcli, "main", lambda argv, *, env_file: got.update(argv=argv, env=env_file) or 0)
    assert cabin.cli.main(["pi", "status"]) == 0
    assert got["argv"] == ["status"] and isinstance(got["env"], Path)


def test_check_live_short_secret_fails_without_leaking(tmp_path):
    secret = "short-secret"
    out = check.check_live(_profile(), secret=secret, bundle=tmp_path / "b.crt", client=_client([]),
                           fetch_cert=lambda h, p: ("pem", "aa:bb"))
    tok = find(out, "token")
    assert tok.status == "fail" and "unusable" in tok.detail and secret not in tok.detail
    assert [c.name for c in out] == ["certificate", "token"]


def test_check_live_missing_bundle_fails(tmp_path):
    out = check.check_live(_profile(), secret=SECRET, bundle=tmp_path / "missing.crt",
                           fetch_cert=lambda h, p: ("pem", "aa:bb"))
    c = find(out, "trust bundle")
    assert c.status == "fail" and "missing or unreadable" in c.detail and "nova pi setup" in c.fix
    assert [x.name for x in out] == ["certificate", "trust bundle"]


def test_check_service_state_unknown_warns():
    c = find(check.check_facts({**GOOD, "service": {"active": None}}), "active")
    assert c.status == "warn" and "unknown" in c.detail


def test_uptime_format():
    assert cli._uptime("Sun 2026-12-13 10:00:00 UTC", now=__import__("time").mktime((2026, 12, 13, 13, 12, 0, 0, 0, -1))) == "3h12m"
    assert cli._uptime("garbage") == "garbage"


class FakeRemote:
    def __init__(self, target="pi.example"):
        self.target = target
        self.cmds = []

    def run(self, cmd, **kw):
        self.cmds.append(cmd)
        return Result(0, "ActiveState=active\nSubState=running\nActiveEnterTimestamp=garbage\nNRestarts=2\n", "")

    def read_file(self, path):
        self.cmds.append("read " + path)
        return json.dumps({"commit": "abc1234"})


def _stored(tmp_path, monkeypatch, **kw):
    from cabin.pihost import profile as profiles
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    profiles.save(PiProfile(ssh_target="stored.example", url="https://192.0.2.10:8770", **kw))


def test_status_output_and_pi_override(tmp_path, monkeypatch, capsys):
    _stored(tmp_path, monkeypatch, python="3.12")
    made = []
    monkeypatch.setattr(cli, "Remote", lambda t: made.append(t) or FakeRemote(t))
    cli.main(["--pi", "other.example", "status"], env_file=tmp_path / ".env")
    out = capsys.readouterr().out
    assert made == ["other.example"]
    for want in ("active (running)", "abc1234", "restarts  2", "healthz"):
        assert want in out
    assert "https://192.0.2.10:8770" not in out and "stored.example" not in out


def test_update_uses_profile(tmp_path, monkeypatch):
    _stored(tmp_path, monkeypatch, source="local", ref="deadbee", home="~/.nova")
    import cabin.pihost.setup as setup
    got = []
    monkeypatch.setattr(setup, "run_setup", lambda opts, **kw: got.append(opts) or 0)
    assert cli.main(["update"], env_file=tmp_path / ".env") == 0
    o = got[0]
    assert (o.target, o.source) == ("stored.example", "local")
    git = cli.main(["--pi", "stored.example", "update"], env_file=tmp_path / ".env")
    assert git == 0 and got[1].target == "stored.example"


def test_update_refuses_other_pi(tmp_path, monkeypatch, capsys):
    _stored(tmp_path, monkeypatch)
    assert cli.main(["--pi", "other.example", "update"], env_file=tmp_path / ".env") == 2
    out = capsys.readouterr().out
    assert "update works on the paired Pi (stored.example); to pair another Pi run: nova pi setup other.example" in out


def test_update_with_empty_ref_passes_none(tmp_path, monkeypatch):
    _stored(tmp_path, monkeypatch, source="git", ref="")
    import cabin.pihost.setup as setup
    got = []
    monkeypatch.setattr(setup, "run_setup", lambda opts, **kw: got.append(opts) or 0)
    assert cli.main(["update"], env_file=tmp_path / ".env") == 0
    assert got[0].ref is None


def test_setup_refuses_other_home(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert cli.main(["setup", "pi.example", "--home", "/srv/nova"], env_file=tmp_path / ".env") == 2
    assert "only ~/.nova is supported for now" in capsys.readouterr().out


def test_setup_checks_skip_frame_request(tmp_path):
    seen = []
    out = check.check_live(_profile(), secret=SECRET, bundle=tmp_path / "b.crt",
                           client=_client(seen), capture_frame=False,
                           fetch_cert=lambda h, p: ("pem", "aa:bb"))
    assert find(out, "certificate").status == "ok"
    assert seen and "/api/camera/frame" not in dict(seen)
