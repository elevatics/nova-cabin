import os
import stat

import pytest

from cabin.pihost import envfile, profile, render


def mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def test_profile_roundtrip_and_mode(tmp_path):
    path = tmp_path / "sub" / "pi.json"
    p = profile.PiProfile(ssh_target="pi.example", addresses={"lan": ["192.0.2.10"]}, port=8771)
    assert profile.save(p, path) == path
    assert mode(path) == 0o600
    assert profile.load(path) == p


def test_profile_load_tolerant(tmp_path):
    assert profile.load(tmp_path / "none.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert profile.load(bad) is None
    ok = tmp_path / "ok.json"
    ok.write_text('{"ssh_target": "pi.example", "extra": 1}')
    assert profile.load(ok) == profile.PiProfile(ssh_target="pi.example")


def test_profile_default_path_uses_xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert profile.default_path() == tmp_path / "nova-cabin" / "pi.json"


def test_upsert_replaces_appends_and_backs_up(tmp_path):
    f = tmp_path / ".env"
    f.write_text("A=1  # keep\n# B=old\nC=3\n")
    f.chmod(0o600)
    assert envfile.upsert(f, {"A": "2", "B": "x"}, now=lambda: 0) == ["A", "B"]
    assert f.read_text() == "A=2  # keep\n# B=old\nC=3\nB=x\n"
    baks = list(tmp_path.glob(".env.bak-*"))
    assert len(baks) == 1
    assert baks[0].read_text() == "A=1  # keep\n# B=old\nC=3\n"
    assert mode(f) == 0o600 and mode(baks[0]) == 0o600


def test_upsert_noop_writes_nothing(tmp_path):
    f = tmp_path / ".env"
    assert envfile.upsert(f, {"A": "1"}) == ["A"]
    assert mode(f) == 0o600
    assert envfile.upsert(f, {"A": "1"}) == []
    assert list(tmp_path.glob(".env.bak-*")) == []


def test_upsert_backup_name_collision_and_missing_newline(tmp_path):
    f = tmp_path / ".env"
    f.write_text("A=1")
    envfile.upsert(f, {"A": "2"}, now=lambda: 0)
    envfile.upsert(f, {"A": "3"}, now=lambda: 0)
    assert len(list(tmp_path.glob(".env.bak-*"))) == 2
    assert f.read_text() == "A=3\n"


def test_upsert_rejects_newline(tmp_path):
    with pytest.raises(ValueError):
        envfile.upsert(tmp_path / ".env", {"A": "x\ny"})


def test_daemon_env_has_all_keys_no_inline_comments():
    text = render.daemon_env(home_abs="/home/u/.nova", secret="s3cret", cert="/c.crt", key="/c.key")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    kv = dict(ln.split("=", 1) for ln in lines)
    assert set(kv) == {"NOVA_CABIN_DATA", "PERIPHERAL_HOST", "PERIPHERAL_PORT", "PERIPHERAL_TLS_CERT",
                       "PERIPHERAL_TLS_KEY", "PERIPHERAL_AUDIO", "SESSION_TOKEN_SECRET", "TELEMETRY",
                       "TELEMETRY_MAX_MB", "TELEMETRY_SQLITE", "PI_HW_SAMPLE_S"}
    assert kv["PERIPHERAL_HOST"] == "0.0.0.0"
    assert kv["PERIPHERAL_AUDIO"] == "off"
    assert kv["TELEMETRY_SQLITE"] == "off"
    assert kv["PI_HW_SAMPLE_S"] == "1" and kv["PERIPHERAL_PORT"] == "8770"
    assert text.startswith("# Written by nova pi setup.\n")
    assert not any(" #" in ln for ln in text.splitlines())


def test_daemon_env_rejects_newline():
    with pytest.raises(ValueError):
        render.daemon_env(home_abs="/h", secret="a\nb", cert="c", key="k")


def test_unit_text():
    base = render.unit_text(f455_lib=None)
    assert ("ExecStart=%h/.nova/nova-cabin/.venv/bin/nova --env %h/.nova/config/daemon.env "
            "peripheral-daemon --no-audio") in base
    assert "Restart=on-failure" in base and "WantedBy=default.target" in base
    assert "DRIVEOS_F455_LIB" not in base
    assert "Environment=DRIVEOS_F455_LIB=/opt/sdk/lib\n" in render.unit_text(f455_lib="/opt/sdk/lib")


def test_cert_sans():
    assert render.cert_sans(lan=["192.0.2.10"], hostname="pi", ts_ip="100.64.0.10",
                            ts_name="pi.tail.example") == [
        "IP:192.0.2.10", "IP:100.64.0.10", "DNS:pi.local", "DNS:pi.tail.example"]
    assert render.cert_sans(lan=["192.0.2.10", "192.0.2.10"], hostname="pi", ts_ip=None, ts_name=None) == [
        "IP:192.0.2.10", "DNS:pi.local"]


def test_cert_script():
    s = render.cert_script(sans=["IP:192.0.2.10", "DNS:pi.local"], crt="/c/p.crt", key="/c/p.key")
    assert "umask 077" in s
    assert "ec_paramgen_curve:prime256v1" in s and "-days 825" in s and "-subj /CN=nova-pi" in s
    assert "subjectAltName=IP:192.0.2.10,DNS:pi.local" in s
    assert "-keyout /c/p.key -out /c/p.crt" in s
    assert "chmod 600 /c/p.key" in s and "chmod 644 /c/p.crt" in s


def test_root_script_quotes_and_skips_empty():
    s = render.root_script(user="u", apt=[], linger=True, groups=[])
    assert "apt-get" not in s and "loginctl enable-linger u" in s and "usermod" not in s
    s = render.root_script(user="a b", apt=["gpsd", "git"], linger=False, groups=["video", "dialout"])
    assert s.startswith("set -euo pipefail\n")
    assert "DEBIAN_FRONTEND=noninteractive apt-get install -y gpsd git" in s
    assert "usermod -aG video 'a b'" in s and "usermod -aG dialout 'a b'" in s
    assert "enable-linger" not in s


def test_unit_has_start_limits():
    text = render.unit_text(f455_lib=None)
    assert "StartLimitIntervalSec=60\n" in text and "StartLimitBurst=5\n" in text
    assert text.index("StartLimitBurst") < text.index("[Service]")
