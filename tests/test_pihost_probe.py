import ast
import json
from pathlib import Path

from cabin.pihost import probe

WIRELESS = (
    "Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE\n"
    " face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22\n"
    " wlan0: 0000   70.  -52.  -256        0      0      0      0      0        0\n"
)

SS = ('LISTEN 0 2048 0.0.0.0:8770 0.0.0.0:* '
      'users:(("python",pid=1234,fd=6))\n')

SANS = (
    "X509v3 extensions:\n"
    "    X509v3 Subject Alternative Name: \n"
    "        IP Address:192.0.2.10, DNS:pi.local\n"
)


def test_decode_throttled():
    d = probe.decode_throttled(0x50005)
    assert d["under_voltage_now"] and d["throttled_now"]
    assert d["under_voltage_seen"] and d["throttled_seen"]
    assert not d["soft_temp_now"]
    assert not d["freq_capped_now"]


def test_parse_throttled():
    assert probe.parse_throttled("throttled=0x50005\n") == 0x50005
    assert probe.parse_throttled("nonsense") is None


def test_py_tag_from_so():
    assert probe.py_tag_from_so("rsid_py.cpython-313-aarch64-linux-gnu.so") == "3.13"
    assert probe.py_tag_from_so("rsid_py.so") is None


def test_parse_proc_wireless():
    w = probe.parse_proc_wireless(WIRELESS)
    assert w == {"iface": "wlan0", "link": 70.0, "signal_dbm": -52.0}
    assert probe.parse_proc_wireless("header\nheader\n") is None


def test_parse_iw_link():
    text = "Connected to aa:bb\n\ttx bitrate: 433.3 MBit/s VHT-MCS 9\n"
    assert probe.parse_iw_link(text) == 433.3
    assert probe.parse_iw_link("Not connected.") is None


def test_parse_ss_pid():
    assert probe.parse_ss_pid(SS) == 1234
    assert probe.parse_ss_pid("") is None


def test_parse_sans():
    assert probe.parse_sans(SANS) == ["IP:192.0.2.10", "DNS:pi.local"]


def test_psu_max_ma():
    assert probe.psu_max_ma(b"\x00\x00\x13\x88") == 5000
    assert probe.psu_max_ma(b"\x00") is None


def _touch(p: Path, text: str = "") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _fake_run(cmd):
    table = {
        ("vcgencmd", "get_throttled"): "throttled=0x0\n",
        ("vcgencmd", "pmic_read_adc"): "     EXT5V_V volt(24)=5.06922000V\n",
        ("loginctl", "show-user"): "Linger=no\n",
        ("tailscale", "ip"): "100.64.0.10\n",
        ("hostname", "-I"): "192.0.2.10 100.64.0.10\n",
    }
    for k, v in table.items():
        if tuple(cmd[:len(k)]) == k:
            return v
    return None


def test_collect_on_fixture_tree(tmp_path):
    root = tmp_path / "root"
    home = tmp_path / "home"
    _touch(root / "proc/net/wireless", WIRELESS)
    _touch(root / "sys/class/thermal/thermal_zone0/temp", "48500")
    for n in ("v4l", "serial"):
        (root / "dev" / n / "by-id").mkdir(parents=True)
    _touch(root / "dev/v4l/by-id/usb-046d_Logi_Webcam_C920e_X-video-index0")
    _touch(root / "dev/v4l/by-id/usb-Intel_Intel_F450_X-video-index0")
    _touch(root / "dev/serial/by-id/usb-1a86_USB_Serial-if00-port0")
    _touch(home / "repos/RealSenseID/build-device/lib/"
           "rsid_py.cpython-313-aarch64-linux-gnu.so")
    _touch(home / "dev/nova-cabin/pyproject.toml", 'name = "nova-cabin"\n')
    _touch(home / "dev/nova-cabin/.venv/pyvenv.cfg", "version = 3.13.5\n")
    _touch(home / "nova-cabin/pyproject.toml", 'name = "nova-cabin"\n')
    _touch(home / "nova-cabin/.venv/pyvenv.cfg",
           "home = /usr/bin\nuv = 0.13.12\nversion_info = 3.13\n")
    pw = root / "proc/device-tree/chosen/power"
    pw.mkdir(parents=True)
    (pw / "usb_max_current_enable").write_bytes(b"\x00\x00\x00\x01")

    r = probe.collect(root=root, home=home, run=_fake_run, env={})
    json.dumps(r)
    assert r["devices"]["c920e"] and r["devices"]["gps"] and r["devices"]["f455"]
    assert r["rsid"]["py"] == "3.13"
    assert r["linger"] is False
    assert r["throttled"] == 0
    assert r["addresses"]["lan"] == ["192.0.2.10"]
    assert r["addresses"]["tailscale_ip"] == "100.64.0.10"
    assert r["temp_c"] == 48.5
    assert r["net"]["wifi"]["iface"] == "wlan0"
    paths = [i["path"] for i in r["installs"]]
    assert str(home / "dev/nova-cabin") in paths
    by_path = {i["path"]: i["venv_python"] for i in r["installs"]}
    assert by_path[str(home / "dev/nova-cabin")] == "3.13.5"
    assert by_path[str(home / "nova-cabin")] == "3.13"
    assert r["usb_max_current_enable"] is True
    assert r["ext5v_v"] == 5.06922
    assert r["port_8770"] is None
    assert r["state"] is None


def test_collect_survives_empty_root(tmp_path):
    r = probe.collect(root=tmp_path, home=tmp_path, run=lambda c: None, env={})
    assert isinstance(r, dict)
    assert r["devices"]["c920e"] is False
    assert r["installs"] == []
    assert r["rsid"] is None
    assert r["cert"]["exists"] is False


def test_probe_is_stdlib_only():
    src = Path(probe.__file__).read_text()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mods.add((node.module or "").split(".")[0])
    import sys
    assert mods <= set(sys.stdlib_module_names)


def test_parse_ext5v():
    assert probe.parse_ext5v("     EXT5V_V volt(24)=5.06922000V\n") == 5.06922
    assert probe.parse_ext5v("") is None


def test_bad_tailscale_json_keeps_lan(tmp_path):
    def run(cmd):
        if cmd[:2] == ["tailscale", "status"]:
            return "not json"
        return _fake_run(cmd)
    r = probe.collect(root=tmp_path, home=tmp_path, run=run, env={})
    assert r["addresses"]["lan"] == ["192.0.2.10"]
    assert r["addresses"]["tailscale_name"] is None


def test_port_holder_redacts_secrets(tmp_path):
    (tmp_path / "proc/42").mkdir(parents=True)
    (tmp_path / "proc/42/cmdline").write_bytes(
        b"python\x00--tls-key\x00/p\x00--token\x00abc\x00--api-secret=zzz\x00--port\x008770\x00")
    run = lambda c: SS.replace("1234", "42") if c[0] == "ss" else None  # noqa: E731
    r = probe.collect(root=tmp_path, home=tmp_path, run=run, env={})
    cmd = r["port_8770"]["cmdline"]
    assert "abc" not in cmd and "/p" not in cmd and "zzz" not in cmd
    assert "--port 8770" in cmd
    assert len(cmd) <= 300


def test_gpsd_active_via_socket():
    assert probe.gpsd_active(lambda c: "active" if c[-1] == "gpsd.socket" else "inactive")
    assert probe.gpsd_active(lambda c: "active" if c[-1] == "gpsd" else None)
    assert not probe.gpsd_active(lambda c: None)
