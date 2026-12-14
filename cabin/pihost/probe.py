"""Read-only fact probe for the Pi; piped into `python3 -` over ssh.

Standard library only: it runs on the Pi's system Python before any
environment exists. Prints one line of JSON and exits 0 even when facts
are missing.
"""
from __future__ import annotations

import getpass
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

PORT = 8770
SERVICE = "nova-peripheral"
INSTALL_CANDIDATES = (".nova/nova-cabin", "dev/nova-cabin", "nova-cabin", "repos/nova-cabin")
PACKAGES = ("gpsd", "gpsd-clients", "git", "curl", "openssl", "rsync", "cmake", "build-essential")
TOOLS = ("uv", "git", "rsync", "openssl", "curl", "iw", "cmake")

_THROTTLE_BITS = {
    "under_voltage_now": 0x1,
    "freq_capped_now": 0x2,
    "throttled_now": 0x4,
    "soft_temp_now": 0x8,
    "under_voltage_seen": 0x10000,
    "freq_capped_seen": 0x20000,
    "throttled_seen": 0x40000,
    "soft_temp_seen": 0x80000,
}
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _run(cmd: list[str]) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def gpsd_active(run) -> bool:
    return any((run(["systemctl", "is-active", unit]) or "").strip() == "active"
               for unit in ("gpsd", "gpsd.socket"))


def parse_throttled(raw: str) -> int | None:
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", raw or "")
    return int(m.group(1), 16) if m else None


def decode_throttled(bits: int) -> dict[str, bool]:
    return {name: bool(bits & mask) for name, mask in _THROTTLE_BITS.items()}


def py_tag_from_so(name: str) -> str | None:
    m = re.search(r"\.cpython-(\d)(\d+)-", name)
    return f"{m.group(1)}.{m.group(2)}" if m else None


def parse_proc_wireless(text: str) -> dict | None:
    for line in (text or "").splitlines():
        if ":" not in line or "|" in line:
            continue
        iface, _, rest = line.partition(":")
        fields = rest.split()
        if len(fields) < 3:
            continue
        try:
            return {
                "iface": iface.strip(),
                "link": float(fields[1].rstrip(".")),
                "signal_dbm": float(fields[2].rstrip(".")),
            }
        except ValueError:
            continue
    return None


def parse_iw_link(text: str) -> float | None:
    m = re.search(r"tx bitrate:\s*([\d.]+)\s*MBit/s", text or "")
    return float(m.group(1)) if m else None


def parse_ss_pid(text: str) -> int | None:
    m = re.search(r"pid=(\d+)", text or "")
    return int(m.group(1)) if m else None


def parse_sans(text: str) -> list[str]:
    out: list[str] = []
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if "Subject Alternative Name" not in line:
            continue
        same_line = line.split("Name:", 1)[1]
        for chunk in [same_line] + lines[i + 1:]:
            for item in chunk.split(","):
                item = item.strip()
                if item.startswith("IP Address:"):
                    out.append("IP:" + item.split(":", 1)[1].strip())
                elif item.startswith("DNS:"):
                    out.append(item)
        break
    return out


def psu_max_ma(raw: bytes) -> int | None:
    return int.from_bytes(raw, "big") if len(raw) == 4 else None


def _safe(fn: Callable[[], object]):
    try:
        return fn()
    except Exception:
        return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return None


def _listdir(path: Path) -> list[str]:
    try:
        return sorted(p.name for p in path.iterdir())
    except OSError:
        return []


def _kv(text: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        k, sep, v = line.partition("=")
        if sep:
            out[k.strip()] = v.strip().strip('"')
    return out


def _os_info(root: Path) -> dict:
    model = _read(root / "proc/device-tree/model")
    return {
        "pretty": _kv(_read(root / "etc/os-release")).get("PRETTY_NAME"),
        "arch": platform.machine() or None,
        "kernel": platform.release() or None,
        "model": model.strip("\x00\n ") if model else None,
    }


def _tools(run, home: Path, env: Mapping[str, str]) -> dict:
    path = f"{home}/.local/bin:{env.get('PATH', os.defpath)}"
    found = {t: shutil.which(t, path=path) for t in TOOLS}
    uv = found["uv"]
    ver = run([uv, "--version"]) if uv else None
    out: dict = dict(found)
    out["uv_version"] = ver.split()[1] if ver and len(ver.split()) > 1 else None
    return out


def _mem(root: Path) -> dict:
    info: dict[str, int] = {}
    for line in (_read(root / "proc/meminfo") or "").splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s+kB", line)
        if m:
            info[m.group(1)] = int(m.group(2))
    return {
        "total_mb": info["MemTotal"] // 1024 if "MemTotal" in info else None,
        "avail_mb": info["MemAvailable"] // 1024 if "MemAvailable" in info else None,
    }


def _temp(root: Path) -> float | None:
    raw = _read(root / "sys/class/thermal/thermal_zone0/temp")
    return int(raw.strip()) / 1000.0 if raw and raw.strip() else None


def _addresses(run) -> dict:
    lan: list[str] = []
    for tok in (run(["hostname", "-I"]) or "").split():
        try:
            ip = ipaddress.ip_address(tok)
        except ValueError:
            continue
        if ip.version == 4 and not ip.is_loopback and ip not in _CGNAT:
            lan.append(tok)
    ts_ip = (run(["tailscale", "ip", "-4"]) or "").split()
    name = None
    status = run(["tailscale", "status", "--json"])
    if status:
        try:
            dns = (json.loads(status).get("Self") or {}).get("DNSName")
            name = dns.rstrip(".") if dns else None
        except (ValueError, AttributeError):
            name = None
    return {"lan": lan, "tailscale_ip": ts_ip[0] if ts_ip else None, "tailscale_name": name}


def _net(root: Path, run) -> dict:
    wifi = parse_proc_wireless(_read(root / "proc/net/wireless") or "")
    if wifi:
        iface = wifi["iface"]
        wifi["bitrate_mbps"] = _safe(lambda: parse_iw_link(run(["iw", "dev", iface, "link"]) or ""))
        ps = run(["iw", "dev", iface, "get", "power_save"]) or ""
        m = re.search(r"Power save:\s*(on|off)", ps)
        wifi["power_save"] = m.group(1) if m else None
    speed = _read(root / "sys/class/net/eth0/speed")
    state = _read(root / "sys/class/net/eth0/operstate")
    try:
        eth_speed = int(speed.strip()) if speed else None
    except ValueError:
        eth_speed = None
    if eth_speed is not None and eth_speed < 0:
        eth_speed = None
    return {
        "wifi": wifi,
        "eth_speed_mbps": eth_speed,
        "eth_up": state.strip() == "up" if state else None,
    }


def _devices(root: Path) -> dict:
    v4l = _listdir(root / "dev/v4l/by-id")
    serial = _listdir(root / "dev/serial/by-id")
    return {
        "v4l": v4l,
        "serial": serial,
        "c920e": any("C920" in n for n in v4l),
        "gps": any(k in n for n in serial for k in ("1a86", "u-blox", "GPS")),
        "f455": any("Intel_F45" in n for n in v4l + serial),
    }


def _installs(home: Path, run) -> list[dict]:
    out = []
    for rel in INSTALL_CANDIDATES:
        d = home / rel
        pyproject = _read(d / "pyproject.toml")
        if pyproject is None or 'name = "nova-cabin"' not in pyproject:
            continue
        commit = run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"])
        cfg = _kv((_read(d / ".venv/pyvenv.cfg") or "").replace(" = ", "="))
        out.append({
            "path": str(d),
            "commit": commit.strip() if commit else None,
            "venv_python": cfg.get("version") or cfg.get("version_info"),
        })
    return out


_SECRET_WORDS = ("token", "secret", "password", "key")


def _redact_argv(argv: list[str]) -> str:
    out: list[str] = []
    hide_next = False
    for arg in argv:
        if hide_next:
            out.append("***")
            hide_next = False
            continue
        secret = any(w in arg.lower() for w in _SECRET_WORDS)
        if secret and "=" in arg:
            out.append(arg.split("=", 1)[0] + "=***")
        elif secret and arg.startswith("-"):
            out.append(arg)
            hide_next = True
        else:
            out.append(arg)
    return " ".join(out)[:300]


def _port_holder(root: Path, run) -> dict | None:
    pid = parse_ss_pid(run(["ss", "-ltnpH", f"sport = :{PORT}"]) or "")
    if pid is None:
        return None
    raw = _read(root / "proc" / str(pid) / "cmdline") or ""
    argv = [a for a in raw.split("\x00") if a]
    return {
        "pid": pid,
        "cmdline": _redact_argv(argv) or None,
        "ours": ".nova/nova-cabin" in " ".join(argv),
    }


def _rsid(home: Path, env: Mapping[str, str]) -> dict | None:
    dirs: list[Path] = []
    if env.get("DRIVEOS_F455_LIB"):
        dirs.append(Path(env["DRIVEOS_F455_LIB"]))
    dirs.append(home / "repos/RealSenseID/build-device/lib")
    dirs += sorted((home / ".nova/nova-cabin/.venv/lib").glob("python3*/site-packages"))
    for d in dirs:
        for so in sorted(d.glob("rsid_py*.so")):
            return {"dir": str(d), "py": py_tag_from_so(so.name)}
    return None


def _cert(home: Path, run) -> dict:
    crt = home / ".nova/config/certs/peripheral.crt"
    if not crt.is_file():
        return {"exists": False, "sans": []}
    sans = run(["openssl", "x509", "-in", str(crt), "-noout", "-ext", "subjectAltName"])
    return {"exists": True, "sans": parse_sans(sans or "")}


def _service(run) -> dict:
    kv = _kv(run(["systemctl", "--user", "show", SERVICE, "-p",
                  "ActiveState,UnitFileState,NRestarts,ActiveEnterTimestamp"]))
    if not kv:
        return {"active": None, "enabled": None, "restarts": None, "since": None}
    return {
        "active": kv.get("ActiveState") == "active",
        "enabled": kv.get("UnitFileState") == "enabled",
        "restarts": int(kv["NRestarts"]) if kv.get("NRestarts", "").isdigit() else None,
        "since": kv.get("ActiveEnterTimestamp") or None,
    }


def _linger(run, user: str | None) -> bool | None:
    kv = _kv(run(["loginctl", "show-user", str(user), "-p", "Linger"]))
    return kv["Linger"] == "yes" if "Linger" in kv else None


def _groups() -> list[str]:
    import grp
    names = []
    for gid in os.getgroups():
        try:
            names.append(grp.getgrgid(gid).gr_name)
        except KeyError:
            names.append(str(gid))
    return sorted(names)


def parse_ext5v(text: str) -> float | None:
    m = re.search(r"EXT5V_V\b[^=]*=\s*([\d.]+)V", text or "")
    return float(m.group(1)) if m else None


def _usb_max_current(root: Path) -> bool | None:
    try:
        raw = (root / "proc/device-tree/chosen/power/usb_max_current_enable").read_bytes()
    except OSError:
        return None
    return int.from_bytes(raw, "big") != 0 if len(raw) == 4 else None


def _psu(root: Path) -> int | None:
    try:
        raw = (root / "proc/device-tree/chosen/power/max_current").read_bytes()
    except OSError:
        return None
    return psu_max_ma(raw)


def collect(
    *,
    root: Path = Path("/"),
    home: Path | None = None,
    run: Callable[[list[str]], str | None] = _run,
    env: Mapping[str, str] = os.environ,
) -> dict:
    root = Path(root)
    home = Path(home) if home is not None else Path.home()
    user = _safe(getpass.getuser) or env.get("USER")
    facts: dict[str, Callable[[], object]] = {
        "home": lambda: str(home),
        "user": lambda: user,
        "hostname": socket.gethostname,
        "os": lambda: _os_info(root),
        "python3": platform.python_version,
        "tools": lambda: _tools(run, home, env),
        "pkgs": lambda: {p: run(["dpkg", "-s", p]) is not None for p in PACKAGES},
        "disk_free_gb": lambda: round(shutil.disk_usage(home).free / 1e9, 1),
        "mem": lambda: _mem(root),
        "temp_c": lambda: _temp(root),
        "throttled": lambda: parse_throttled(run(["vcgencmd", "get_throttled"]) or ""),
        "psu_max_ma": lambda: _psu(root),
        "usb_max_current_enable": lambda: _usb_max_current(root),
        "ext5v_v": lambda: parse_ext5v(run(["vcgencmd", "pmic_read_adc", "EXT5V_V"]) or ""),
        "linger": lambda: _linger(run, user),
        "groups": _groups,
        "gpsd_active": lambda: gpsd_active(run),
        "addresses": lambda: _addresses(run),
        "net": lambda: _net(root, run),
        "devices": lambda: _devices(root),
        "installs": lambda: _installs(home, run),
        "port_8770": lambda: _port_holder(root, run),
        "rsid": lambda: _rsid(home, env),
        "cert": lambda: _cert(home, run),
        "service": lambda: _service(run),
        "state": lambda: json.loads(_read(home / ".nova/state/install.json") or "null"),
    }
    return {k: _safe(fn) for k, fn in facts.items()}


def main() -> int:
    try:
        facts = collect()
    except Exception:
        facts = {}
    print(json.dumps(facts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
