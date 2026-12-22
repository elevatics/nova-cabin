"""`nova pi check`: facts from the Pi, the hub-to-Pi link, and the live daemon."""
from __future__ import annotations

import json
import re
import socket
import ssl
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from cabin.peripherals.certs import default_ca_bundle_path, fetch_server_cert_pem
from cabin.pihost.profile import PiProfile
from cabin.pihost.remote import Remote
from cabin.server import auth

SECTIONS = ("Pi", "Install", "Service", "Peripherals", "Network", "Live")
FULL_PSU_MA = 5000
DISK_WARN_GB = 2.0
DISK_FAIL_GB = 0.5
TEMP_WARN_C = 80.0
THROUGHPUT_BYTES = 33554432
SSH_MIN_MBPS = 2.0
RTT_WARN_MS = 50.0
WIFI_WARN_DBM = -70.0
WIFI_FAIL_DBM = -80.0
LINGER_FIX = "run `nova pi setup` in a terminal"
_RANK = {"ok": 0, "warn": 1, "fail": 2}


@dataclass
class Check:
    section: str
    name: str
    status: str  # ok | warn | fail
    detail: str = ""
    fix: str = ""


def _worst(*statuses: str) -> str:
    return max(statuses, key=lambda s: _RANK[s], default="ok")


def _check_power(facts: dict) -> Check:
    bits = facts.get("throttled")
    psu = facts.get("psu_max_ma")
    forced = facts.get("usb_max_current_enable")
    ext5v = facts.get("ext5v_v")
    status = "ok"
    notes: list[str] = []
    fixes: list[str] = []
    uv_any = False
    if isinstance(bits, int):
        from cabin.pihost.probe import decode_throttled
        flags = decode_throttled(bits)
        uv_any = flags["under_voltage_now"] or flags["under_voltage_seen"]
        if flags["under_voltage_now"]:
            status = "fail"
            notes.append("under-voltage now")
            fixes.append("use the official 27 W USB-C supply and a short, thick cable")
        for name in ("freq_capped_now", "throttled_now", "soft_temp_now"):
            if flags[name]:
                status = _worst(status, "warn")
                notes.append(name.replace("_now", "").replace("_", " ") + " now")
        for name in ("under_voltage_seen", "freq_capped_seen", "throttled_seen", "soft_temp_seen"):
            if flags[name]:
                status = _worst(status, "warn")
                notes.append(name.replace("_seen", "").replace("_", " ") + " seen since boot")
        if flags["under_voltage_seen"] and not flags["under_voltage_now"]:
            fixes.append("use the official 27 W USB-C supply and a short, thick cable")
    else:
        notes.append("throttle flags unavailable")
    if isinstance(psu, int) and psu < FULL_PSU_MA:
        if forced and not uv_any:
            notes.append(f"USB current limit forced on; supply reports {psu} mA")
        else:
            status = _worst(status, "warn")
            notes.append(f"supply reports {psu} mA, below the full {FULL_PSU_MA} mA")
            if not forced:
                fixes.append("use a 5 V / 5 A supply, or set usb_max_current_enable=1 in the Pi's EEPROM config")
    elif isinstance(psu, int):
        notes.append(f"supply {psu} mA")
    if isinstance(ext5v, (int, float)):
        notes.append(f"EXT5V {ext5v:.2f} V")
    return Check("Pi", "power", status, "; ".join(notes) or "clean", "; ".join(dict.fromkeys(fixes)))


def _check_pi(facts: dict) -> list[Check]:
    out: list[Check] = []
    osinfo = facts.get("os") or {}
    out.append(Check("Pi", "os", "ok" if osinfo.get("pretty") else "warn",
                     f"{osinfo.get('pretty') or 'unknown'} ({osinfo.get('arch') or '?'}), "
                     f"{osinfo.get('model') or 'unknown model'}"))
    disk = facts.get("disk_free_gb")
    if isinstance(disk, (int, float)):
        status = "fail" if disk < DISK_FAIL_GB else "warn" if disk < DISK_WARN_GB else "ok"
        out.append(Check("Pi", "disk", status, f"{disk:.1f} GB free",
                         "free space on the Pi (apt clean, remove old logs and exports)" if status != "ok" else ""))
    else:
        out.append(Check("Pi", "disk", "warn", "free space unknown"))
    mem = facts.get("mem") or {}
    if mem.get("total_mb"):
        out.append(Check("Pi", "memory", "ok", f"{mem.get('avail_mb') or '?'} of {mem['total_mb']} MB available"))
    temp = facts.get("temp_c")
    if isinstance(temp, (int, float)):
        hot = temp >= TEMP_WARN_C
        out.append(Check("Pi", "temperature", "warn" if hot else "ok", f"{temp:.1f} C",
                         "improve cooling, check the fan" if hot else ""))
    out.append(_check_power(facts))
    return out


def _ours(installs: list[dict]) -> dict | None:
    for item in installs:
        if str(item.get("path", "")).endswith(".nova/nova-cabin"):
            return item
    return None


def _minor(version: str | None) -> str:
    m = re.match(r"(\d+)\.(\d+)", version or "")
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def _check_install(facts: dict, hub_commit: str | None) -> list[Check]:
    out: list[Check] = []
    inst = _ours(facts.get("installs") or [])
    if inst is None:
        return [Check("Install", "code", "fail", "~/.nova/nova-cabin not found", "run `nova pi setup`")]
    state = facts.get("state") or {}
    commit = inst.get("commit") or state.get("commit") or ""
    source = state.get("source") or "unknown"
    status, detail, fix = "ok", f"{source} {commit or 'unknown commit'}", ""
    if hub_commit and commit and not (hub_commit.startswith(commit) or commit.startswith(hub_commit)):
        status, detail = "warn", f"{detail}; this computer is on {hub_commit}"
        fix = "run `nova pi update`"
    out.append(Check("Install", "code", status, detail, fix))
    venv_py = inst.get("venv_python")
    sdk_py = (facts.get("rsid") or {}).get("py")
    if not venv_py:
        out.append(Check("Install", "venv", "fail", "no virtual environment", "run `nova pi setup`"))
    elif sdk_py and _minor(venv_py) != sdk_py:
        out.append(Check("Install", "venv", "fail", f"Python {venv_py}, F455 SDK built for {sdk_py}",
                         "run `nova pi setup` to recreate the environment"))
    else:
        out.append(Check("Install", "venv", "ok", f"Python {venv_py}"))
    return out


def _check_service(facts: dict) -> list[Check]:
    svc = facts.get("service") or {}
    out: list[Check] = []
    if svc.get("active") is None:
        out.append(Check("Service", "active", "warn", "service state unknown",
                         "run `nova pi status` or `nova pi logs`"))
    elif svc.get("active"):
        out.append(Check("Service", "active", "ok", f"since {svc.get('since') or 'unknown'}"))
    else:
        out.append(Check("Service", "active", "fail", "nova-peripheral is not running",
                         "run `nova pi start`, then `nova pi logs`"))
    out.append(Check("Service", "enabled", "ok" if svc.get("enabled") else "warn",
                     "starts at login" if svc.get("enabled") else "not enabled",
                     "" if svc.get("enabled") else "run `nova pi setup`"))
    linger = facts.get("linger")
    out.append(Check("Service", "linger", "ok" if linger else "warn",
                     "on" if linger else "off: the service stops when the last session ends",
                     "" if linger else LINGER_FIX))
    restarts = svc.get("restarts")
    if isinstance(restarts, int):
        out.append(Check("Service", "restarts", "warn" if restarts > 0 else "ok", f"{restarts}",
                         "run `nova pi logs -n 100`" if restarts > 0 else ""))
    holder = facts.get("port_8770")
    if holder is None:
        out.append(Check("Service", "port 8770", "ok" if not svc.get("active") else "warn",
                         "nothing is listening"))
    elif holder.get("ours"):
        out.append(Check("Service", "port 8770", "ok", f"held by nova-peripheral (pid {holder.get('pid')})"))
    else:
        out.append(Check("Service", "port 8770", "fail",
                         f"held by pid {holder.get('pid')}: {holder.get('cmdline') or 'unknown'}",
                         "stop that process, then run `nova pi setup`"))
    return out


def _check_peripherals(facts: dict) -> list[Check]:
    dev = facts.get("devices") or {}
    out = [
        Check("Peripherals", "camera", "ok", "C920e found") if dev.get("c920e")
        else Check("Peripherals", "camera", "fail", "no C920e under /dev/v4l/by-id",
                   "plug the C920e into a blue USB 3 port"),
        Check("Peripherals", "gps", "ok", "GPS serial found") if dev.get("gps")
        else Check("Peripherals", "gps", "warn", "no GPS under /dev/serial/by-id",
                   "plug in the GPS receiver"),
        Check("Peripherals", "gpsd", "ok", "active") if facts.get("gpsd_active")
        else Check("Peripherals", "gpsd", "warn", "gpsd is not active", "run `nova pi setup`"),
    ]
    if dev.get("f455"):
        rsid = facts.get("rsid")
        out.append(Check("Peripherals", "f455", "ok", f"present; SDK in {rsid['dir']}") if rsid
                   else Check("Peripherals", "f455", "warn", "present, SDK not found", "run `nova pi setup`"))
    else:
        out.append(Check("Peripherals", "f455", "warn", "F455 not connected", "plug in the F455"))
    return out


def _check_network(facts: dict) -> list[Check]:
    net = facts.get("net") or {}
    out: list[Check] = []
    wifi = net.get("wifi")
    if net.get("eth_up"):
        speed = net.get("eth_speed_mbps")
        out.append(Check("Network", "interface", "ok", f"Ethernet, {speed or '?'} Mbit/s"))
        if isinstance(speed, int) and speed < 1000:
            out.append(Check("Network", "ethernet speed", "warn", f"{speed} Mbit/s", "check the cable"))
    elif wifi:
        sig = wifi.get("signal_dbm")
        out.append(Check("Network", "interface", "ok", f"Wi-Fi {wifi.get('iface')}"))
        if isinstance(sig, (int, float)):
            status = "fail" if sig <= WIFI_FAIL_DBM else "warn" if sig <= WIFI_WARN_DBM else "ok"
            out.append(Check("Network", "wifi signal", status, f"{sig:.0f} dBm, "
                             f"{wifi.get('bitrate_mbps') or '?'} Mbit/s",
                             "move the Pi closer to the access point or use Ethernet" if status != "ok" else ""))
        ps = wifi.get("power_save")
        if ps == "on":
            out.append(Check("Network", "wifi power save", "warn", "on",
                             "run `sudo iw dev " + str(wifi.get("iface")) + " set power_save off` on the Pi"))
    else:
        out.append(Check("Network", "interface", "warn", "no active Ethernet or Wi-Fi found"))
    ts = (facts.get("addresses") or {}).get("tailscale_ip")
    out.append(Check("Network", "tailscale", "ok", ts) if ts
               else Check("Network", "tailscale", "warn", "no Tailscale address",
                          "join the Pi to the tailnet if Thor must reach it remotely"))
    return out


def check_facts(facts: dict, *, hub_commit: str | None = None) -> list[Check]:
    return [
        *_check_pi(facts),
        *_check_install(facts, hub_commit),
        *_check_service(facts),
        *_check_peripherals(facts),
        *_check_network(facts),
    ]


def _profile_host(profile: PiProfile) -> str:
    host = urlsplit(profile.url).hostname if profile.url else None
    if host:
        return host
    lan = (profile.addresses or {}).get("lan") or []
    return lan[0] if lan else profile.ssh_target.rsplit("@", 1)[-1]


def check_link(profile: PiProfile, remote: Remote, *,
               ping: Callable[[str], float | None],
               tcp: Callable[[str, int], bool]) -> list[Check]:
    host = _profile_host(profile)
    out: list[Check] = []
    rtt = ping(host)
    if rtt is None:
        out.append(Check("Network", "round trip", "fail", f"no ping reply from {host}",
                         "check that the Pi is powered and on the same network"))
    else:
        out.append(Check("Network", "round trip", "warn" if rtt > RTT_WARN_MS else "ok", f"{rtt:.1f} ms to {host}",
                         "weak link; try Ethernet" if rtt > RTT_WARN_MS else ""))
    start = time.monotonic()
    res = remote.run(f"head -c {THROUGHPUT_BYTES} /dev/zero", timeout=60)
    elapsed = max(time.monotonic() - start, 1e-6)
    if not res.ok:
        out.append(Check("Network", "ssh throughput", "fail", res.err.strip() or "transfer failed",
                         "check ssh access to the Pi"))
    else:
        mbps = (THROUGHPUT_BYTES / 1e6) / elapsed
        out.append(Check("Network", "ssh throughput", "warn" if mbps < SSH_MIN_MBPS else "ok",
                         f"{mbps:.1f} MB/s over ssh",
                         "slow link; try Ethernet" if mbps < SSH_MIN_MBPS else ""))
    ts_ip = (profile.addresses or {}).get("tailscale_ip")
    if ts_ip:
        up = tcp(ts_ip, profile.port)
        out.append(Check("Network", "tailscale port", "ok" if up else "warn",
                         f"{ts_ip}:{profile.port} " + ("answers" if up else "does not answer"),
                         "" if up else "check that this computer is on the tailnet"))
    return out


def _kb(n: int) -> str:
    return f"{n / 1000:.1f} KB"


def check_live(profile: PiProfile, *, secret: str, bundle: Path, client=None,
               fetch_cert=fetch_server_cert_pem, capture_frame: bool = True) -> list[Check]:
    import httpx

    out: list[Check] = []
    host = _profile_host(profile)
    try:
        _pem, served = fetch_cert(host, profile.port)
    except (OSError, ValueError, RuntimeError) as exc:
        return [Check("Live", "certificate", "fail", f"cannot read the served certificate: {exc}",
                      "run `nova pi check` after `nova pi start`")]
    if served.upper() != (profile.cert_sha256 or "").upper():
        out.append(Check("Live", "certificate", "fail", "the Pi serves a different certificate than the one trusted",
                         "run `nova pi setup` to pair again"))
        return out
    else:
        out.append(Check("Live", "certificate", "ok", "matches the paired fingerprint"))
    try:
        token = auth.mint_token(secret, subject="nova-pi-check", ttl_s=60)
    except ValueError as exc:
        reason = str(exc).replace(secret, "***") if secret else str(exc)
        out.append(Check("Live", "token", "fail", f"SESSION_TOKEN_SECRET is unusable: {reason}",
                         "run `nova pi setup`"))
        return out
    headers = {"Authorization": f"Bearer {token}"}
    base = (profile.url or f"https://{host}:{profile.port}").rstrip("/")
    own = client is None
    if own:
        try:
            http = httpx.Client(verify=ssl.create_default_context(cafile=str(bundle)), timeout=5.0)
        except (OSError, ssl.SSLError):
            out.append(Check("Live", "trust bundle", "fail", f"{bundle} missing or unreadable",
                             "run `nova pi setup`"))
            return out
    else:
        http = client

    def get(path: str, *, authed: bool = True):
        began = time.monotonic()
        resp = http.get(base + path, headers=headers if authed else None)
        return resp, (time.monotonic() - began) * 1000.0

    def probe(name: str, path: str, *, authed: bool, on_ok, bad: str = "fail", fix: str = "") -> None:
        try:
            resp, ms = get(path, authed=authed)
        except httpx.HTTPError as exc:
            out.append(Check("Live", name, bad, f"{type(exc).__name__}: {exc}", fix))
            return
        if resp.status_code != 200:
            out.append(Check("Live", name, bad, f"HTTP {resp.status_code}", fix))
            return
        out.append(on_ok(resp, ms))

    def json_of(resp) -> dict:
        try:
            data = resp.json()
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    try:
        probe("healthz", "/healthz", authed=False,
              on_ok=lambda r, ms: Check("Live", "healthz", "ok", f"{ms:.0f} ms"),
              fix="run `nova pi logs`")
        probe("peripherals status", "/api/peripherals/status", authed=True,
              on_ok=lambda r, ms: Check("Live", "peripherals status", "ok", f"{ms:.0f} ms"),
              fix="check that SESSION_TOKEN_SECRET matches the Pi; run `nova pi setup`")

        def gps_ok(r, ms):
            data = json_of(r)
            if data.get("fix_ok"):
                return Check("Live", "gps", "ok", f"fix, {data.get('satellites') or '?'} satellites")
            return Check("Live", "gps", "warn", "no fix yet",
                         "right after a restart gpsd needs a few seconds: run `nova pi check` again; "
                         "if it stays, check the receiver can see the sky (`cgps -s` on the Pi)")

        probe("gps", "/api/gps", authed=True, on_ok=gps_ok, bad="warn")

        def frame_ok(r, ms):
            return Check("Live", "camera frame", "ok", f"{_kb(len(r.content))} in {ms:.0f} ms")

        if capture_frame:
            probe("camera frame", "/api/camera/frame", authed=True, on_ok=frame_ok,
              fix="check the C920e and `nova pi logs`")
        probe("faceid", "/api/faceid/status", authed=True,
              on_ok=lambda r, ms: Check("Live", "faceid", "ok", ", ".join(
                  f"{k}={v}" for k, v in list(json_of(r).items())[:4] if isinstance(v, (str, int, float, bool)))
                  or f"{ms:.0f} ms"),
              bad="warn")
    finally:
        if own:
            http.close()
    return out


def _default_ping(host: str) -> float | None:
    try:
        done = subprocess.run(["ping", "-c", "3", "-W", "1", host], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"=\s*[\d.]+/([\d.]+)/", done.stdout or "")
    return float(m.group(1)) if done.returncode == 0 and m else None


def _default_tcp(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except OSError:
        return False


def _hub_commit(repo_root: Path) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def _deps_check(profile: PiProfile, remote: Remote, facts: dict) -> Check:
    home = (facts.get("home") or "~").rstrip("/")
    root = profile.home.replace("~", home, 1) if profile.home.startswith("~") else profile.home
    py = f"{root}/nova-cabin/.venv/bin/python"
    from cabin.pihost.remote import remote_path
    res = remote.run(f"{remote_path(py)} -c 'import cabin.peripherals.daemon, fastapi, uvicorn, cv2'", timeout=60)
    if res.ok:
        return Check("Install", "deps", "ok", "daemon, fastapi, uvicorn and cv2 import")
    tail = (res.err.strip().splitlines() or ["import failed"])[-1][:160]
    return Check("Install", "deps", "fail", tail, "run `nova pi setup`")


def run_checks(profile: PiProfile, remote: Remote, *, env_file: Path, capture_frame: bool = True) -> list[Check]:
    import cabin
    from cabin.config import Settings
    from cabin.pihost.setup import Ctx, SetupOptions

    repo_root = Path(cabin.__file__).resolve().parent.parent
    opts = SetupOptions(target=profile.ssh_target, repo_root=repo_root, env_file=env_file, home=profile.home)
    ctx = Ctx(opts=opts, remote=remote, out=lambda _line: None, ask=lambda _q: False)
    try:
        facts = ctx.refresh_facts()
    except ValueError as exc:
        return [Check("Pi", "connect", "fail", str(exc), "check ssh access, then run `nova pi setup`")]
    checks = check_facts(facts, hub_commit=_hub_commit(repo_root))
    pos = max((i for i, c in enumerate(checks) if c.section == "Install"), default=len(checks) - 1)
    checks.insert(pos + 1, _deps_check(profile, remote, facts))
    checks.extend(check_link(profile, remote, ping=_default_ping, tcp=_default_tcp))
    settings = Settings.load(env_file if env_file.is_file() else None)
    secret = settings.get("SESSION_TOKEN_SECRET")
    if not secret:
        checks.append(Check("Live", "token", "warn", "SESSION_TOKEN_SECRET is not set on this computer",
                            "run `nova pi setup`"))
        return checks
    bundle = Path(settings.get("PERIPHERAL_TLS_CA") or default_ca_bundle_path()).expanduser()
    checks.extend(check_live(profile, secret=secret, bundle=bundle, capture_frame=capture_frame))
    return checks


def render(checks: list[Check]) -> str:
    marks = {"ok": "ok  ", "warn": "warn", "fail": "FAIL"}
    width = max((len(c.name) for c in checks), default=0)
    lines: list[str] = []
    order = [*SECTIONS, *(s for s in dict.fromkeys(c.section for c in checks) if s not in SECTIONS)]
    for section in order:
        rows = [c for c in checks if c.section == section]
        if not rows:
            continue
        lines.append(section)
        for c in rows:
            lines.append(f"  {marks.get(c.status, c.status):<4}  {c.name:<{width}}  {c.detail}".rstrip())
            if c.fix and c.status != "ok":
                lines.append(f"        fix: {c.fix}")
        lines.append("")
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    lines.append(f"{len(checks)} checks: {fails} failed, {warns} warnings")
    return "\n".join(lines)


def exit_code(checks: list[Check]) -> int:
    return 1 if any(c.status == "fail" for c in checks) else 0


def to_json(checks: list[Check]) -> str:
    return json.dumps([asdict(c) for c in checks], indent=2)
