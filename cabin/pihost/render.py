"""Text the setup steps write: daemon.env, the systemd unit, certificate inputs, the root script."""
from __future__ import annotations

import shlex


def _no_newline(name: str, value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} contains a newline")
    return value


def daemon_env(*, home_abs: str, secret: str, cert: str, key: str, port: int = 8770,
               sample_s: float = 1.0) -> str:
    rows = [
        ("NOVA_CABIN_DATA", _no_newline("home_abs", home_abs)),
        ("PERIPHERAL_HOST", "0.0.0.0"),
        ("PERIPHERAL_PORT", str(port)),
        ("PERIPHERAL_TLS_CERT", _no_newline("cert", cert)),
        ("PERIPHERAL_TLS_KEY", _no_newline("key", key)),
        ("PERIPHERAL_AUDIO", "off"),
        ("SESSION_TOKEN_SECRET", _no_newline("secret", secret)),
        ("TELEMETRY", "on"),
        ("TELEMETRY_MAX_MB", "200"),
        ("TELEMETRY_SQLITE", "off"),
        ("PI_HW_SAMPLE_S", f"{sample_s:g}"),
    ]
    return "# Written by nova pi setup.\n" + "".join(f"{k}={v}\n" for k, v in rows)


def unit_text(*, f455_lib: str | None) -> str:
    lib = f"Environment=DRIVEOS_F455_LIB={_no_newline('f455_lib', f455_lib)}\n" if f455_lib else ""
    return (
        "[Unit]\n"
        "Description=Nova peripheral daemon (camera, GPS, F455)\n"
        "After=network-online.target\n"
        "StartLimitIntervalSec=60\n"
        "StartLimitBurst=5\n"
        "Wants=network-online.target\n"
        "[Service]\n"
        "WorkingDirectory=%h/.nova/nova-cabin\n"
        "Environment=NOVA_CABIN_DATA=%h/.nova\n"
        f"{lib}"
        "ExecStart=%h/.nova/nova-cabin/.venv/bin/nova --env %h/.nova/config/daemon.env "
        "peripheral-daemon --no-audio\n"
        "Restart=on-failure\n"
        "RestartSec=3\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def cert_sans(*, lan: list[str], hostname: str, ts_ip: str | None, ts_name: str | None) -> list[str]:
    items = [f"IP:{a}" for a in lan]
    if ts_ip:
        items.append(f"IP:{ts_ip}")
    items.append(f"DNS:{hostname}.local")
    if ts_name:
        items.append(f"DNS:{ts_name}")
    return list(dict.fromkeys(items))


def cert_script(*, sans: list[str], crt: str, key: str) -> str:
    joined = ",".join(sans)
    return (
        "set -euo pipefail\n"
        "umask 077\n"
        f"mkdir -p \"$(dirname {shlex.quote(crt)})\" \"$(dirname {shlex.quote(key)})\"\n"
        "openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 825 "
        f"-subj /CN=nova-pi -addext {shlex.quote('subjectAltName=' + joined)} "
        f"-keyout {shlex.quote(key)} -out {shlex.quote(crt)}\n"
        f"chmod 600 {shlex.quote(key)}\n"
        f"chmod 644 {shlex.quote(crt)}\n"
    )


def root_script(*, user: str, apt: list[str], linger: bool, groups: list[str]) -> str:
    q = shlex.quote
    out = ["set -euo pipefail"]
    if apt:
        out.append("apt-get update")
        out.append("DEBIAN_FRONTEND=noninteractive apt-get install -y " + " ".join(q(p) for p in apt))
    if linger:
        out.append(f"loginctl enable-linger {q(user)}")
    for g in groups:
        out.append(f"usermod -aG {q(g)} {q(user)}")
    return "\n".join(out) + "\n"
