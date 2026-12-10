"""TLS certificate inspection, SHA-256 fingerprint verification, and CA bundle trust helper."""
from __future__ import annotations

import contextlib
import hashlib
import os
import socket
import ssl
from pathlib import Path
from urllib.parse import urlparse

_SYSTEM_CA_CANDIDATES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/ssl/cert.pem",
    "/etc/pki/tls/certs/ca-bundle.crt",
)


def default_ca_bundle_path() -> Path:
    """Return user CA bundle path ``$XDG_CONFIG_HOME/nova-cabin/ca-bundle.crt``."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "nova-cabin" / "ca-bundle.crt"


def cert_fingerprint_sha256(pem_text: str) -> str:
    """Return uppercase colon-separated SHA-256 fingerprint of a PEM certificate."""
    normalized = (pem_text or "").strip() + "\n"
    der = ssl.PEM_cert_to_DER_cert(normalized)
    digest = hashlib.sha256(der).hexdigest().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


def fetch_server_cert_pem(url_or_host: str, port: int = 8770, timeout: float = 4.0) -> tuple[str, str]:
    """Fetch leaf TLS certificate from ``url_or_host`` and return ``(pem_text, sha256_fingerprint)``."""
    raw = (url_or_host or "").strip()
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    host = parsed.hostname
    if not host:
        raise ValueError(f"Cannot extract hostname from {url_or_host!r}")
    target_port = int(parsed.port or port)

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with (
        socket.create_connection((host, target_port), timeout=timeout) as sock,
        ctx.wrap_socket(sock, server_hostname=host) as ssock,
    ):
        der = ssock.getpeercert(binary_form=True)
    if not der:
        raise RuntimeError(f"Server {host}:{target_port} returned no TLS certificate")
    pem = ssl.DER_cert_to_PEM_cert(der)
    return pem, cert_fingerprint_sha256(pem)


def _resolve_system_ca_text(system_ca_path: Path | None = None) -> str:
    if system_ca_path is not None and Path(system_ca_path).is_file():
        return Path(system_ca_path).read_text(encoding="utf-8", errors="replace")
    with contextlib.suppress(Exception):
        import certifi

        cpath = Path(certifi.where())
        if cpath.is_file():
            return cpath.read_text(encoding="utf-8", errors="replace")
    for cand in _SYSTEM_CA_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    return ""


def trust_cert_pem(
    pem_text: str,
    *,
    bundle_path: Path | None = None,
    system_ca_path: Path | None = None,
) -> Path:
    """Merge system root CAs with ``pem_text`` into ``bundle_path`` (idempotent, atomic)."""
    pem_clean = (pem_text or "").strip()
    if not pem_clean:
        raise ValueError("PEM certificate text cannot be empty")
    # Validate PEM parses cleanly before writing.
    cert_fingerprint_sha256(pem_clean)

    target = Path(bundle_path) if bundle_path is not None else default_ca_bundle_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        base_text = target.read_text(encoding="utf-8", errors="replace")
    else:
        base_text = _resolve_system_ca_text(system_ca_path)

    if pem_clean in base_text:
        if not target.is_file():
            target.write_text(base_text, encoding="utf-8")
        return target

    parts = [base_text.rstrip()] if base_text.strip() else []
    parts.append(pem_clean)
    merged = "\n\n".join(parts) + "\n"
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(merged, encoding="utf-8")
    tmp.replace(target)
    return target
