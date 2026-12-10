"""Secured peripheral bridge daemon & client (GPS, RealSense F455 FaceID RPC, camera, audio/DoA)."""
from __future__ import annotations

from .certs import (
    cert_fingerprint_sha256,
    default_ca_bundle_path,
    fetch_server_cert_pem,
    trust_cert_pem,
)
from .client import PeripheralClient, PeripheralConfig
from .daemon import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    LocalPeripheralProvider,
    config_problem,
    create_app,
    run_daemon,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "LocalPeripheralProvider",
    "PeripheralClient",
    "PeripheralConfig",
    "cert_fingerprint_sha256",
    "config_problem",
    "create_app",
    "default_ca_bundle_path",
    "fetch_server_cert_pem",
    "run_daemon",
    "trust_cert_pem",
]
