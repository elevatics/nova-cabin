"""Authenticated client for Nova's secured peripheral bridge daemon."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from ..config import Settings
from ..server import auth
from ..server.app import is_loopback


@dataclass(frozen=True)
class PeripheralConfig:
    """Resolved ``.env`` topology flags for local USB vs. remote Pi peripherals."""

    mode: str
    url: str
    audio_mode: str
    secret: str
    tls_ca: str

    @classmethod
    def from_settings(cls, cfg: Settings) -> PeripheralConfig:
        mode = (cfg.get("PERIPHERAL_MODE", "local") or "local").strip().lower()
        if mode not in ("local", "remote"):
            mode = "local"
        url = cfg.get("PERIPHERAL_URL", "").strip().rstrip("/")
        audio = (cfg.get("PERIPHERAL_AUDIO", "") or mode).strip().lower()
        if audio not in ("local", "remote"):
            audio = mode
        return cls(
            mode=mode,
            url=url,
            audio_mode=audio,
            secret=cfg.get("SESSION_TOKEN_SECRET", ""),
            tls_ca=cfg.get("PERIPHERAL_TLS_CA", "").strip(),
        )

    def use_remote_gps(self) -> bool:
        return self.mode == "remote" and bool(self.url)

    def use_remote_faceid(self) -> bool:
        return self.mode == "remote" and bool(self.url)

    def use_remote_camera(self) -> bool:
        return self.mode == "remote" and bool(self.url)

    def use_remote_audio(self) -> bool:
        return self.audio_mode == "remote" and bool(self.url)


def _validate_peripheral_url(raw_url: str) -> str:
    clean = (raw_url or "").strip().rstrip("/")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid PERIPHERAL_URL {raw_url!r}; expected http(s)://host:port")
    if parsed.scheme == "http" and not is_loopback(parsed.hostname):
        raise ValueError("Non-loopback PERIPHERAL_URL must use https://")
    return clean


class PeripheralClient:
    """Async client calling ``nova peripheral-daemon`` over TLS + short-lived HMAC bearer tokens."""

    def __init__(
        self,
        base_url: str,
        secret: str,
        *,
        tls_ca: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        subject: str = "nova-cabin",
    ) -> None:
        self.base_url = _validate_peripheral_url(base_url)
        self.secret = secret
        self.tls_ca = (tls_ca or "").strip() or None
        self._http_client = http_client
        self.subject = subject

    @classmethod
    def from_settings(cls, cfg: Settings, *, http_client: httpx.AsyncClient | None = None) -> PeripheralClient | None:
        p = PeripheralConfig.from_settings(cfg)
        if not p.url:
            return None
        return cls(p.url, p.secret, tls_ca=p.tls_ca, http_client=http_client)

    def auth_headers(self) -> dict[str, str]:
        tok = auth.mint_token(self.secret, subject=self.subject)
        return {"Authorization": f"Bearer {tok}"}

    def ws_url(self, path: str) -> str:
        clean_path = path if path.startswith("/") else f"/{path}"
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://"):] + clean_path
        return "ws://" + self.base_url[len("http://"):] + clean_path

    async def _request(self, method: str, path: str, *, timeout: float = 5.0, headers: dict[str, str] | None = None, **kw) -> httpx.Response:
        if self._http_client is not None:
            resp = await self._http_client.request(method, f"{self.base_url}{path}", headers=headers, timeout=timeout, **kw)
            resp.raise_for_status()
            return resp
        verify: str | bool = self.tls_ca if self.tls_ca else True
        async with httpx.AsyncClient(verify=verify, timeout=timeout) as client:
            resp = await client.request(method, f"{self.base_url}{path}", headers=headers, **kw)
            resp.raise_for_status()
            return resp

    async def healthz(self) -> dict[str, Any]:
        return (await self._request("GET", "/healthz")).json()

    async def status(self) -> dict[str, Any]:
        return (await self._request("GET", "/api/peripherals/status", headers=self.auth_headers())).json()

    async def get_gps(self) -> dict[str, Any]:
        return (await self._request("GET", "/api/gps", headers=self.auth_headers())).json()

    async def faceid_status(self) -> dict[str, Any]:
        return (await self._request("GET", "/api/faceid/status", headers=self.auth_headers())).json()

    async def faceid_authenticate(self, timeout_s: float = 5.0) -> dict[str, Any]:
        resp = await self._request(
            "POST",
            "/api/faceid/authenticate",
            headers=self.auth_headers(),
            json={"timeout_s": timeout_s},
            timeout=max(5.0, timeout_s + 2.0),
        )
        return resp.json()

    async def get_camera_frame(self) -> bytes:
        resp = await self._request("GET", "/api/camera/frame", headers=self.auth_headers(), timeout=5.0)
        return bytes(resp.content)

    async def camera_start(self) -> dict[str, Any]:
        return (await self._request("POST", "/api/camera/start", headers=self.auth_headers(), timeout=5.0)).json()

    async def camera_stop(self) -> dict[str, Any]:
        return (await self._request("POST", "/api/camera/stop", headers=self.auth_headers(), timeout=5.0)).json()
