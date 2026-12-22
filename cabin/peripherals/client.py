"""Authenticated client for Nova's secured peripheral bridge daemon."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from ..config import Settings
from ..server import auth
from ..server.auth import is_loopback

log = logging.getLogger("peripherals.client")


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
        self._owned_http: httpx.AsyncClient | None = None
        self.subject = subject
        self.consecutive_failures: int = 0
        self.last_ok_at: float | None = None
        self.last_error: str = ""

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

    def _ensure_http(self) -> httpx.AsyncClient:
        if self._http_client is not None:
            return self._http_client
        if self._owned_http is None or self._owned_http.is_closed:
            verify: str | bool = self.tls_ca if self.tls_ca else True
            self._owned_http = httpx.AsyncClient(
                verify=verify,
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=6),
            )
        return self._owned_http

    async def aclose(self) -> None:
        if self._owned_http is not None and not self._owned_http.is_closed:
            await self._owned_http.aclose()
        self._owned_http = None

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "consecutive_failures": self.consecutive_failures,
            "last_ok_at": self.last_ok_at,
            "last_error": self.last_error,
        }

    async def _request(self, method: str, path: str, *, timeout: float = 5.0, headers: dict[str, str] | None = None, **kw) -> httpx.Response:
        client = self._ensure_http()
        url = f"{self.base_url}{path}"
        max_attempts = 3 if method.upper() == "GET" else 1
        backoffs = (0.15, 0.40)
        for attempt in range(max_attempts):
            try:
                resp = await client.request(method, url, headers=headers, timeout=timeout, **kw)
                resp.raise_for_status()
                if self.consecutive_failures > 0:
                    log.info("peripheral bridge recovered after %d failure(s)", self.consecutive_failures)
                self.consecutive_failures = 0
                self.last_ok_at = time.time()
                self.last_error = ""
                return resp
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                self.consecutive_failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:160]
                if attempt + 1 >= max_attempts:
                    raise
                await asyncio.sleep(backoffs[min(attempt, len(backoffs) - 1)])
            except Exception as exc:
                self.consecutive_failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:160]
                raise
        raise RuntimeError("unreachable")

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

    async def faceid_users(self) -> dict[str, Any]:
        return (await self._request("GET", "/api/faceid/users", headers=self.auth_headers(), timeout=5.0)).json()

    async def faceid_enroll(self, user_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
        resp = await self._request(
            "POST",
            "/api/faceid/enroll",
            headers=self.auth_headers(),
            json={"user_id": user_id, "timeout_s": timeout_s},
            timeout=max(5.0, timeout_s + 5.0),
        )
        return resp.json()

    async def faceid_remove(self, user_id: str) -> dict[str, Any]:
        resp = await self._request(
            "POST", "/api/faceid/remove", headers=self.auth_headers(), json={"user_id": user_id}, timeout=5.0
        )
        return resp.json()

    async def faceid_cancel(self) -> dict[str, Any]:
        return (await self._request("POST", "/api/faceid/cancel", headers=self.auth_headers(), timeout=5.0)).json()

    async def get_faceid_preview(self) -> bytes | None:
        """The F455 preview square (DriveOS RGB565 frame) while a scan runs, or None between scans."""
        resp = await self._request("GET", "/api/faceid/preview", headers=self.auth_headers(), timeout=1.0)
        return bytes(resp.content) if resp.status_code == 200 and resp.content else None

    def camera_socket(self):
        import ssl
        from websockets.sync.client import connect
        url = self.ws_url("/ws/camera")
        context = ssl.create_default_context(cafile=self.tls_ca) if url.startswith("wss:") else None
        return connect(url, ssl=context, additional_headers=self.auth_headers(), compression=None,
                       max_queue=1, open_timeout=3, close_timeout=1)

    async def get_camera_frame(self, max_w: int | None = None, q: int | None = None) -> bytes:
        """The latest camera JPEG; ``max_w`` / ``q`` ask the daemon for a smaller preview frame."""
        params = {k: v for k, v in (("max_w", max_w), ("q", q)) if v is not None}
        resp = await self._request(
            "GET", "/api/camera/frame", headers=self.auth_headers(), timeout=5.0, params=params or None
        )
        return bytes(resp.content)

    async def camera_start(self) -> dict[str, Any]:
        return (await self._request("POST", "/api/camera/start", headers=self.auth_headers(), timeout=5.0)).json()

    async def camera_stop(self) -> dict[str, Any]:
        return (await self._request("POST", "/api/camera/stop", headers=self.auth_headers(), timeout=5.0)).json()
