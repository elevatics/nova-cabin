"""Secured Peripheral Bridge Daemon (``nova peripheral-daemon``, default ``127.0.0.1:8770``).

Shares the exact security contract of ``cabin/server/app.py``:
- Loopback bind (``127.0.0.1`` / ``localhost`` / ``::1``) allowed without TLS (SSH tunnel dev rig).
- Non-loopback LAN bind refuses to start unless TLS cert + key AND ``SESSION_TOKEN_SECRET`` (>=32 chars) are set.
- Every endpoint except ``/healthz`` requires a valid HMAC bearer token from ``cabin/server/auth.py``.
- FaceID is strictly RPC (returns decision/driver_id/confidence only; biometric templates stay on F455).
"""
import asyncio
import base64
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from ..config import Settings
from ..server import auth
from ..server.app import is_loopback

log = logging.getLogger("peripherals.daemon")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8770
_FORBIDDEN_BIOMETRIC_KEYS = frozenset({"template", "templates", "descriptor", "embeddings", "faceprint", "raw_biometric"})


def config_problem(
    settings: Settings,
    *,
    host: str | None = None,
    cert: str | None = None,
    key: str | None = None,
) -> str:
    """Return why the peripheral daemon must refuse to start, or an empty string if valid."""
    problem = auth.secret_problem(settings.get("SESSION_TOKEN_SECRET"))
    if problem:
        return problem
    bind_host = (host if host is not None else settings.get("PERIPHERAL_HOST", DEFAULT_HOST)) or DEFAULT_HOST
    cert_path = cert if cert is not None else (settings.get("PERIPHERAL_TLS_CERT") or settings.get("SESSION_TLS_CERT"))
    key_path = key if key is not None else (settings.get("PERIPHERAL_TLS_KEY") or settings.get("SESSION_TLS_KEY"))
    if not is_loopback(bind_host) and not (cert_path and key_path):
        return f"PERIPHERAL_HOST={bind_host} is not loopback, so TLS cert and key are required"
    if bool(cert_path) != bool(key_path):
        return "PERIPHERAL_TLS_CERT and PERIPHERAL_TLS_KEY go together"
    for label, path in (("PERIPHERAL_TLS_CERT", cert_path), ("PERIPHERAL_TLS_KEY", key_path)):
        if path and not Path(path).is_file():
            return f"{label} does not point to a file"
    return ""


def _sanitize_faceid(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure biometric template payloads never leave the peripheral boundary."""
    return {k: v for k, v in (payload or {}).items() if str(k).lower() not in _FORBIDDEN_BIOMETRIC_KEYS}


class LocalPeripheralProvider:
    """Default on-host hardware adapter with graceful degradation when devices are absent."""

    def __init__(self, *, gps_device: str = "", camera_index: int = 0) -> None:
        self.gps_device = gps_device
        self.camera_index = camera_index

    def status(self) -> dict[str, Any]:
        cv2_ok = False
        try:
            import cv2  # noqa: F401

            cv2_ok = True
        except ImportError:
            cv2_ok = False
        return {
            "ok": True,
            "gps": {"available": False, "source": "gpsd"},
            "faceid": self.faceid_status(),
            "camera": {"available": cv2_ok, "index": self.camera_index},
            "audio": {"available": True, "sample_rate": 16000, "channels": 1},
        }

    def gps_fix(self) -> dict[str, Any]:
        return {
            "lat": None,
            "lon": None,
            "speed_kmh": None,
            "heading_deg": None,
            "fix_ok": False,
            "ts": time.time(),
        }

    def faceid_status(self) -> dict[str, Any]:
        return {
            "available": False,
            "backend": "f455",
            "detail": "F455 RPC idle (template matching stays on device)",
        }

    def faceid_authenticate(self, timeout_s: float = 5.0) -> dict[str, Any]:
        _ = timeout_s
        return {
            "authenticated": False,
            "driver_id": None,
            "confidence": 0.0,
            "reason": "f455_unavailable",
        }

    def camera_frame_jpeg(self) -> bytes | None:
        try:
            import cv2
        except ImportError:
            return None
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            return None
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            ok_enc, buf = cv2.imencode(".jpg", frame)
            return bytes(buf.tobytes()) if ok_enc else None
        finally:
            cap.release()

    def read_audio_chunk(self) -> bytes | None:
        return None

    def write_audio_chunk(self, pcm: bytes) -> None:
        _ = pcm

    def doa_snapshot(self) -> dict[str, Any]:
        return {"azimuth_deg": None, "speech_detected": False, "ts": time.time()}


def create_app(
    provider: LocalPeripheralProvider | Any,
    secret: str,
    *,
    audio_enabled: bool = True,
    gps_interval_s: float = 1.0,
):
    """Build the authenticated FastAPI peripheral bridge ASGI app."""
    from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse, Response

    app = FastAPI(title="Nova Peripheral Bridge", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.provider = provider
    app.state.audio_enabled = audio_enabled

    def check_token(token: str) -> auth.Claims:
        try:
            return auth.verify_token(secret, token)
        except auth.AuthError as exc:
            log.info("peripheral connection refused: %s", exc.reason)
            raise HTTPException(status_code=401, detail="unauthorized") from None

    async def check_ws(ws: WebSocket) -> auth.Claims | None:
        token = auth.bearer(ws.headers.get("authorization")) or ws.query_params.get("token") or ""
        try:
            return auth.verify_token(secret, token)
        except auth.AuthError as exc:
            log.info("peripheral ws refused: %s", exc.reason)
            await ws.close(code=4401, reason="unauthorized")
            return None

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/api/peripherals/status")
    async def peripheral_status(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        data = await asyncio.to_thread(provider.status)
        return JSONResponse(data)

    @app.get("/api/gps")
    async def get_gps(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        fix = await asyncio.to_thread(provider.gps_fix)
        return JSONResponse(fix)

    @app.websocket("/ws/gps")
    async def ws_gps(ws: WebSocket):
        claims = await check_ws(ws)
        if claims is None:
            return
        await ws.accept()
        try:
            fix = await asyncio.to_thread(provider.gps_fix)
            await ws.send_json({"type": "gps", **fix})
            while True:
                try:
                    raw = await asyncio.wait_for(ws.receive_text(), timeout=gps_interval_s)
                    cmd = json.loads(raw) if raw else {}
                    if cmd.get("type") == "poll":
                        fix = await asyncio.to_thread(provider.gps_fix)
                        await ws.send_json({"type": "gps", **fix})
                except TimeoutError:
                    fix = await asyncio.to_thread(provider.gps_fix)
                    await ws.send_json({"type": "gps", **fix})
        except WebSocketDisconnect:
            pass

    @app.get("/api/faceid/status")
    async def faceid_status(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        st = _sanitize_faceid(await asyncio.to_thread(provider.faceid_status))
        return JSONResponse(st)

    @app.post("/api/faceid/authenticate")
    async def faceid_authenticate(request: Request):
        check_token(auth.bearer(request.headers.get("authorization")))
        timeout_s = 5.0
        try:
            body = await request.json()
            if isinstance(body, dict) and "timeout_s" in body:
                timeout_s = max(0.5, min(30.0, float(body["timeout_s"])))
        except ValueError:
            pass
        res = _sanitize_faceid(await asyncio.to_thread(provider.faceid_authenticate, timeout_s))
        return JSONResponse(res)

    @app.get("/api/camera/frame")
    async def camera_frame(request: Request, format: str = "jpeg"):
        check_token(auth.bearer(request.headers.get("authorization")))
        jpg = await asyncio.to_thread(provider.camera_frame_jpeg)
        if not jpg:
            raise HTTPException(status_code=503, detail="camera_unavailable")
        if (format or "jpeg").lower() == "json":
            return JSONResponse({"mime": "image/jpeg", "data_b64": base64.b64encode(jpg).decode("ascii")})
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket):
        claims = await check_ws(ws)
        if claims is None:
            return
        if not audio_enabled:
            await ws.close(code=4404, reason="audio_disabled")
            return
        await ws.accept()
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = msg["bytes"]
                    if pcm:
                        await asyncio.to_thread(provider.write_audio_chunk, pcm)
                        out = await asyncio.to_thread(provider.read_audio_chunk)
                        if out:
                            await ws.send_bytes(out)
                elif msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    op = cmd.get("type")
                    if op == "doa":
                        doa = await asyncio.to_thread(provider.doa_snapshot)
                        await ws.send_json({"type": "doa", **doa})
                    elif op == "capture":
                        out = await asyncio.to_thread(provider.read_audio_chunk)
                        if out:
                            await ws.send_bytes(out)
        except WebSocketDisconnect:
            pass

    return app


def run_daemon(
    settings: Settings | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    cert: str | None = None,
    key: str | None = None,
    audio_enabled: bool = True,
    check_only: bool = False,
) -> int:
    """Validate security config and run the peripheral bridge daemon via Uvicorn."""
    cfg = settings or Settings.load()
    problem = config_problem(cfg, host=host, cert=cert, key=key)
    if problem:
        print(f"nova peripheral-daemon refused to start: {problem}", file=sys.stderr)
        return 2

    bind_host = (host if host is not None else cfg.get("PERIPHERAL_HOST", DEFAULT_HOST)) or DEFAULT_HOST
    bind_port = int(port if port is not None else cfg.num("PERIPHERAL_PORT", DEFAULT_PORT))
    cert_path = cert if cert is not None else (cfg.get("PERIPHERAL_TLS_CERT") or cfg.get("SESSION_TLS_CERT"))
    key_path = key if key is not None else (cfg.get("PERIPHERAL_TLS_KEY") or cfg.get("SESSION_TLS_KEY"))
    audio_flag = audio_enabled and (cfg.get("PERIPHERAL_AUDIO", "on").strip().lower() not in ("off", "false", "0"))
    if check_only:
        return 0

    import uvicorn

    provider = LocalPeripheralProvider()
    app = create_app(provider, cfg.get("SESSION_TOKEN_SECRET"), audio_enabled=audio_flag)
    ssl_kw: dict[str, Any] = {}
    if cert_path and key_path:
        ssl_kw = {"ssl_certfile": cert_path, "ssl_keyfile": key_path}
    uvicorn.run(app, host=bind_host, port=bind_port, access_log=False, log_level="info", **ssl_kw)
    return 0
