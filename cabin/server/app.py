"""The session server's front door: SmallWebRTC offers, WebSocket (protobuf) and a browser test page.

    GET  /                 test page (no token needed to load it; the token is typed or comes in the URL fragment)
    POST /api/offer        SmallWebRTC offer / renegotiation, ``Authorization: Bearer <token>``
    PATCH /api/offer       trickled ICE candidates for an existing peer connection
    WS   /ws               protobuf frames, token as ``Authorization: Bearer`` or ``?token=``
    GET  /healthz          liveness only

FastAPI, aiortc and uvicorn are imported when the server is built, so nothing else in the package needs them.
The server binds to 127.0.0.1 unless ``SESSION_HOST`` says otherwise, and then it refuses to start without a TLS
certificate and key. Access logs are off: URLs and bodies never reach a log.
"""

import asyncio
import logging
from pathlib import Path

from ..config import Settings
from . import auth
from .auth import is_loopback  # noqa: F401
from .session import SessionManager, SessionRefused

log = logging.getLogger("server.app")

STATIC = Path(__file__).parent / "static"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
MAX_BODY_BYTES = 65536
PAGE_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                                "media-src 'self' blob:; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'"),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def session_enabled(settings: Settings) -> bool:
    return settings.flag("SESSION_SERVER_ENABLED", False)


def config_problem(settings: Settings) -> str:
    """Why the server must not start with these settings, or an empty string."""
    problem = auth.secret_problem(settings.get("SESSION_TOKEN_SECRET"))
    if problem:
        return problem
    host = settings.get("SESSION_HOST", DEFAULT_HOST)
    cert, key = settings.get("SESSION_TLS_CERT"), settings.get("SESSION_TLS_KEY")
    if not is_loopback(host):
        if not (cert and key):
            return f"SESSION_HOST={host} is not loopback, so SESSION_TLS_CERT and SESSION_TLS_KEY are required"
    for label, path in (("SESSION_TLS_CERT", cert), ("SESSION_TLS_KEY", key)):
        if path and not Path(path).is_file():
            return f"{label} does not point to a file"
    if bool(cert) != bool(key):
        return "SESSION_TLS_CERT and SESSION_TLS_KEY go together"
    return ""


def create_app(manager: SessionManager, secret: str, *, request_handler=None):
    """The ASGI app. ``request_handler`` replaces the SmallWebRTC handler (tests)."""
    from fastapi import FastAPI, HTTPException, Request, WebSocket
    from fastapi.responses import JSONResponse, Response

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    owners: dict[str, object] = {}                        # pc_id -> RemoteSession
    state = {"handler": request_handler}

    def handler():
        if state["handler"] is None:
            from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequestHandler
            state["handler"] = SmallWebRTCRequestHandler(ice_servers=None)      # LAN only: host candidates, no STUN
        return state["handler"]

    def check(token: str) -> auth.Claims:
        try:
            return auth.verify_token(secret, token)
        except auth.AuthError as e:
            log.info("connection refused: %s", e.reason)
            raise HTTPException(status_code=401, detail="unauthorized") from None

    def owned(pc_id: str, claims: auth.Claims):
        session = owners.get(pc_id)
        if session is not None and session.closed.is_set():
            owners.pop(pc_id, None)
            session = None
        if session is None or session.claims.sub != claims.sub:
            raise HTTPException(status_code=404, detail="unknown connection")
        return session

    async def body_of(request: Request) -> dict:
        if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="too large")
        try:
            data = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="bad request") from None
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="bad request")
        return data

    def page(name: str, media: str) -> Response:
        return Response((STATIC / name).read_bytes(), media_type=media, headers=PAGE_HEADERS)

    @app.get("/")
    async def index():
        return page("index.html", "text/html; charset=utf-8")

    @app.get("/app.js")
    async def script():
        return page("app.js", "text/javascript; charset=utf-8")

    @app.get("/style.css")
    async def style():
        return page("style.css", "text/css; charset=utf-8")

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.post("/api/offer")
    async def offer(request: Request):
        claims = check(auth.bearer(request.headers.get("authorization")))
        data = await body_of(request)
        from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequest
        try:
            req = SmallWebRTCRequest.from_dict(dict(data))
        except TypeError:
            raise HTTPException(status_code=400, detail="bad request") from None
        if req.pc_id:                                         # renegotiation of a connection this client owns
            owned(req.pc_id, claims)
            return await handler().handle_web_request(req, _ignore)
        try:
            session = manager.admit(claims, "webrtc")
        except SessionRefused as e:
            return JSONResponse({"error": e.reason}, status_code=409)
        started: list[object] = []

        async def on_connection(connection) -> None:
            from pipecat.transports.base_transport import TransportParams
            from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
            from .session import OUT_RATE, SAMPLE_RATE
            params = TransportParams(audio_in_enabled=True, audio_out_enabled=True,
                                     audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=OUT_RATE)
            transport = SmallWebRTCTransport(connection, params)
            owners[connection.pc_id] = session
            started.append(manager.start(session, transport))

        try:
            answer = await handler().handle_web_request(req, on_connection)
        except Exception:                                    # noqa: BLE001
            await session.stop("offer_failed")
            manager.release(session)
            raise HTTPException(status_code=400, detail="offer failed") from None
        if not started:
            await session.stop("offer_failed")
            manager.release(session)
            raise HTTPException(status_code=500, detail="session did not start")
        return answer

    @app.patch("/api/offer")
    async def candidates(request: Request):
        claims = check(auth.bearer(request.headers.get("authorization")))
        data = await body_of(request)
        from pipecat.transports.smallwebrtc.request_handler import IceCandidate, SmallWebRTCPatchRequest
        try:
            pc_id = str(data["pc_id"])
            patch = SmallWebRTCPatchRequest(pc_id=pc_id, candidates=[
                IceCandidate(candidate=str(c.get("candidate", "")), sdp_mid=str(c.get("sdp_mid", "")),
                             sdp_mline_index=int(c.get("sdp_mline_index", 0)))
                for c in data.get("candidates", [])])
        except (KeyError, TypeError, ValueError, AttributeError):
            raise HTTPException(status_code=400, detail="bad request") from None
        owned(pc_id, claims)
        await handler().handle_patch_request(patch)
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        token = auth.bearer(websocket.headers.get("authorization")) or websocket.query_params.get("token", "")
        try:
            claims = auth.verify_token(secret, token)
        except auth.AuthError as e:
            log.info("websocket refused: %s", e.reason)
            await websocket.close(code=4401)
            return
        try:
            session = manager.admit(claims, "websocket")
        except SessionRefused:
            await websocket.close(code=4409)
            return
        from pipecat.serializers.protobuf import ProtobufFrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
        from .session import OUT_RATE, SAMPLE_RATE
        await websocket.accept()
        params = FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True,
                                        audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=OUT_RATE,
                                        serializer=ProtobufFrameSerializer())
        try:
            transport = FastAPIWebsocketTransport(websocket, params)
        except Exception:                                    # noqa: BLE001
            manager.release(session)
            await websocket.close(code=1011)
            return
        task = manager.start(session, transport)
        try:
            await asyncio.shield(task)                       # the endpoint's own cancellation must not cut the session
        except asyncio.CancelledError:
            session.detach_stop("connection_closed")        # no await here: the server may cancel every await now
            raise
        try:
            await websocket.close()
        except Exception:                                    # noqa: BLE001
            pass

    async def _ignore(_connection) -> None:
        return None

    app.state.owners = owners
    app.state.close = lambda: handler().close() if state["handler"] is not None else asyncio.sleep(0)
    return app


class SessionServer:
    """The uvicorn server and its manager, started and stopped with the engine."""

    def __init__(self, settings: Settings, manager: SessionManager, *, app=None) -> None:
        self.settings, self.manager = settings, manager
        self.app = app
        self._server = None
        self._task: asyncio.Task | None = None

    @property
    def url(self) -> str:
        host = self.settings.get("SESSION_HOST", DEFAULT_HOST)
        scheme = "https" if self.settings.get("SESSION_TLS_CERT") else "http"
        return f"{scheme}://{host}:{int(self.settings.num('SESSION_PORT', DEFAULT_PORT))}"

    async def start(self) -> None:
        import uvicorn
        if self.app is None:
            self.app = create_app(self.manager, self.settings.get("SESSION_TOKEN_SECRET"))
        config = uvicorn.Config(
            self.app, host=self.settings.get("SESSION_HOST", DEFAULT_HOST),
            port=int(self.settings.num("SESSION_PORT", DEFAULT_PORT)), log_level="warning", access_log=False,
            ssl_certfile=self.settings.get("SESSION_TLS_CERT") or None,
            ssl_keyfile=self.settings.get("SESSION_TLS_KEY") or None, lifespan="off")
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None
        self._task = asyncio.create_task(self._server.serve())
        for _ in range(100):
            if self._server.started or self._task.done():
                break
            await asyncio.sleep(0.05)
        if not self._server.started:
            await self.stop()
            raise RuntimeError("session server did not start")
        log.info("session server listening on %s", self.url)

    async def stop(self) -> None:
        await self.manager.close_all()
        if self.app is not None:
            try:
                await self.app.state.close()
            except Exception:                                # noqa: BLE001
                log.debug("webrtc handler close failed", exc_info=True)
        server, task, self._server, self._task = self._server, self._task, None, None
        if server is not None:
            server.should_exit = True
        if task is not None:
            try:
                await asyncio.wait_for(task, 5)
            except Exception:                                # noqa: BLE001
                task.cancel()


def build_server(settings: Settings, engine, *, transcribe=None) -> SessionServer | None:
    """The session server, or None when it is off or its settings are unsafe."""
    if not session_enabled(settings):
        return None
    problem = config_problem(settings)
    if problem:
        log.error("session server not started: %s", problem)
        return None
    if transcribe is None:
        from ..pipeline.room import _room_transcriber
        transcribe = _room_transcriber(engine)
        if transcribe is None:
            log.info("no local recogniser for remote sessions; they carry output and typed text only")
    return SessionServer(settings, SessionManager(settings, engine, transcribe=transcribe))


__all__ = ["SessionServer", "build_server", "config_problem", "create_app", "is_loopback", "session_enabled"]
