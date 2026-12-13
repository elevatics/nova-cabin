"""Unit tests for Step 4c live-rig fixes."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import socket
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from cabin.cli import _run_with_signal_forwarding
from cabin.config import Settings
from cabin.driver.google_tab import GoogleRow
from cabin.google import oauth
from cabin.google.account import GoogleAccount
from cabin.google.qr import make_qr_data_uri, make_qr_png_bytes
from cabin.google.tokens import TokenStore
from cabin.nav.gps import GpsFeed, remote_gps_stream
from cabin.ollama_lifecycle import OllamaLifecycleManager
from cabin.peripherals import (
    LocalPeripheralProvider,
    PeripheralClient,
)
from cabin.peripherals import (
    create_app as create_peripheral_app,
)
from cabin.pipeline.listener import build_listener
from cabin.pipeline.stt_cuda_service import CudaStreamingSTTService
from cabin.presence.identity import F455Identity
from cabin.providers.stt_cuda import CudaSTT
from cabin.services.driveauth_bridge import RemoteFaceClient

SECRET = "a_very_secret_test_token_key_with_32_plus_chars"


def _make_cfg(**env: str) -> Settings:
    return Settings(raw=dict(env))


# ── 1. Pi Daemon: live gpsd TPV/SKY, F455 USB probe, warm shared camera ─────


def test_parse_gpsd_line_and_live_loopback_gpsd():
    tpv = json.dumps({"class": "TPV", "mode": 3, "lat": 37.422, "lon": -122.084, "speed": 10.0, "track": 145.5, "eph": 2.8})
    sky = json.dumps({"class": "SKY", "uSat": 8, "nSat": 15})
    from cabin.peripherals.daemon import parse_gpsd_line

    p_tpv = parse_gpsd_line(tpv)
    assert p_tpv == {
        "class": "TPV",
        "fix_ok": True,
        "fix_mode": 3,
        "lat": 37.422,
        "lon": -122.084,
        "speed_kmh": 36.0,
        "heading_deg": 145.5,
        "accuracy_m": 2.8,
    }
    p_sky = parse_gpsd_line(sky)
    assert p_sky == {"class": "SKY", "satellites": 8, "satellites_total": 15}
    assert parse_gpsd_line(json.dumps({"class": "TPV", "mode": 1})) == {"class": "TPV", "fix_ok": False, "fix_mode": 1}

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _serve_gpsd():
        conn, _ = srv.accept()
        try:
            conn.recv(1024)
            conn.sendall((sky + "\n" + tpv + "\n").encode("utf-8"))
            time.sleep(0.5)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_serve_gpsd, daemon=True)
    t.start()

    prov = LocalPeripheralProvider(gpsd_host="127.0.0.1", gpsd_port=port, start_gpsd=True)
    try:
        deadline = time.monotonic() + 3.0
        fix = prov.gps_fix()
        while not fix["fix_ok"] and time.monotonic() < deadline:
            time.sleep(0.05)
            fix = prov.gps_fix()
        assert fix["fix_ok"] is True
        assert pytest.approx(fix["lat"], abs=1e-4) == 37.422
        assert pytest.approx(fix["lon"], abs=1e-4) == -122.084
        assert pytest.approx(fix["speed_kmh"], abs=0.1) == 36.0
        assert fix["satellites"] == 8
        assert fix["satellites_total"] == 15
        st = prov.status()
        assert st["gps"]["available"] is True
        assert st["gps"]["fix_ok"] is True
        assert "3D fix (8/15 sats)" in st["gps"]["detail"]
    finally:
        prov.close()


def test_f455_usb_probe_and_warm_camera_endpoints():
    opens: list[Any] = []
    releases: list[int] = []

    class _FakeCap:
        def __init__(self, src):
            self.src = src
            self.closed = False
            opens.append(src)

        def isOpened(self) -> bool:
            return not self.closed

        def read(self):
            return True, b"fake-jpeg-bytes"

        def release(self) -> None:
            self.closed = True
            releases.append(1)

    def f455_glob(pat: str) -> list[str]:
        return ["/dev/v4l/by-id/usb-Intel_Intel_F455-video-index0"] if "F45" in pat else []

    def cam_glob(pat: str) -> list[str]:
        return ["/dev/v4l/by-id/usb-Logi_Webcam_C920e-video-index0"] if "Logi" in pat else []

    prov = LocalPeripheralProvider(
        start_gpsd=False,
        f455_glob_fn=f455_glob,
        camera_glob_fn=cam_glob,
        video_capture_factory=_FakeCap,
        f455_sdk_probe=lambda: "",
    )
    app = create_peripheral_app(prov, SECRET)
    hdr = {}

    from cabin.server import auth

    hdr["Authorization"] = f"Bearer {auth.mint_token(SECRET, subject='step4c-test')}"

    with TestClient(app) as tc:
        st = tc.get("/api/peripherals/status", headers=hdr).json()
        assert st["faceid"]["available"] is True
        assert "F455 connected" in st["faceid"]["detail"]

        # Repeated frames reuse one warm VideoCapture without releasing between frames
        r1 = tc.get("/api/camera/frame", headers=hdr)
        r2 = tc.get("/api/camera/frame", headers=hdr)
        assert r1.status_code == 200 and r1.content == b"fake-jpeg-bytes"
        assert r2.status_code == 200 and r2.content == b"fake-jpeg-bytes"
        assert len(opens) == 1
        assert opens[0] == "/dev/v4l/by-id/usb-Logi_Webcam_C920e-video-index0"
        assert len(releases) == 0

        r_start = tc.post("/api/camera/start", headers=hdr)
        assert r_start.status_code == 200 and r_start.json()["active"] is True
        assert len(opens) == 1

        r_stop = tc.post("/api/camera/stop", headers=hdr)
        assert r_stop.status_code == 200 and r_stop.json()["active"] is False
        assert len(releases) >= 1


# ── 2. Persistent /ws/gps connection + watchdog immunity ───────────────────


def test_remote_gps_stream_persistent_ws_backoff_and_watchdog(tmp_path: Path):
    connect_calls: list[tuple[str, dict]] = []
    sleep_calls: list[float] = []

    class _FakeWs:
        def __init__(self, msgs: list[str]) -> None:
            self._msgs = list(msgs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._msgs:
                raise StopAsyncIteration
            return self._msgs.pop(0)

    def ws_connect(uri: str, **kw):
        connect_calls.append((uri, kw))
        if len(connect_calls) == 1:
            return _FakeWs(
                [
                    json.dumps({"type": "gps", "fix_ok": False}),  # heartbeat ignored cleanly
                    json.dumps({"type": "gps", "fix_ok": True, "lat": 37.5, "lon": -121.9, "speed_kmh": 18.0}),
                    json.dumps({"type": "gps", "fix_ok": True, "lat": 37.51, "lon": -121.91, "speed_kmh": 21.6}),
                ]
            )
        raise OSError("ws down")

    class _FailGpsClient:
        base_url = "https://192.168.1.50:8770"
        tls_ca = str(tmp_path / "ca.pem")

        def ws_url(self, p: str) -> str:
            return f"wss://192.168.1.50:8770{p}"

        def auth_headers(self) -> dict[str, str]:
            return {"Authorization": "Bearer tok"}

        async def get_gps(self):
            raise RuntimeError("http also down")

    # Write a minimal valid cert for ssl.create_default_context(cafile=...)
    from tests.test_step4b_thor_final import _generate_self_signed_pem

    (tmp_path / "ca.pem").write_text(_generate_self_signed_pem(), encoding="utf-8")

    async def fake_sleep(s: float) -> None:
        sleep_calls.append(s)

    async def run_backoff() -> None:
        client = _FailGpsClient()
        got = []
        stream = remote_gps_stream(
            client,  # type: ignore[arg-type]
            initial_backoff_s=1.0,
            max_backoff_s=4.0,
            ws_connect=ws_connect,
            sleep=fake_sleep,
        )
        # First two yields come from single persistent WS connection
        got.append(await anext(stream))
        got.append(await anext(stream))
        # Drain next attempts via custom sleep limit
        async def _check_sleep(s: float) -> None:
            sleep_calls.append(s)
            if len(sleep_calls) >= 3:
                raise asyncio.CancelledError

        stream2 = remote_gps_stream(
            client,  # type: ignore[arg-type]
            initial_backoff_s=1.0,
            max_backoff_s=4.0,
            ws_connect=lambda *_a, **_k: (_ for _ in ()).throw(OSError("down")),
            sleep=_check_sleep,
        )
        with pytest.raises(asyncio.CancelledError):
            await anext(stream2)
        assert sleep_calls == [1.0, 2.0, 4.0]
        assert len(connect_calls) == 1
        assert connect_calls[0][1].get("ssl") is not None
        assert pytest.approx(got[0].lat, abs=1e-4) == 37.5
        assert pytest.approx(got[1].lat, abs=1e-4) == 37.51

        # Watchdog immunity check
        cfg = _make_cfg(PERIPHERAL_MODE="remote", PERIPHERAL_URL="http://127.0.0.1:8770", GPS_FIX_TIMEOUT_S="1")
        v = SimpleNamespace(
            lat=0.0, lon=0.0, speed_mps=0.0, speed_kmh=0.0, heading=0.0,
            place="", gear="P", fix_state="no_fix", gps_source="", gps_badge="",
            snapshot=dict,
        )
        t_now = [0.0]
        feed = GpsFeed(cfg, v, lambda _k, _v: None, clock=lambda: t_now[0])
        cons = asyncio.create_task(asyncio.sleep(10))
        feed._cur_spec = "peripheral"
        feed._cons = cons
        t_now[0] = 5.0
        feed._tick()
        assert not cons.cancelled()
        cons.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cons

    asyncio.run(run_backoff())


# ── 3. RemoteFaceClient synchronous F455 Presence check ───────────────────


def test_remote_face_client_presence_sync_without_coroutine_warning():
    class _FaceProv:
        def faceid_status(self):
            return {"available": True, "backend": "f455"}

        def faceid_authenticate(self, timeout_s: float = 5.0):
            _ = timeout_s
            return {
                "authenticated": True,
                "driver_id": "driver-1",
                "confidence": 0.99,
                "spoof_detected": False,
                "available": True,
                "status": "Success",
                "reason": "matched",
            }

    app = create_peripheral_app(_FaceProv(), SECRET)
    tc = TestClient(app)
    pc = PeripheralClient("http://127.0.0.1:8770", SECRET)
    rc = RemoteFaceClient(pc, sync_client=tc)
    bridge = SimpleNamespace(face_client=lambda: rc)
    engine = SimpleNamespace(payment=SimpleNamespace(bridge=bridge), driver_sheet=None)

    ident = F455Identity(engine)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = asyncio.run(ident.check(2.0))

    assert res.matched is True
    assert res.user_id == "driver-1"
    assert res.available is True
    assert res.status == "Success"
    assert not [w for w in caught if "was never awaited" in str(w.message)]


# ── 4. True Streaming WS /ws/stt for CUDA STT & CudaStreamingSTTService ─────


def test_cuda_stt_ws_streaming_partials_final_and_http_fallback():
    sent_frames: list[Any] = []

    class _FakeSttWs:
        def __init__(self) -> None:
            self._rx_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def send(self, data: Any) -> None:
            sent_frames.append(data)
            if isinstance(data, (bytes, bytearray)):
                if sum(len(x) for x in sent_frames if isinstance(x, (bytes, bytearray))) >= 1600:
                    await self._rx_queue.put(json.dumps({"type": "partial", "text": "navigate"}))
            elif isinstance(data, str):
                msg = json.loads(data)
                if msg.get("type") == "finish":
                    await self._rx_queue.put(json.dumps({"type": "final", "text": "navigate home"}))
                    await self._rx_queue.put(None)

        async def close(self) -> None:
            await self._rx_queue.put(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self._rx_queue.get()
            if item is None:
                raise StopAsyncIteration
            return item

    async def fake_ws_connect(_uri: str, **_kw):
        return _FakeSttWs()

    partials: list[str] = []

    async def run() -> None:
        stt = CudaSTT("cuda_cohere", base_url="http://127.0.0.1:8766", ws_connect=fake_ws_connect)
        sess = stt.session(lambda txt: partials.append(txt))
        pcm = (np.ones(16000, dtype=np.int16) * 500).tobytes()
        await sess.feed(pcm[:1600])
        await sess.feed(pcm[1600:])
        final = await sess.finish()
        assert final == "navigate home"
        assert partials == ["navigate"]

        # Fallback to HTTP POST when WS cannot connect
        class _FallbackTransport(httpx.BaseTransport):
            def handle_request(self, request):
                assert str(request.url).endswith("/v1/audio/transcriptions")
                return httpx.Response(200, json={"text": "fallback ok"})

        async def broken_ws(_uri: str, **_kw):
            raise OSError("ws refused")

        hc = httpx.Client(transport=_FallbackTransport())
        stt_fb = CudaSTT("cuda_cohere", base_url="http://127.0.0.1:8766", http_client=hc, ws_connect=broken_ws)
        fb_sess = stt_fb.session(None)
        await fb_sess.feed(pcm)
        assert await fb_sess.finish() == "fallback ok"

        # CudaStreamingSTTService emits InterimTranscriptionFrame & TranscriptionFrame
        sent_frames.clear()
        pushed: list[Any] = []
        svc = CudaStreamingSTTService(stt, vocabulary=["Home"])

        async def _capture(frame, direction=FrameDirection.DOWNSTREAM):
            _ = direction
            pushed.append(frame)

        svc.push_frame = _capture  # type: ignore[method-assign]
        await svc.queue_frame(VADUserStartedSpeakingFrame())
        await svc.queue_frame(InputAudioRawFrame(audio=pcm[:1600], sample_rate=16000, num_channels=1))
        await svc.queue_frame(InputAudioRawFrame(audio=pcm[1600:], sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.05)
        await svc.queue_frame(VADUserStoppedSpeakingFrame())
        await svc._settle_tasks()
        assert any(isinstance(f, InterimTranscriptionFrame) and f.text == "navigate" for f in pushed)
        assert any(isinstance(f, TranscriptionFrame) and f.text == "navigate home" for f in pushed)

    asyncio.run(run())


def test_build_listener_selects_cuda_streaming_service():
    cfg = _make_cfg(STT_PROVIDER="cuda_cohere", CUDA_STT_URL="http://127.0.0.1:8766", VAD_ENGINE="silero")
    cuda_stt = CudaSTT("cuda_cohere", base_url="http://127.0.0.1:8766")
    dummy_engine = SimpleNamespace(wake_required=False, emit=lambda *_a: None, tools=SimpleNamespace(tools=[]))
    listener = build_listener(cfg, dummy_engine, stt_provider=cuda_stt)  # type: ignore[arg-type]
    assert listener is not None
    assert isinstance(listener.stt, CudaStreamingSTTService)


# ── 5. Ollama lifecycle (/v1/systemone + signals) & OAuth QR Relay ────────


def test_ollama_lifecycle_prewarms_d3_via_systemone_and_unloads():
    requests_seen: list[tuple[str, dict]] = []

    class _FakeTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            requests_seen.append((request.url.path, body))
            if request.url.path == "/api/generate" and "prompt" not in body and body.get("keep_alive") != 0:
                return httpx.Response(400, json={"error": "does not support generate"})
            return httpx.Response(200, json={"ok": True})

    cfg = _make_cfg(
        LLM_PROVIDER="ollama",
        LLM_MODEL="nemotron-3.5-lightning:latest",
        DECISION_MODEL="d3:4b",
        EMBEDDING_MODEL="embeddinggemma-2:latest",
        OLLAMA_BASE_URL="http://127.0.0.1:11434",
        OLLAMA_KEEP_ALIVE="5m",
    )

    async def run() -> None:
        async with httpx.AsyncClient(transport=_FakeTransport()) as hc:
            mgr = OllamaLifecycleManager(cfg, http_client=hc)
            res = await mgr.prewarm()
            assert res == {
                "nemotron-3.5-lightning:latest": True,
                "d3:4b": True,
                "embeddinggemma-2:latest": True,
            }
            assert ("/v1/systemone", {
                "model": "d3:4b",
                "state": "warmup",
                "questions": {"ready": {"type": "noul", "instructions": "Is the model warmed up?"}},
            }) in requests_seen
            assert ("/api/embed", {"model": "embeddinggemma-2:latest", "input": "warmup", "keep_alive": "5m"}) in requests_seen
            # d3:4b must never hit /api/generate during prewarm
            assert not any(p == "/api/generate" and b.get("model") == "d3:4b" and b.get("keep_alive") != 0 for p, b in requests_seen)

            unload_res = await mgr.unload()
            assert all(unload_res.values())
            assert ("/api/generate", {"model": "d3:4b", "keep_alive": 0}) in requests_seen
            assert ("/api/embed", {"model": "embeddinggemma-2:latest", "input": "", "keep_alive": 0}) in requests_seen

    asyncio.run(run())


def test_cli_run_forwards_sigterm_for_clean_exit(tmp_path: Path):
    flag_file = tmp_path / "clean_exit.txt"
    child_code = (
        "import signal, sys, time; from pathlib import Path; "
        "done = False\n"
        "def h(s, f):\n"
        f"    Path({str(flag_file)!r}).write_text('unloaded', encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "print('READY', flush=True)\n"
        "time.sleep(10)\n"
    )
    marker_script = tmp_path / "child.py"
    marker_script.write_text(child_code, encoding="utf-8")

    # Wait briefly on a separate thread then send SIGTERM to ourselves if on main thread; here call directly
    rc_box: list[int] = []

    def send_sig() -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            time.sleep(0.1)
            # Trigger _run_with_signal_forwarding handler path directly by signaling pid when child runs
            os.kill(os.getpid(), signal.SIGTERM)
            return

    if threading.current_thread() is threading.main_thread():
        t = threading.Thread(target=send_sig, daemon=True)
        t.start()
        rc = _run_with_signal_forwarding([sys.executable, str(marker_script)])
        t.join(timeout=2.0)
        rc_box.append(rc)
        assert rc_box[0] == 0
        assert flag_file.read_text(encoding="utf-8") == "unloaded"


def test_qr_encoder_roundtrip_with_opencv():
    for url in (
        "https://oauth-relay.example.com/s/short",
        "https://oauth-relay.example.com/s/550e8400-e29b-41d4-a716-446655440000?app=gmail&v=1",
    ):
        png = make_qr_png_bytes(url)
        arr = np.frombuffer(png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert img is not None
        decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
        assert decoded == url

        uri = make_qr_data_uri(url)
        assert uri.startswith("data:image/png;base64,")
        assert base64.b64decode(uri.split(",", 1)[1]) == png


def test_open_oauth_browser_modes(monkeypatch: pytest.MonkeyPatch):
    assert oauth.open_oauth_browser("https://example.com", "none") is False
    assert oauth.open_oauth_browser("https://example.com", "off") is False

    launched: list[list[str]] = []
    monkeypatch.setattr("cabin.google.oauth.shutil.which", lambda cmd: f"/usr/bin/{cmd}" if cmd == "my-browser" else None)

    class _FakeWeb:
        @staticmethod
        def open(_url: str) -> bool:
            return False

    monkeypatch.setattr("cabin.google.oauth.webbrowser.get", lambda _name: _FakeWeb())
    monkeypatch.setattr(
        "cabin.google.oauth.subprocess.Popen",
        lambda args, **_kw: launched.append(args),
    )
    assert oauth.open_oauth_browser("https://example.com/auth", "my-browser --incognito") is True
    assert launched == [["/usr/bin/my-browser", "--incognito", "https://example.com/auth"]]


def test_google_account_and_google_row_qr_relay_flow(tmp_path: Path):
    relay = "https://oauth-relay.example.com"
    callback = f"{relay}/callback"
    poll_count = {"n": 0}
    seen_token_req: dict[str, str] = {}

    class _RelayAndGoogleTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if u == f"{relay}/api/session":
                body = json.loads(request.content.decode("utf-8"))
                assert "https://accounts.google.com/o/oauth2/v2/auth" in body["auth_url"]
                assert body["app_label"] in ("Gmail", "Drive")
                return httpx.Response(
                    200,
                    json={
                        "session_id": "sess-123",
                        "poll_secret": "secret-xyz",
                        "qr_url": f"{relay}/s/sess-123",
                        "callback_url": callback,
                    },
                )
            if u == f"{relay}/api/poll/sess-123":
                assert request.headers.get("authorization") == "Bearer secret-xyz"
                poll_count["n"] += 1
                if poll_count["n"] == 1:
                    return httpx.Response(200, json={"status": "pending"})
                return httpx.Response(200, json={"status": "done", "code": "auth-code-99"})
            if u == oauth.TOKEN_URL:
                from urllib.parse import parse_qs

                form = {k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()}
                seen_token_req.update(form)
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ya29.test",
                        "refresh_token": "1//refresh-test",
                        "expires_in": 3600,
                        "scope": " ".join(oauth.union_scopes(oauth.scopes_for("gmail"), oauth.scopes_for("drive"))),
                    },
                )
            if u == oauth.USERINFO_URL:
                return httpx.Response(200, json={"email": "driver@example.com"})
            return httpx.Response(404, json={"error": "not_found"})

    cfg = _make_cfg(
        GOOGLE_OAUTH_CLIENT_ID="cid-123",
        GOOGLE_OAUTH_CLIENT_SECRET="csec-456",
        GOOGLE_OAUTH_RELAY_URL=relay,
        OAUTH_BROWSER="none",
    )

    async def run() -> None:
        # Speed up polling in test
        orig_poll = oauth.poll_relay_session

        async def fast_poll(http, relay_url, **kw):
            kw["interval_s"] = 0.01
            return await orig_poll(http, relay_url, **kw)

        async with httpx.AsyncClient(transport=_RelayAndGoogleTransport()) as hc:
            store = TokenStore(tmp_path / "tokens")
            acct = GoogleAccount(cfg, hc, store=store)
            challenges: list[dict[str, str]] = []

            # Patch poll interval safely via monkey-free wrapper on oauth inside module temporarily
            saved = oauth.poll_relay_session
            oauth.poll_relay_session = fast_poll  # type: ignore[assignment]
            try:
                engine = SimpleNamespace(google=acct)
                changes = []
                row = GoogleRow(engine, lambda: changes.append(row.state("p1")))
                await row.connect({"id": "p1", "service": "gmail"})
                assert row._task is not None
                await row._task
            finally:
                oauth.poll_relay_session = saved  # type: ignore[assignment]

            # During connect, challenges must have emitted scannable qr_url & qr_image
            st_after = row.state("p1")
            assert st_after["connected"] is True
            assert st_after["qr_url"] == ""
            assert st_after["qr_image"] == ""
            assert st_after["services"]["gmail"]["granted"] is True
            assert seen_token_req["code"] == "auth-code-99"
            assert seen_token_req["redirect_uri"] == callback
            assert len(seen_token_req["code_verifier"]) >= 40
            assert any(s.get("qr_url") == f"{relay}/s/sess-123" and s.get("qr_image", "").startswith("data:image/png;base64,") for s in changes)

            # Direct connect(via="phone") also works when relay is configured
            poll_count["n"] = 0
            oauth.poll_relay_session = fast_poll  # type: ignore[assignment]
            try:
                res2 = await acct.connect("p1", via="phone", service="drive", on_auth_challenge=lambda c: challenges.append(c))
            finally:
                oauth.poll_relay_session = saved  # type: ignore[assignment]
            assert res2["connected"] is True
            assert challenges and challenges[0]["qr_url"] == f"{relay}/s/sess-123"

    asyncio.run(run())
