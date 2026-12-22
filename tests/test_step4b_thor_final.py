"""Unit tests for Step 4b: Ollama lifecycle, remote peripherals, Mapbox fix, doctor Thor probes, and UI cert/connections."""
from __future__ import annotations

import asyncio
import datetime
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cabin.config import Settings
from cabin.driver.connections import ConnectionsTab
from cabin.driver.sheet import DriverSheet
from cabin.nav.gps import GpsFeed, remote_gps_stream
from cabin.nav.mapbox_mcp import MapboxMCPClient
from cabin.ollama_lifecycle import OllamaLifecycleManager, configured_models
from cabin.peripherals import (
    PeripheralClient,
    cert_fingerprint_sha256,
    trust_cert_pem,
)
from cabin.peripherals import (
    create_app as create_peripheral_app,
)
from cabin.services.driveauth_bridge import VerifierBridge
from cabin.services.maps import Place
from cabin.vision.camera import Camera
from scripts import doctor

SECRET = "a_very_secret_test_token_key_with_32_plus_chars"


def _make_cfg(tmp_path: Path, **env: str) -> Settings:
    env_file = tmp_path / ".env"
    lines = [f"{k}={v}" for k, v in env.items()]
    env_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Settings(raw=dict(env))


# ── 1. OllamaLifecycleManager ──────────────────────────────────────────────


class _FakeOllamaAsyncClient:
    def __init__(self, *, fail_model: str = "") -> None:
        self.calls: list[tuple[str, str, int | str]] = []
        self.fail_model = fail_model

    async def generate(self, *, model: str, prompt: str = "", keep_alive: int | str = "5m"):
        if model == self.fail_model:
            raise RuntimeError("boom")
        self.calls.append(("generate", model, keep_alive))
        return {"done": True}

    async def embed(self, *, model: str, input: str = "", keep_alive: int | str = "5m"):
        if model == self.fail_model:
            raise RuntimeError("boom")
        self.calls.append(("embed", model, keep_alive))
        return {"embeddings": [[0.1, 0.2]]}


def test_configured_models_and_lifecycle_prewarm_unload(tmp_path: Path):
    cfg = _make_cfg(
        tmp_path,
        LLM_PROVIDER="ollama",
        LLM_MODEL="nemotron-3.5-lightning:latest",
        VISION_MODEL="gemma4:e4b",
        DECISION_MODEL="d3:4b",
        EMBEDDING_MODEL="embeddinggemma-2:latest",
        DSPY_ROUTER_ENABLED="1",
        OLLAMA_ROUTER_MODEL="bonsai-2:latest",
        DSPY_FIREWALL_ENABLED="1",
        OLLAMA_FIREWALL_MODEL="gemma4:e4b",  # duplicate of VISION_MODEL should dedup
        OLLAMA_KEEP_ALIVE="7m",
    )
    models = configured_models(cfg)
    assert models == [
        "nemotron-3.5-lightning:latest",
        "gemma4:e4b",
        "d3:4b",
        "embeddinggemma-2:latest",
        "bonsai-2:latest",
    ]

    async def run() -> None:
        fake = _FakeOllamaAsyncClient(fail_model="d3:4b")
        mgr = OllamaLifecycleManager(cfg, client=fake)
        mgr.start_background()
        warmed = await mgr._task  # type: ignore[misc]
        assert warmed["nemotron-3.5-lightning:latest"] is True
        assert warmed["embeddinggemma-2:latest"] is True
        assert warmed["d3:4b"] is False

        assert ("embed", "embeddinggemma-2:latest", "7m") in fake.calls
        assert ("generate", "nemotron-3.5-lightning:latest", "7m") in fake.calls

        await mgr.close()
        unload_calls = [c for c in fake.calls if c[2] == 0]
        assert len(unload_calls) == len(models) - 1  # d3:4b fails intentionally in fake client
        assert ("embed", "embeddinggemma-2:latest", 0) in unload_calls
        assert ("generate", "bonsai-2:latest", 0) in unload_calls

    asyncio.run(run())


def test_configured_models_empty_when_not_ollama(tmp_path: Path):
    cfg = _make_cfg(tmp_path, LLM_PROVIDER="openrouter", LLM_MODEL="nvidia/nemotron-3-super")
    assert configured_models(cfg) == []


# ── 2. Remote GPS Feed ──────────────────────────────────────────────────────


class _FakeGpsPeripheralProvider:
    def status(self):
        return {"gps": {"available": True}}

    def gps_fix(self):
        return {
            "lat": 37.3701,
            "lon": -121.9642,
            "speed_kmh": 45.0,
            "heading_deg": 88.0,
            "accuracy_m": 2.4,
            "fix_ok": True,
        }


def test_remote_gps_stream_and_feed_updates_vehicle(tmp_path: Path, monkeypatch):
    # ASGITransport intercepts HTTP only. Keep the fallback test off live sockets.
    def unavailable(*args, **kwargs):
        raise ConnectionRefusedError("WebSocket unavailable")

    monkeypatch.setattr("websockets.connect", unavailable)
    app = create_peripheral_app(provider=_FakeGpsPeripheralProvider(), secret=SECRET)
    transport = httpx.ASGITransport(app=app)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8770") as hc:
            pc = PeripheralClient("http://127.0.0.1:8770", SECRET, http_client=hc)
            # /ws/gps isn't handled by ASGITransport, so remote_gps_stream cleanly falls back to HTTP /api/gps
            async def read_one():
                async for fix in remote_gps_stream(pc, poll_s=0.0):
                    return fix
                return None

            first = await asyncio.wait_for(read_one(), timeout=2.0)
            assert first is not None
            assert pytest.approx(first.lat, abs=1e-4) == 37.3701
            assert pytest.approx(first.lon, abs=1e-4) == -121.9642
            assert pytest.approx(first.speed_mps, abs=1e-2) == 12.5
            assert pytest.approx(first.track, abs=1e-2) == 88.0

            cfg = _make_cfg(
                tmp_path,
                PERIPHERAL_MODE="remote",
                PERIPHERAL_URL="http://127.0.0.1:8770",
                SESSION_TOKEN_SECRET=SECRET,
                GPS_ENABLED="1",
            )
            vehicle = SimpleNamespace(
                lat=0.0,
                lon=0.0,
                speed_mps=0.0,
                speed_kmh=0.0,
                heading=0.0,
                place="",
                gear="P",
                fix_state="no_fix",
                gps_source="",
                gps_badge="",
                snapshot=dict,
            )
            events: list[dict] = []

            def emit(key: str, ev: dict) -> None:
                events.append((key, ev))

            feed = GpsFeed(cfg, vehicle, emit, peripheral_client=pc, sleep=lambda _s: asyncio.sleep(0))
            assert "peripheral" in feed._candidates

            async def one_cycle() -> None:
                task = asyncio.create_task(feed._consume("peripheral"))
                await asyncio.sleep(0.05)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            await one_cycle()
            assert pytest.approx(vehicle.lat, abs=1e-4) == 37.3701
            assert pytest.approx(vehicle.lon, abs=1e-4) == -121.9642

    asyncio.run(run())


# ── 3. Remote Camera Frame Fetch ───────────────────────────────────────────


def test_remote_camera_fetches_jpeg_on_demand(tmp_path: Path):
    img = Image.new("RGB", (32, 24), color=(12, 180, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    jpeg_bytes = buf.getvalue()

    class _RemoteCamProvider:
        def status(self):
            return {"camera": {"available": True}}

        def camera_frame_jpeg(self):
            return jpeg_bytes

    app = create_peripheral_app(provider=_RemoteCamProvider(), secret=SECRET)
    # Use FastAPI TestClient synchronously to fetch /api/camera/frame through the helper callback
    from fastapi.testclient import TestClient

    from cabin.server import auth

    tc = TestClient(app)

    def fetch_via_app() -> bytes | None:
        tok = auth.mint_token(SECRET, subject="cam-test")
        r = tc.get("/api/camera/frame", headers={"Authorization": f"Bearer {tok}"})
        r.raise_for_status()
        return r.content

    cam = Camera(
        by_id_dir=tmp_path / "no-v4l",
        fetch_jpeg_fn=fetch_via_app,
    )
    cam.start()
    try:
        frame = cam.latest()
        assert frame is not None
        assert frame.shape == (24, 32, 3)
        assert frame.dtype == np.uint8
        assert cam.ok is True
    finally:
        cam.stop()


# ── 4. Remote F455 FaceID Verifier Bridge ──────────────────────────────────


class _FakeFacePeripheralProvider:
    def status(self):
        return {"faceid": {"available": True, "ready": True}}

    def faceid_status(self):
        return {"available": True, "ready": True, "enrolled": ["driver-1"]}

    def faceid_authenticate(self, timeout_s: float = 5.0):
        _ = timeout_s
        return {
            "authenticated": True,
            "driver_id": "driver-1",
            "confidence": 0.98,
            "reason": "matched",
        }


def test_verifier_bridge_uses_remote_faceid_when_configured(tmp_path: Path):
    app = create_peripheral_app(provider=_FakeFacePeripheralProvider(), secret=SECRET)
    transport = httpx.ASGITransport(app=app)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8770") as hc:
            pc = PeripheralClient("http://127.0.0.1:8770", SECRET, http_client=hc)
            cfg = _make_cfg(
                tmp_path,
                PERIPHERAL_MODE="remote",
                PERIPHERAL_URL="http://127.0.0.1:8770",
                SESSION_TOKEN_SECRET=SECRET,
            )
            bridge = VerifierBridge(tmp_path, simulated=False, cfg=cfg, peripheral_client=pc)
            verifier = bridge.verifier_for("face", host=None)
            assert verifier is not None
            assert bridge.face_client() is not None
            res = await verifier.verify(3.0)
            assert res.success is True
            assert res.method == "face"
            assert res.driver_id == "driver-1"
            assert pytest.approx(res.confidence, abs=1e-3) == 0.98
            st = await bridge.face_client().status()
            assert st["ready"] is True

    asyncio.run(run())


# ── 5. MapboxMcpClient.search_poi uses Maps.search ─────────────────────────


def test_mapbox_mcp_search_poi_uses_maps_search(tmp_path: Path):
    class _FakeMaps:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple[float, float], int]] = []

        async def search(self, query: str, near: tuple[float, float], limit: int = 5):
            self.calls.append((query, near, limit))
            return [
                Place(
                    name="Fast Charge Hub",
                    address="123 Mission Blvd",
                    lat=37.54,
                    lon=-121.98,
                    category="charging",
                )
            ]

    cfg = _make_cfg(tmp_path)
    maps = _FakeMaps()
    client = MapboxMCPClient(cfg, None, maps)
    res = asyncio.run(client.search_poi("EV charger", lat=37.5, lon=-121.9, limit=3))
    assert maps.calls == [("EV charger", (37.5, -121.9), 3)]
    assert len(res) == 1
    assert res[0]["name"] == "Fast Charge Hub"
    assert res[0]["category"] == "charging"


# ── 6. nova doctor Thor Probes ─────────────────────────────────────────────


class _DocCfg:
    def __init__(self, vals: dict[str, str]) -> None:
        self._v = vals

    def get(self, k: str, default: str = "") -> str:
        return self._v.get(k, default)


def test_doctor_thor_ollama_cuda_stt_and_remote_peripherals(tmp_path: Path):
    secret_file = tmp_path / "key.txt"
    secret_file.write_text("ok", encoding="utf-8")

    cfg = _DocCfg(
        {
            "LLM_PROVIDER": "ollama",
            "LLM_MODEL": "nemotron-3.5-lightning:latest",
            "VISION_MODEL": "gemma4:e4b",
            "DECISION_MODEL": "d3:4b",
            "EMBEDDING_MODEL": "embeddinggemma-2:latest",
            "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            "STT_PROVIDER": "cuda_cohere",
            "CUDA_STT_URL": "http://127.0.0.1:8766",
            "PERIPHERAL_MODE": "remote",
            "PERIPHERAL_AUDIO": "remote",
            "PERIPHERAL_URL": "https://192.168.1.50:8770",
            "SESSION_TOKEN_SECRET": SECRET,
            "MAPBOX_ACCESS_TOKEN": "pk.test",
            "TTS_PROVIDER": "kokoro",
            "KOKORO_MODEL": str(secret_file),
            "KOKORO_VOICES": str(secret_file),
            "VAD_ENGINE": "silero",
        }
    )

    def fake_get_json(url: str, _timeout: float, _headers=None):
        if url.endswith("/api/tags"):
            return True, {
                "models": [
                    {"name": "nemotron-3.5-lightning:latest"},
                    {"name": "gemma4:e4b"},
                    {"name": "d3:4b"},
                    {"name": "embeddinggemma-2:latest"},
                ]
            }
        if url.endswith("/api/ps"):
            return True, {"models": [{"name": "nemotron-3.5-lightning:latest"}]}
        if url.endswith(":8766/healthz"):
            return True, {"ok": True, "default_model": "cuda_cohere"}
        if url.endswith("/api/peripherals/status"):
            return True, {
                "gps": {"available": True},
                "faceid": {"available": True},
                "camera": {"available": True},
                "audio": {"available": True},
            }
        return False, "unexpected url"

    ctx = doctor.Ctx(
        settings=cfg,
        home=tmp_path,
        run=lambda _argv, _t=4.0: "",
        read=lambda _path: "",
        glob=lambda _pat: [],
        devices=lambda _kind: ([], None),
        head=lambda _url, _t=3.0: (False, "offline"),
        get_json=fake_get_json,
    )

    checks = [
        *doctor.probe_mic(ctx),
        *doctor.probe_f455(ctx),
        *doctor.probe_gps(ctx),
        *doctor.probe_webcam(ctx),
        *doctor.probe_models(ctx),
        *doctor.probe_ollama(ctx),
        *doctor.probe_cuda_stt(ctx),
        *doctor.probe_peripheral_bridge(ctx),
        *doctor.probe_keys(ctx),
        *doctor.probe_network(ctx),
    ]
    by_name = {c.name: c for c in checks}
    assert by_name["mic"].state == "ok"
    assert by_name["F455 face camera"].state == "ok"
    assert by_name["GPS"].state == "ok"
    assert by_name["webcam"].state == "ok"
    assert by_name["model Parakeet"].state == "ok"
    assert by_name["Ollama"].state == "ok"
    assert by_name["CUDA STT"].state == "ok"
    assert by_name["peripheral bridge"].state == "ok"
    assert by_name["key OPENROUTER_API_KEY"].state == "ok"
    assert by_name["network"].state == "ok"
    assert doctor.exit_code([c for c in checks if c.name != "model Phonon"]) == 0


# ── 7. CA Bundle Helper + ConnectionsTab + DriverSheet UI Bridge ───────────


def _generate_self_signed_pem() -> str:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "pi-bridge.local")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode("ascii")


def test_cert_fingerprint_and_trust_bundle_merge(tmp_path: Path):
    pem = _generate_self_signed_pem()
    fp = cert_fingerprint_sha256(pem)
    parts = fp.split(":")
    assert len(parts) == 32
    assert all(len(p) == 2 for p in parts)

    sys_ca = tmp_path / "system-ca.crt"
    sys_ca.write_text("-----BEGIN CERTIFICATE-----\nSYSTEMCA\n-----END CERTIFICATE-----\n", encoding="utf-8")
    bundle = tmp_path / "nova-ca-bundle.crt"

    out1 = trust_cert_pem(pem, bundle_path=bundle, system_ca_path=sys_ca)
    text1 = out1.read_text(encoding="utf-8")
    assert "SYSTEMCA" in text1
    assert pem.strip() in text1

    # Idempotent second trust does not duplicate leaf cert
    out2 = trust_cert_pem(pem, bundle_path=bundle, system_ca_path=sys_ca)
    text2 = out2.read_text(encoding="utf-8")
    assert text2.count(pem.strip()) == 1


def test_connections_tab_trust_flow_and_driver_sheet_integration(tmp_path: Path):
    pem = _generate_self_signed_pem()
    fp = cert_fingerprint_sha256(pem)
    sys_ca = tmp_path / "sys.crt"
    sys_ca.write_text("SYSTEM_ROOT\n", encoding="utf-8")
    bundle = tmp_path / "ca-bundle.crt"

    cfg = _make_cfg(
        tmp_path,
        LLM_PROVIDER="ollama",
        LLM_MODEL="nemotron-3.5-lightning:latest",
        PERIPHERAL_MODE="remote",
        PERIPHERAL_URL="https://192.168.1.77:8770",
        SESSION_TOKEN_SECRET=SECRET,
    )
    published: list[dict] = []

    class _FakeFace:
        def state(self):
            return {"profiles": [], "count": 0, "link": None, "status": "unavailable"}

    class _FakeVoice:
        def state(self):
            return {"enrolled": False}

    class _FakeWallet:
        def state(self):
            return {"cards": []}

    class _FakeMemory:
        def summary(self):
            return {"facts": 0, "events": 0}

    class _FakeConsent:
        def state(self):
            return {}

    engine = SimpleNamespace(
        cfg=cfg,
        action_handlers={},
        state="idle",
        mic=None,
        payment=None,
        emit=lambda key, value: published.append((key, value)),
        change=None,
        face=_FakeFace(),
        voice=_FakeVoice(),
        wallet=_FakeWallet(),
        memory=_FakeMemory(),
        consent=_FakeConsent(),
        active_driver_id=lambda: None,
        driver_state=SimpleNamespace(current=dict),
    )

    state_holder = {"trusted": False}

    async def fake_probe_peripheral() -> dict:
        if not state_holder["trusted"]:
            return {
                "state": "warn",
                "detail": "Untrusted Pi TLS certificate",
                "url": cfg.get("PERIPHERAL_URL"),
                "mode": "remote",
                "audio_mode": "local",
                "tls_status": "untrusted",
                "pending_fingerprint": fp,
                "ca_bundle": cfg.get("PERIPHERAL_TLS_CA"),
                "devices": {"gps": "remote", "faceid": "remote", "camera": "remote", "audio": "local"},
            }
        return {
            "state": "ok",
            "detail": f"Connected ({cfg.get('PERIPHERAL_URL')})",
            "url": cfg.get("PERIPHERAL_URL"),
            "mode": "remote",
            "audio_mode": "local",
            "tls_status": "trusted",
            "pending_fingerprint": "",
            "ca_bundle": str(bundle),
            "devices": {"gps": "ok", "faceid": "ok", "camera": "ok", "audio": "local"},
        }

    def fake_trust(cert_pem: str) -> Path:
        p = trust_cert_pem(cert_pem, bundle_path=bundle, system_ca_path=sys_ca)
        state_holder["trusted"] = True
        return p

    sheet = DriverSheet(engine)
    sheet.connections = ConnectionsTab(
        engine,
        on_change=sheet._publish,
        probe_ollama_fn=lambda: asyncio.sleep(
            0, result={"state": "ok", "detail": "6 installed · 4 loaded", "loaded_models": ["gemma4:e4b"]}
        ),
        probe_stt_fn=lambda: asyncio.sleep(
            0, result={"state": "ok", "detail": "cuda_cohere @ :8766", "model": "cuda_cohere"}
        ),
        probe_peripheral_fn=fake_probe_peripheral,
        fetch_cert_fn=lambda _url: (pem, fp),
        trust_cert_fn=fake_trust,
        run_doctor_fn=lambda: [doctor.Check("Ollama", "ok", "4 loaded"), doctor.Check("CUDA STT", "ok", "ready")],
    )
    engine.action_handlers.update(sheet.connections.handlers())
    handlers = engine.action_handlers

    async def run() -> None:
        await handlers["driver_open"]({})
        await handlers["driver_tab"]({"tab": "models"})
        snap = sheet.snapshot()
        assert snap["tab"] == "models"
        assert snap["state"]["connections"]["peripheral"]["tls_status"] == "untrusted"
        assert snap["state"]["connections"]["peripheral"]["pending_fingerprint"] == fp

        await handlers["driver_conn_trust_cert"]({})
        snap2 = sheet.snapshot()
        assert cfg.get("PERIPHERAL_TLS_CA") == str(bundle)
        assert snap2["state"]["connections"]["peripheral"]["tls_status"] == "trusted"
        assert snap2["state"]["connections"]["peripheral"]["pending_fingerprint"] == ""
        assert snap2["state"]["connections"]["peripheral"]["devices"]["gps"] == "ok"

        await handlers["driver_conn_doctor"]({})
        snap3 = sheet.snapshot()
        assert snap3["state"]["connections"]["doctor_summary"] == "2 ok · 0 degraded · 0 missing"
        assert len(snap3["state"]["connections"]["doctor_checks"]) == 2
        assert json.loads(json.dumps(snap3))["state"]["connections"]["ollama"]["state"] == "ok"

    asyncio.run(run())
