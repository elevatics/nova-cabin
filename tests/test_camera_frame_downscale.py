"""Camera frame downscale on the peripheral daemon route and the client."""
from __future__ import annotations

import asyncio
import io

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from cabin.peripherals import PeripheralClient
from cabin.peripherals.daemon import create_app
from cabin.server import auth

SECRET = "s" * 40


def _jpeg(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 140, 200)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class _Provider:
    def __init__(self, jpg: bytes | None) -> None:
        self.jpg = jpg

    def camera_frame_jpeg(self) -> bytes | None:
        return self.jpg


def _get(jpg: bytes | None, query: str = ""):
    app = create_app(_Provider(jpg), SECRET, audio_enabled=False)
    hdr = {"Authorization": f"Bearer {auth.mint_token(SECRET, subject='t')}"}
    with TestClient(app) as tc:
        return tc.get(f"/api/camera/frame{query}", headers=hdr)


def _size(content: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(content)) as im:
        return im.size


def test_no_params_is_byte_identical() -> None:
    jpg = _jpeg(1920, 1080)
    r = _get(jpg)
    assert r.status_code == 200 and r.content == jpg


def test_max_w_downscales_keeping_aspect() -> None:
    jpg = _jpeg(1920, 1080)
    r = _get(jpg, "?max_w=640&q=75")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert _size(r.content) == (640, 360)
    assert len(r.content) < len(jpg) // 4


def test_never_upscales() -> None:
    r = _get(_jpeg(320, 180), "?max_w=1920")
    assert _size(r.content) == (320, 180)


def test_quality_only_reencodes_at_native_size() -> None:
    jpg = _jpeg(800, 450)
    r = _get(jpg, "?q=30")
    assert _size(r.content) == (800, 450) and r.content != jpg


def test_out_of_range_values_are_clamped() -> None:
    assert _size(_get(_jpeg(1920, 1080), "?max_w=10").content) == (160, 90)
    assert _size(_get(_jpeg(2400, 1350), "?max_w=5000").content)[0] == 1920
    assert _get(_jpeg(640, 360), "?q=1").status_code == 200
    assert _get(_jpeg(640, 360), "?q=999").status_code == 200


def test_non_integer_values_are_rejected() -> None:
    for query in ("?max_w=abc", "?q=1.5", "?max_w=", "?q=high"):
        assert _get(_jpeg(640, 360), query).status_code == 400


def test_downscale_requires_auth_and_keeps_unavailable_status() -> None:
    app = create_app(_Provider(None), SECRET, audio_enabled=False)
    hdr = {"Authorization": f"Bearer {auth.mint_token(SECRET, subject='t')}"}
    with TestClient(app) as tc:
        assert tc.get("/api/camera/frame?max_w=640").status_code == 401
        assert tc.get("/api/camera/frame?max_w=640", headers=hdr).status_code == 503


def test_undecodable_frame_with_downscale_is_unavailable() -> None:
    assert _get(b"not-a-jpeg", "?max_w=640").status_code == 503


def test_client_sends_params_only_when_given() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.query.decode())
        return httpx.Response(200, content=b"J")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = PeripheralClient("https://pi.test:8770", SECRET, http_client=http)
            assert await client.get_camera_frame() == b"J"
            assert await client.get_camera_frame(max_w=640, q=75) == b"J"
            assert await client.get_camera_frame(q=50) == b"J"

    asyncio.run(run())
    assert seen == ["", "max_w=640&q=75", "q=50"]


def test_missing_pillow_downscale_is_503_and_passthrough_unchanged(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    jpg = _jpeg(640, 480)
    resp = _get(jpg, "?max_w=320")
    assert resp.status_code == 503
    assert "pillow" in resp.json()["detail"].lower()
    plain = _get(jpg)
    assert plain.status_code == 200 and plain.content == jpg
