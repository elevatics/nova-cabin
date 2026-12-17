import time

import httpx

from cabin.config import Settings
from cabin.trt_broker import oneshot
from cabin.trt_broker.oneshot import ROUTER_SCHEMA, trt_chat_json_sync
from cabin.trt_broker.openai_transport import shared_trt_http_client


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://nova-trt/v1")


def test_oneshot_sends_guided_json_and_parses(monkeypatch):
    seen = {}

    def handler(request):
        import json
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"domains":["navigation"]}'}}]})

    def fake_client(sock, lane="voice_rt"):
        seen["key"] = (sock, lane)
        return _client(handler)

    monkeypatch.setattr(oneshot, "shared_trt_http_client", fake_client)
    cfg = Settings({"TRT_DAEMON_SOCK": "/tmp/none.sock"})
    out = trt_chat_json_sync(cfg, [{"role": "user", "content": "x"}], schema=ROUTER_SCHEMA, lane="omni_interactive")
    assert out == {"domains": ["navigation"]}
    body = seen["body"]
    assert body["model"] == "router"
    assert body["guided_decoding"] == {"json_schema": ROUTER_SCHEMA, "jump_forward": True}
    assert body["stream"] is False
    assert body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" not in body
    assert seen["key"] == ("/tmp/none.sock", "omni_interactive")


def test_oneshot_returns_none_on_bad_reply(monkeypatch):
    monkeypatch.setattr(
        oneshot, "shared_trt_http_client",
        lambda sock, lane="voice_rt": _client(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "nope"}}]})),
    )
    assert trt_chat_json_sync(Settings({}), [], schema=ROUTER_SCHEMA) is None


def test_oneshot_returns_none_when_daemon_down(tmp_path):
    assert oneshot.shared_trt_http_client is shared_trt_http_client
    cfg = Settings({"TRT_DAEMON_SOCK": str(tmp_path / "absent.sock")})
    t0 = time.monotonic()
    assert trt_chat_json_sync(cfg, [{"role": "user", "content": "x"}], schema=ROUTER_SCHEMA) is None
    assert time.monotonic() - t0 < 2.0
