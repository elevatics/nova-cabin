from cabin.config import Settings
from cabin.orchestration import toolset_router as tr
from cabin.orchestration.toolset_router import AutoToolsetCoordinator

ROUTING = {"domains": {"commerce": {"tools": ["order"]}, "navigation": {"tools": ["nav"]}, "vehicle": {"tools": ["ac"]}}}


class Eng:
    def __init__(self, provider):
        self.cfg = Settings({"LLM_PROVIDER": provider})


def _coord(monkeypatch):
    monkeypatch.setattr(tr, "load_compiled_instructions", lambda name: "route it")
    return AutoToolsetCoordinator(ROUTING)


def test_router_uses_trt_when_provider_trt(monkeypatch):
    coord = _coord(monkeypatch)
    calls = []

    def fake(cfg, messages, **kw):
        calls.append(kw)
        return {"domains": ["commerce", "bogus"]}

    monkeypatch.setattr(tr, "trt_chat_json_sync", fake)
    active = coord.active_domains("hmm what about that", engine=Eng("trt_edgellm"))
    assert "commerce" in active
    assert "bogus" not in active
    assert "navigation" not in active and "vehicle" not in active
    assert calls[0]["lane"] == "voice_rt"


def test_router_falls_back_to_all_domains_when_trt_fails(monkeypatch):
    coord = _coord(monkeypatch)
    monkeypatch.setattr(tr, "trt_chat_json_sync", lambda *a, **k: None)
    active = coord.active_domains("hmm what about that", engine=Eng("trt_edgellm"))
    assert {"commerce", "navigation", "vehicle"} <= active


def test_router_trt_not_called_for_ollama(monkeypatch):
    coord = _coord(monkeypatch)

    def boom(*a, **k):
        raise AssertionError("trt called")

    monkeypatch.setattr(tr, "trt_chat_json_sync", boom)
    monkeypatch.setattr(tr, "_ollama_route_domains", lambda *a: {"vehicle"})
    active = coord.active_domains("hmm what about that", engine=Eng("ollama"))
    assert "vehicle" in active and "commerce" not in active


def test_router_trt_disabled_by_flag(monkeypatch):
    coord = _coord(monkeypatch)
    monkeypatch.setattr(tr, "trt_chat_json_sync", lambda *a, **k: {"domains": ["commerce"]})
    eng = Eng("trt_edgellm")
    eng.cfg.set("DSPY_ROUTER_ENABLED", "false")
    assert {"commerce", "navigation", "vehicle"} <= coord.active_domains("hmm what about that", engine=eng)


def test_router_messages_match_ollama_prompt():
    msgs = tr._router_messages("sys", "u", "idle", {"b", "a"})
    assert msgs[1]["content"] == (
        'utterance: u\ncockpit_state: idle\navailable_domains: a, b\nReply as JSON with a "domains" string or list.'
    )
