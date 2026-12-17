"""trt_edgellm provider: selection, model precedence, socket and cache paths, PII bypass."""
import os

from cabin.config import Settings
from cabin.guard.egress import bypass_pii_for_endpoint


def settings_with(tmp_path, **env):
    return Settings(dict(env))


def test_trt_provider_selected_only_when_asked(tmp_path, monkeypatch):
    cfg = settings_with(tmp_path, LLM_PROVIDER="trt_edgellm")
    conf = cfg.llm()
    assert conf["provider"] == "trt_edgellm" and conf["label"] == "TensorRT Edge-LLM"
    assert conf["base_url"] == "http://nova-trt/v1" and conf["model"] == "main" and conf["fallbacks"] == []
    assert conf["socket"] == cfg.trt_daemon_sock()


def test_trt_never_used_as_fallback(tmp_path):
    cfg = settings_with(tmp_path, LLM_PROVIDER="openrouter", OPENROUTER_API_KEY="", TRT_MODEL="main")
    conf = cfg.llm()
    assert conf is None or conf["provider"] != "trt_edgellm"


def test_trt_model_precedence(tmp_path):
    assert settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", TRT_MODEL="router").llm()["model"] == "router"
    assert settings_with(tmp_path, LLM_PROVIDER="trt_edgellm", TRT_MODEL="router", LLM_MODEL="vlm").llm()["model"] == "vlm"


def test_socket_path_order(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "rt"))
    assert settings_with(tmp_path).trt_daemon_sock() == str(tmp_path / "rt" / "nova-trt.sock")
    assert settings_with(tmp_path, TRT_DAEMON_SOCK="/x/y.sock").trt_daemon_sock() == "/x/y.sock"
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    assert settings_with(tmp_path).trt_daemon_sock() == f"/run/user/{os.getuid()}/nova-trt.sock"


def test_cache_dir_default_and_override(tmp_path):
    assert settings_with(tmp_path).trt_cache_dir().endswith("nova-cabin/models/trt-edgellm")
    assert settings_with(tmp_path, TRT_EDGE_CACHE="~/c").trt_cache_dir() == os.path.expanduser("~/c")


def test_pii_bypass_for_trt():
    assert bypass_pii_for_endpoint("trt_edgellm", "http://nova-trt/v1") is True
    assert bypass_pii_for_endpoint("openrouter", "https://openrouter.ai/api/v1") is False


def test_process_environment_overrides_daemon_gate_settings(tmp_path, monkeypatch):
    env_file = tmp_path / "min.env"
    env_file.write_text("LLM_PROVIDER=trt_edgellm\n")
    monkeypatch.setenv("TRT_BG_COOLDOWN_MS", "0")
    monkeypatch.setenv("TRT_VOICE_HINT_TTL_MS", "2500")
    cfg = Settings.load(env_file)
    assert cfg.get("TRT_BG_COOLDOWN_MS") == "0"
    assert cfg.get("TRT_VOICE_HINT_TTL_MS") == "2500"
