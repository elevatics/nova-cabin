"""Settings from .env (no external dependency) with process-env override."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def models_dir() -> Path:
    """Folder for nova-cabin's own model files; not created here."""
    explicit = os.environ.get("NOVA_MODEL_HOME")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "nova-cabin" / "models"

# Names read from the process environment even when .env does not list them.
ENV_KEYS = ("VEHICLE_POWERTRAIN", "TALK_MODE", "AIC_SDK_LICENSE", "AIC_MODEL_DIR", "AIC_VAD_MODEL", "AIC_ENHANCE_MODEL",
            "AIC_ENHANCEMENT_LEVEL", "AIC_TYTO_ENABLED", "VAD_ENGINE", "VAD_ENHANCE", "DRIVER_BARGE_GATE", "ENHANCE_ENGINE", "CAMERA_PUSH",
            "PHONON_FIRST_CHUNK_MS",
            "VAD_MIN_VOLUME", "VOICE_PIPELINE", "LLM_PIPELINE",
            "STT_FALLBACK_BACKLOG_MS", "STT_FINAL_TIMEOUT_MS", "STT_FALLBACK_THERMAL_LEVEL", "LISTENER_WATCHDOG_S", "PARAKEET_PARTIALS", "SPEAKER_TAG",
            "SPEAKER_TAG_DRIVER_MIN", "SPEAKER_TAG_PASSENGER_MAX", "SPEAKER_GATE", "SPEAKER_GATE_MIN_SCORE",
            "MAPBOX_SECRET_TOKEN", "MAPBOX_MCP_URL", "MAPBOX_MCP_CMD", "AUTO_TOOLSET_ROUTING",
            "LIVEKIT_ROOM_ENABLED", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_ROOM",
            "LIVEKIT_WAKE_REQUIRED", "SESSION_SERVER_ENABLED", "SESSION_HOST", "SESSION_PORT", "SESSION_TOKEN_SECRET",
            "SESSION_TLS_CERT", "SESSION_TLS_KEY", "SESSION_IDLE_TIMEOUT_S", "SESSION_WAKE_REQUIRED", "AGENT_TIMEOUT_S", "AGENT_JOB_TIMEOUT_S", "AGENT_JOB_AGENTS",
            "AGENT_JOB_ANNOUNCE", "FLOWS_ENABLED", "STRIPE_SECRET_KEY", "TWILIO_ACCOUNT_SID",
            "TWILIO_VERIFY_SERVICE_SID", "TWILIO_API_KEY_SID", "TWILIO_API_KEY_SECRET", "DRIVER_PHONE",
            "OTEL_ENABLED", "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_SERVICE_NAME", "MLFLOW_EXPERIMENT_ID",
            "FINCHVOX_ENDPOINT", "FILLER_AFTER_MS", "BARGE_VERIFY_S", "LLM_FALLBACK_MODELS",
            "OLLAMA_KEEP_ALIVE", "OLLAMA_THINK", "OLLAMA_NUM_CTX", "DEEP_THINK", "VLM_BACKEND",
            "DEEP_COORDINATOR_MODEL", "DEEP_SUBAGENT_MODEL", "DEEP_RESEARCH_MODEL", "AGENT_HARNESS",
            "SHUTDOWN_CLOSER_TIMEOUT_S", "OLLAMA_UNLOAD_TIMEOUT_S", "SESSION_DIGEST", "KNOWLEDGE_DIR",
            "CUDA_COHERE_MODEL", "CUDA_NEMOTRON_MODEL", "CUDA_STT_URL", "CUDA_TTS_URL", "TTS_PROVIDER",
            "PHONON_VOICE", "KOKORO_MODEL", "KOKORO_VOICES", "AIC_SHORT_NOISE_GUARD_S",
            "OLLAMA_ROUTER_MODEL", "OLLAMA_FIREWALL_MODEL", "DSPY_ROUTER_ENABLED", "DSPY_FIREWALL_ENABLED",
            "PERIPHERAL_MODE", "PERIPHERAL_URL", "PERIPHERAL_AUDIO", "PERIPHERAL_HOST", "PERIPHERAL_PORT",
            "PERIPHERAL_TLS_CERT", "PERIPHERAL_TLS_KEY", "PERIPHERAL_TLS_CA",
            "TRT_DAEMON_SOCK", "TRT_EDGE_CACHE", "TRT_MODEL", "TRT_ROLES", "TRT_MAIN_MODEL", "TRT_MAIN_DRAFT", "THOR_SSH_TARGET",
            "TRT_MAIN_BATCH", "TRT_MAIN_MAX_INPUT_LEN", "TRT_MAIN_MAX_KV", "TRT_MAIN_SPEC_METHOD", "TRT_MAIN_DRAFT_TOP_K", "TRT_MAIN_VERIFY_TOKENS", "TRT_MAIN_PREEMPTION", "TRT_MAIN_CACHE_SNAPSHOTS",
            "MEMORY_RESUME_MINUTES", "MEMORY_RESUME_HOURS", "MEMORY_RESUME_TURNS",
            "TRT_VLM_MODEL", "TRT_ROUTER_MODEL", "TRT_THERMAL_LIMIT_C", "TRT_CACHE_MAX_GB", "TRT_THINK",
            "TRT_INTERACTIVE_HOLD", "TRT_INTERACTIVE_HOLD_MAX_MS", "TRT_OC_HOLD_S", "TRT_BG_COOLDOWN_MS",
            "TRT_VOICE_HINT_TTL_MS", "PROMPT_STATIC_PREFIX", "PROMPT_PRIMER",
            "TRT_FIREWALL_LANE", "TOOL_RESULT_KEEP_CHARS", "TRT_TTS_MODEL", "TRT_TTS_SPEAKER", "TTS_FALLBACK_FIRST_AUDIO_S")

PROVIDERS = {
    #            base_url                                                key env              model env
    "openrouter": ("https://openrouter.ai/api/v1",                      "OPENROUTER_API_KEY", "OPENROUTER_MODEL"),
    "openai":     (None,                                                "OPENAI_API_KEY",     "OPENAI_MODEL"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "GEMINI_MODEL"),
    "xai":        ("https://api.x.ai/v1",                               "XAI_API_KEY",        "XAI_MODEL"),
    "anthropic":  ("https://api.anthropic.com/v1",                      "ANTHROPIC_API_KEY",  "ANTHROPIC_MODEL"),
    "groq":       ("https://api.groq.com/openai/v1",                    "GROQ_API_KEY",       "GROQ_MODEL"),
    "ollama":     ("http://127.0.0.1:11434/v1",                         "OLLAMA_API_KEY",     "OLLAMA_MODEL"),
    "trt_edgellm": ("http://nova-trt/v1",                               "TRT_API_KEY",        "TRT_MODEL"),
}
DEFAULT_FALLBACK_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_OLLAMA_MODEL = "qwen4:latest"
PROVIDER_LABEL = {"openrouter": "OpenRouter", "openai": "OpenAI", "gemini": "Gemini",
                  "xai": "Grok", "anthropic": "Claude", "groq": "Groq", "ollama": "Ollama",
                  "trt_edgellm": "TensorRT Edge-LLM"}


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v and v[0] in "\"'":
            q = v[0]
            end = v.find(q, 1)
            if end != -1 and (end == len(v) - 1 or v[end + 1 :].lstrip().startswith("#")):
                v = v[1:end]
            else:
                v = v.split(" #", 1)[0].split("\t#", 1)[0].strip()
        elif v.startswith("#"):
            v = ""                                  # empty value followed by a comment
        else:
            v = v.split(" #", 1)[0].split("\t#", 1)[0].strip()
        out[k.strip()] = v
    return out


def _vault_secrets(root: Path) -> dict[str, str]:
    """The secrets in ``root/.env.vault``; empty, with one error logged, when the vault cannot be opened."""
    from . import vault
    try:
        return {k: v for k, v in vault.read(vault.vault_path(root)).items() if v}
    except vault.VaultError as e:
        if str(e) not in _VAULT_WARNED:
            _VAULT_WARNED.add(str(e))
            logging.getLogger("vault").error("secrets unavailable: %s", e)
        return {}


_VAULT_WARNED: set[str] = set()


@dataclass
class Settings:
    raw: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, env_file: Path | None = None) -> Settings:
        env = env_file or ROOT / ".env"
        data = load_dotenv(env)
        data.update(_vault_secrets(env.parent))  # secrets decrypted into memory only
        for k, v in os.environ.items():          # real env wins
            if k in data or k in ENV_KEYS or k.endswith(("_API_KEY", "_TOKEN", "_MODEL", "_PROVIDER", "_URL")):
                data[k] = v
        return cls(data)

    # ── typed accessors ──
    def get(self, key: str, default: str = "") -> str:
        v = self.raw.get(key, "")
        return v if v != "" else default

    def set(self, key: str, value: str | None) -> None:
        """Change one value in memory only; ``None`` or an empty string removes it."""
        if value:
            self.raw[key] = value
        else:
            self.raw.pop(key, None)

    def num(self, key: str, default: float) -> float:
        try:
            return float(self.get(key, str(default)))
        except ValueError:
            return default

    def flag(self, key: str, default: bool = False) -> bool:
        return self.get(key, "true" if default else "false").lower() in ("1", "true", "yes", "on")

    # ── Ollama helpers ──
    def ollama_base_url(self) -> str:
        """Native Ollama host URL (without trailing ``/`` or ``/v1``)."""
        raw = self.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
        if raw.endswith("/v1"):
            raw = raw[:-3].rstrip("/")
        return raw or "http://127.0.0.1:11434"

    def ollama_keep_alive(self) -> int | str:
        raw = self.get("OLLAMA_KEEP_ALIVE", "-1").strip()
        try:
            return int(raw)
        except ValueError:
            return raw or -1

    def ollama_think(self, key: str = "OLLAMA_THINK", default: bool = False) -> bool | str:
        raw = self.get(key).strip().lower()
        if not raw:
            return default
        if raw in ("off", "false", "0", "no", "none"):
            return False
        if raw in ("on", "true", "1", "yes"):
            return True
        return raw

    # ── TensorRT Edge-LLM daemon ──
    def trt_daemon_sock(self) -> str:
        """Unix socket of the TRT daemon: ``TRT_DAEMON_SOCK``, else ``$XDG_RUNTIME_DIR``, else ``/run/user/<uid>``."""
        explicit = self.get("TRT_DAEMON_SOCK")
        if explicit:
            return os.path.expanduser(explicit)
        runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        return str(Path(runtime) / "nova-trt.sock")

    def trt_cache_dir(self) -> str:
        """Engine and model cache for the TRT daemon: ``TRT_EDGE_CACHE``, else ``<models_dir>/trt-edgellm``."""
        explicit = self.get("TRT_EDGE_CACHE")
        return os.path.expanduser(explicit) if explicit else str(models_dir() / "trt-edgellm")

    # ── LLM ──
    def llm(self) -> dict | None:
        pref = self.get("LLM_PROVIDER", "openrouter").lower()
        order = [pref] + [p for p in PROVIDERS if p != pref]
        for p in order:
            if p not in PROVIDERS:
                continue
            base, key_env, model_env = PROVIDERS[p]
            if p == "trt_edgellm":
                if pref != "trt_edgellm":
                    continue
                model = self.get("LLM_MODEL") or self.get(model_env) or "main"
                return {"provider": p, "label": PROVIDER_LABEL[p], "base_url": base,
                        "api_key": "local", "model": model, "socket": self.trt_daemon_sock(),
                        "temperature": self.get("LLM_TEMPERATURE") or "0",
                        "reasoning_effort": self.get("LLM_REASONING_EFFORT"),
                        "fallbacks": []}
            if p == "ollama":
                explicit = (pref == "ollama" or self.get("OLLAMA_MODEL")
                            or self.get("OLLAMA_BASE_URL") or self.get("OLLAMA_API_KEY"))
                if not explicit:
                    continue
                native_base = self.ollama_base_url()
                base = f"{native_base}/v1"
                key = self.get(key_env) or "ollama"
                model = (self.get("LLM_MODEL") if p == pref and self.get("LLM_MODEL")
                         else self.get(model_env)) or DEFAULT_OLLAMA_MODEL
                return {"provider": p, "label": PROVIDER_LABEL[p], "base_url": base.rstrip("/"),
                        "ollama_base_url": native_base, "api_key": key, "model": model,
                        "temperature": self.get("LLM_TEMPERATURE"),
                        "reasoning_effort": self.get("LLM_REASONING_EFFORT"),
                        "keep_alive": self.ollama_keep_alive(),
                        "think": self.ollama_think(),
                        "fallbacks": []}
            key = self.get(key_env)
            if not key:
                continue
            if p == "openai":
                base = self.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            model = self.get("LLM_MODEL") if p == pref and self.get("LLM_MODEL") else self.get(model_env)
            return {"provider": p, "label": PROVIDER_LABEL[p], "base_url": base.rstrip("/"),
                    "api_key": key, "model": model,
                    "temperature": self.get("LLM_TEMPERATURE"),
                    "reasoning_effort": self.get("LLM_REASONING_EFFORT"),
                    "fallbacks": self.fallback_models(p)}

    def fallback_models(self, provider: str) -> list[str]:
        """Models OpenRouter may serve when the primary fails before streaming: ``LLM_FALLBACK_MODELS`` (comma
        list, empty for none), else one default. Other providers have no such routing and get none."""
        if provider != "openrouter":
            return []
        raw = self.raw.get("LLM_FALLBACK_MODELS")
        if raw is None:
            return [DEFAULT_FALLBACK_MODEL]
        return [m.strip() for m in raw.split(",") if m.strip()]
        return None

    def nemotron(self) -> dict | None:
        """Streaming Nemotron ASR settings, or None when no model path is configured."""
        model = self.get("NEMOTRON_MODEL")
        if not model:
            return None
        return {"model_path": model, "library": self.get("TRANSCRIBE_LIBRARY"),
                "n_threads": int(self.num("NEMOTRON_THREADS", 2)),
                "language": self.get("NEMOTRON_LANGUAGE", "en-US")}

    def stt_fallback(self) -> dict:
        """When the Pipecat listener hands a turn to the fallback recogniser, and when it gives up on itself."""
        return {"backlog_ms": self.num("STT_FALLBACK_BACKLOG_MS", 1000),
                "final_timeout_s": self.num("STT_FINAL_TIMEOUT_MS", 600) / 1000,
                "thermal_level": int(self.num("STT_FALLBACK_THERMAL_LEVEL", 3)),
                "watchdog_s": self.num("LISTENER_WATCHDOG_S", 5),
                "parakeet_partials": self.get("PARAKEET_PARTIALS", "off").lower()}

    def stt_cuda(self) -> dict[str, str]:
        """CUDA STT model identifiers and short-noise threshold for Jetson Thor."""
        return {
            "provider": self.get("STT_PROVIDER", "auto").strip().lower(),
            "cohere_model": self.get("CUDA_COHERE_MODEL", "CohereLabs/cohere-transcribe-2.0-nano"),
            "nemotron_model": self.get("CUDA_NEMOTRON_MODEL", "nvidia/nemotron-speech-streaming-en-0.6b"),
        }

    @property
    def metric(self) -> bool:
        return self.get("UNITS", "imperial").lower() == "metric"

    def summary(self) -> dict[str, str]:
        llm = self.llm()
        return {"llm": f"{llm['label']} · {llm['model']}" if llm else "none"}
