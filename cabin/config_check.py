"""Value-free validation of the two cockpit profiles."""
import re
from pathlib import Path
from urllib.parse import urlsplit

from . import config, vault


def check(env: Path, *, seal=False, demo_keys=False, offline=False) -> int:
    if env.is_symlink() or not env.is_file():
        print("Missing or unsafe configuration file")
        return 1
    try:
        seen = set()
        for n, line in enumerate(env.read_text().splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            key, sep, _ = line.partition("=")
            if not sep or not re.fullmatch(r"[A-Za-z_]\w*", key.strip()) or key.strip() in seen:
                print(f"Invalid or duplicate assignment on line {n}")
                return 1
            seen.add(key.strip())
        if seal:
            env.chmod(0o600)
            vault.seal(env)
        raw = config.load_dotenv(env)
        private = vault.vault_path(env.parent)
        saved = vault.read(private) if private.exists() else {}
        errors = []
        if env.stat().st_mode & 0o777 != 0o600:
            errors.append(".env permissions")
        if any(v and vault.is_secret(k) for k, v in raw.items()):
            errors.append("unsealed credentials")
        for key, allowed in {
            "LLM_PROVIDER": {"trt_edgellm"}, "STT_PROVIDER": {"cuda_cohere"},
            "TTS_PROVIDER": {"phonon", "auto"}, "TRT_ROLES": {"main,vlm"},
            "RESEARCH_PIPELINE": {"langchain", "legacy"},
            "SEARCH_PROVIDER": {"auto", "exa", "tavily", "wikipedia", "brave", "serper"},
        }.items():
            if raw.get(key, "auto" if key in ("SEARCH_PROVIDER", "TTS_PROVIDER") else "") not in allowed:
                errors.append(key)
        endpoint = urlsplit(raw.get("CUDA_STT_URL", ""))
        if endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1") or not endpoint.port:
            errors.append("CUDA_STT_URL")
        for key in ("TRT_DAEMON_SOCK", "TRT_EDGE_CACHE", "PERIPHERAL_TLS_CA"):
            if key == "TRT_DAEMON_SOCK" and offline:
                continue
            if raw.get(key) and not Path(raw[key]).expanduser().exists():
                errors.append(key)
        if raw.get("SCRFD_URL") and not raw["SCRFD_URL"].startswith("unix:///"):
            errors.append("SCRFD_URL")
        elif raw.get("SCRFD_URL") and not offline:
            import httpx
            try:
                with httpx.Client(transport=httpx.HTTPTransport(uds=raw["SCRFD_URL"][7:]), timeout=3) as client:
                    if client.get("http://local/detect").status_code != 405:
                        errors.append("SCRFD endpoint")
            except httpx.HTTPError:
                errors.append("SCRFD endpoint")
        for key in ("EXA_API_KEY", "TAVILY_API_KEY", "MAPBOX_ACCESS_TOKEN"):
            present = bool(saved.get(key, "").strip())
            print(key, "sealed" if present else "missing")
            if demo_keys and not present:
                errors.append(key)
        if offline:
            print("Offline check only. Service availability unverified.")
        print("Review " + ", ".join(errors) if errors else "Cockpit configuration passed")
        return int(bool(errors))
    except (OSError, ValueError, vault.VaultError, ImportError):
        print("Check configuration syntax, vault key, permissions and installed dependencies")
        return 1
