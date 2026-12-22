"""Unified Nova Cabin CLI (`nova`).

Subcommands:
    nova run [args...]                    Launch the cockpit application (main.py)
    nova setup [args...]                  Run setup.sh installer with progress & ETA
    nova doctor [--json]                  Check hardware, models, keys, vault and network
    nova status                           Show single-source paths, vault & log summary
    nova vault <cmd> [args...]            Manage encrypted secrets (.env.vault)
    nova logs [-n N] [--errors] [-f]      Inspect logs or export redacted debug bundle (--export)
    nova pi <cmd> [args...]               Set up, check and manage the Pi peripheral host
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import config, vault
from .telemetry.redact import add_secret, scrub_text

if TYPE_CHECKING:
    from .pihost.export import PiBundle

ROOT = Path(__file__).resolve().parents[1]

_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhd])$", re.IGNORECASE)
_DURATION_MULT = {"s": 1, "m": 60, "h": 3600, "d": 86400}

_NON_SECRET_TOGGLES = (
    "LLM_PROVIDER",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_VLM_MODEL",
    "OLLAMA_DECISION_MODEL",
    "OLLAMA_EMBED_MODEL",
    "VLM_BACKEND",
    "OPENROUTER_MODEL",
    "DEEP_COORDINATOR_MODEL",
    "DEEP_RESEARCH_MODEL",
    "STT_PROVIDER",
    "TTS_PROVIDER",
    "VAD_ENGINE",
    "AIC_ENHANCE_MODEL",
    "AIC_ENHANCEMENT_LEVEL",
    "AIC_VAD_MODEL",
    "AIC_TYTO_ENABLED",
    "LISTEN_MODE",
    "TALK_MODE",
    "SPEAKER_GATE",
    "ASR_GATE",
    "MAP_PROVIDER",
    "MAP_3D",
    "MAP_HEADING_UP",
    "MAPBOX_STYLE",
    "AGENT_HARNESS",
    "AUTO_TOOLSET_ROUTING",
    "DSPY_ROUTER_ENABLED",
    "DSPY_FIREWALL_ENABLED",
    "PERIPHERAL_MODE",
    "PERIPHERAL_AUDIO",
    "FLOWS_ENABLED",
    "MEMORY",
    "TELEMETRY",
    "SIMULATION",
    "LOG_LEVEL",
)

_STREAMS = ("app", "conversation", "tools", "perf", "hw")
_TEXT_SUFFIXES = (".txt", ".json", ".jsonl", ".log")
_PERF_FIELDS = ("ttfa_ms", "stt_ms", "first_token_ms", "tools_ms", "tts_first_ms", "total_ms")


def _paths(env_file: Path | None = None) -> dict[str, Path]:
    env_path = env_file or (ROOT / ".env")
    dotenv = config.load_dotenv(env_path) if env_path.is_file() else {}
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    data_raw = os.environ.get("NOVA_CABIN_DATA") or dotenv.get("NOVA_CABIN_DATA") or ""
    data_dir = Path(data_raw).expanduser() if data_raw else (xdg_data / "nova-cabin")
    model_home = (
        Path(os.environ["NOVA_MODEL_HOME"]).expanduser()
        if os.environ.get("NOVA_MODEL_HOME") else data_dir / "models"
    )
    return {
        "root": ROOT,
        "env": env_path,
        "vault": vault.vault_path(env_path.parent),
        "vault_key": vault.key_path(),
        "data": data_dir,
        "logs": data_dir / "logs",
        "nova_models": model_home,
        "driveos_models": (model_home / "drive-os" if os.environ.get("NOVA_MODEL_HOME")
                           else xdg_data / "drive-os" / "models"),
        "config_dir": xdg_cfg / "nova-cabin",
    }


def _parse_since(spec: str | None) -> float | None:
    if not spec:
        return None
    m = _DURATION_RE.match(spec.strip())
    if not m:
        raise ValueError(f"invalid --since duration {spec!r} (expected e.g. 30m, 2h, 7d)")
    seconds = float(m.group(1)) * _DURATION_MULT[m.group(2).lower()]
    return time.time() - seconds


def filter_records(lines: list[str], *, since_ts: float | None, day: str | None,
                   last: int | None) -> list[str]:
    """Keep records newer than `since_ts` and on local calendar `day` (YYYY-MM-DD), then the newest `last`."""
    day_start = day_end = None
    if day:
        tm = time.strptime(day, "%Y-%m-%d")
        day_start = time.mktime(tm)
        day_end = time.mktime((tm.tm_year, tm.tm_mon, tm.tm_mday + 1, 0, 0, 0, 0, 0, -1))
    kept: list[str] = []
    for raw in lines:
        if not raw.strip():
            continue
        ts = _parse_record(raw).get("ts")
        numeric = isinstance(ts, (int, float))
        if since_ts is not None and numeric and ts < since_ts:
            continue
        if day_start is not None and not (numeric and day_start <= ts < day_end):
            continue
        kept.append(raw)
    if last is not None:
        kept = kept[-last:] if last > 0 else []
    return kept


def _load_doctor():
    spec = importlib.util.spec_from_file_location("nova_doctor", ROOT / "scripts" / "doctor.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nova_doctor"] = mod
    spec.loader.exec_module(mod)
    return mod


def _iter_stream_files(logs_dir: Path, stream: str) -> list[Path]:
    if not logs_dir.is_dir():
        return []
    rotated = sorted(logs_dir.glob(f"{stream}.*.jsonl"), key=lambda p: p.stat().st_mtime)
    active = logs_dir / f"{stream}.jsonl"
    return [*rotated, *([active] if active.is_file() else [])]


def _parse_record(line: str) -> dict[str, Any]:
    s = line.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"kind": "raw", "msg": s}
    except json.JSONDecodeError:
        return {"kind": "raw", "msg": s}


def _is_error_record(stream: str, rec: dict[str, Any]) -> bool:
    level = str(rec.get("level") or "").upper()
    if level in ("WARNING", "ERROR", "CRITICAL"):
        return True
    if rec.get("exc") or rec.get("error"):
        return True
    if rec.get("kind") == "stderr":
        # uvicorn writes its INFO lines to stderr; those are not errors
        return not re.match(r"\s*(INFO|DEBUG):", str(rec.get("msg") or ""))
    if stream == "tools" and rec.get("kind") == "event":
        summary = rec.get("summary")
        if isinstance(summary, dict) and summary.get("error"):
            return True
    msg = str(rec.get("msg") or "").lower()
    return "traceback" in msg or "exception" in msg


def _format_record(rec: dict[str, Any]) -> str:
    ts = rec.get("ts")
    stamp = time.strftime("%H:%M:%S", time.localtime(float(ts))) if isinstance(ts, (int, float)) else "--:--:--"
    kind = rec.get("kind") or "log"
    if kind == "tool":
        base = f"[{stamp}] TOOL {rec.get('name', '?')} ({rec.get('duration_ms', 0):.0f}ms)"
        if rec.get("error"):
            base += f" ERROR={rec['error']}"
        return base
    if kind == "llm":
        return (f"[{stamp}] LLM {rec.get('model', '?')} "
                f"in={rec.get('tokens_in', 0)} out={rec.get('tokens_out', 0)}")
    if kind == "text":
        return f"[{stamp}] {str(rec.get('role', 'chat')).upper()}: {rec.get('text', '')}"
    level = str(rec.get("level") or kind).upper()
    logger = rec.get("logger")
    head = f"[{stamp}] {level}" + (f" {logger}" if logger else "")
    msg = rec.get("msg") or json.dumps(rec, ensure_ascii=False)
    line = f"{head}: {msg}"
    if rec.get("exc"):
        line += f"\n{rec['exc']}"
    return line


def _register_known_secrets(paths: dict[str, Path]) -> tuple[dict[str, str], dict[str, str], str]:
    """Load current `.env` and readable `.env.vault` secrets and register every sensitive value with redact."""
    env_map = config.load_dotenv(paths["env"]) if paths["env"].is_file() else {}
    vault_map: dict[str, str] = {}
    vault_state = "none"
    if paths["vault"].is_file():
        try:
            vault_map = vault.read(paths["vault"], paths["vault_key"])
            vault_state = f"ok ({len(vault_map)} keys)"
        except vault.VaultError as e:
            vault_state = f"locked ({e})"
    for k, v in env_map.items():
        if v and (vault.is_secret(k) or any(tok in k.upper() for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD"))):
            add_secret(v)
    for k, v in vault_map.items():
        if v:
            add_secret(v)
    for k, v in os.environ.items():
        if v and (vault.is_secret(k) or any(tok in k.upper() for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD"))):
            add_secret(v)
    return env_map, vault_map, vault_state


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _model_inventory(paths: dict[str, Path]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for label, root in (("nova", paths["nova_models"]), ("driveos", paths["driveos_models"])):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                items.append({"store": label, "rel": str(p.relative_to(root)), "bytes": p.stat().st_size})
    return items


def _system_snapshot(paths: dict[str, Path]) -> dict[str, Any]:
    pi_model = ""
    dt = Path("/proc/device-tree/model")
    if dt.is_file():
        try:
            pi_model = dt.read_text(errors="replace").replace("\x00", "").strip()
        except OSError:
            pass
    disk = shutil.disk_usage(paths["data"] if paths["data"].exists() else Path.home())
    lib_map = paths["root"] / "mapservice" / "build" / "libnova_map.so"
    return {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "device_model": pi_model or None,
        "disk_free_gb": round(disk.free / 1e9, 2),
        "native_map_so": lib_map.is_file(),
        "paths": {k: str(v) for k, v in paths.items()},
        "models": _model_inventory(paths),
    }


def _config_keys_snapshot(env_map: dict[str, str], vault_map: dict[str, str], vault_state: str) -> dict[str, Any]:
    """Export ONLY key presence/source and whitelisted non-secret runtime toggles."""
    ex_path = ROOT / ".env.example"
    example_keys = list(config.load_dotenv(ex_path).keys()) if ex_path.is_file() else []
    all_keys = sorted(set(example_keys) | set(env_map.keys()) | set(vault_map.keys()))
    sources: dict[str, str] = {}
    for k in all_keys:
        if vault_map.get(k):
            sources[k] = "vault"
        elif env_map.get(k):
            sources[k] = "env"
        elif os.environ.get(k):
            sources[k] = "process_env"
        else:
            sources[k] = "unset"
    toggles = {
        k: (os.environ.get(k) or env_map.get(k) or "")
        for k in _NON_SECRET_TOGGLES
        if (os.environ.get(k) or env_map.get(k))
    }
    return {"vault_status": vault_state, "key_sources": sources, "runtime_toggles": toggles}


def _scrub_json_values(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {k: _scrub_json_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_json_values(v) for v in obj]
    return obj


def export_debug_bundle(
    out_path: Path | None = None,
    *,
    env_file: Path | None = None,
    since_ts: float | None = None,
    run_doctor: bool = True,
    day: str | None = None,
    last: int | None = None,
    pi_bundle: PiBundle | None = None,
    thor_setup_files: dict[str, bytes] | None = None,
    include_setup: bool = False,
) -> tuple[Path, int]:
    """Create a redacted diagnostic zip bundle containing logs, errors, doctor, system, config keys & perf stats."""
    paths = _paths(env_file)
    env_map, vault_map, vault_state = _register_known_secrets(paths)
    if out_path is None:
        out_path = Path.cwd() / f"nova-debug-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    error_lines: list[str] = []
    perf_vals: dict[str, list[float]] = {k: [] for k in _PERF_FIELDS}
    tool_counts: dict[str, int] = {}
    tool_errors: list[dict[str, Any]] = []
    written = 0

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def put_text(arcname: str, text: str) -> None:
            nonlocal written
            zf.writestr(arcname, scrub_text(text))
            written += 1

        def put_json(arcname: str, obj: Any) -> None:
            nonlocal written
            zf.writestr(arcname, json.dumps(_scrub_json_values(obj), indent=2) + "\n")
            written += 1

        for stream in _STREAMS:
            entries: list[tuple[str, str]] = []
            for src in _iter_stream_files(paths["logs"], stream):
                raws = src.read_text(encoding="utf-8", errors="replace").splitlines()
                entries += [(src.name, raw) for raw in filter_records(raws, since_ts=since_ts, day=day, last=None)]
            if last is not None:
                entries = entries[-last:] if last > 0 else []
            kept_by_file: dict[str, list[str]] = {}
            for name, raw in entries:
                rec = _parse_record(raw)
                ts = rec.get("ts")
                kept_by_file.setdefault(name, []).append(scrub_text(raw))
                if _is_error_record(stream, rec):
                    error_lines.append(f"[{stream}] {scrub_text(_format_record(rec))}")
                if stream == "perf" and rec.get("kind") == "turn":
                    for k in _PERF_FIELDS:
                        v = rec.get(k)
                        if isinstance(v, (int, float)):
                            perf_vals[k].append(float(v))
                if stream == "tools" and rec.get("kind") == "tool":
                    name_ = str(rec.get("name") or "unknown")
                    tool_counts[name_] = tool_counts.get(name_, 0) + 1
                    if rec.get("error"):
                        tool_errors.append({
                            "ts": ts,
                            "name": name_,
                            "error": scrub_text(str(rec["error"])),
                        })
            for name, kept_lines in kept_by_file.items():
                put_text(f"logs/{name}", "\n".join(kept_lines) + "\n")

        if include_setup:
            setup_logs = sorted(p for p in paths["logs"].glob("*setup*.log")
                                if not p.is_symlink() and p.is_file())
            extra = Path(os.environ.get("NOVA_HOME") or Path.home() / ".nova") / "logs"
            if extra != paths["logs"] and os.environ.get("NOVA_MODEL_HOME"):
                setup_logs.extend(p for p in extra.glob("*setup*.log") if p.is_file() and not p.is_symlink())
            if not setup_logs:
                put_text("logs/setup/NO_SETUP_LOG.txt", "No saved setup transcript was found.\n")
            for src in setup_logs:
                # Keep a complete, bounded transcript. Every line uses the same secret scrubber as app logs.
                if src.stat().st_size > 64 * 1024 * 1024:
                    put_text(f"logs/setup/{src.name}.omitted.txt", "Setup transcript exceeded 64 MiB.\n")
                    continue
                put_text(f"logs/setup/{src.name}", src.read_text(encoding="utf-8", errors="replace"))
            for name, data in (thor_setup_files or {}).items():
                put_text(f"thor/setup/{name}", data.decode("utf-8", errors="replace"))

        put_text("logs/errors.txt", "\n".join(error_lines) + ("\n" if error_lines else "No errors recorded.\n"))

        perf_summary = {
            "turns": len(perf_vals["total_ms"]),
            "latency_ms": {
                k: {"count": len(vs), "p50": _percentile(vs, 50), "p95": _percentile(vs, 95)}
                for k, vs in perf_vals.items() if vs
            },
            "tool_calls": tool_counts,
            "tool_errors": tool_errors[-50:],
            "error_count": len(error_lines),
        }
        put_json("diagnostics/perf_summary.json", perf_summary)
        put_json("diagnostics/system.json", _system_snapshot(paths))
        put_json("diagnostics/config_keys.json", _config_keys_snapshot(env_map, vault_map, vault_state))

        if run_doctor:
            doc = _load_doctor()
            checks = doc.report()
            doc_json = {"ok": doc.exit_code(checks) == 0, "checks": [c.__dict__ for c in checks]}
            put_json("diagnostics/doctor.json", doc_json)
            put_text("diagnostics/doctor.txt", doc.render(checks) + "\n")

        if pi_bundle is not None:
            for arcname, data in pi_bundle.files.items():
                if arcname.lower().endswith(_TEXT_SUFFIXES):
                    put_text(arcname, data.decode("utf-8", errors="replace"))
                else:
                    zf.writestr(arcname, data)
                    written += 1
            if pi_bundle.link:
                put_json("diagnostics/link.json", pi_bundle.link)

        manifest = (
            "Nova Cabin diagnostic bundle (all log lines scrubbed with cabin.telemetry.redact)\n"
            f"Created: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Files written: {written + 1}\n"
            "Secrets policy: .env values and vault secrets are NEVER included.\n"
        )
        put_text("README.txt", manifest)

    return out_path, written


def _collect_pi_part(args: argparse.Namespace) -> PiBundle | None:
    if args.no_pi:
        return None
    from .pihost import profile as pi_profile

    prof = pi_profile.load()
    if prof is None:
        return None
    import tempfile

    from .pihost.export import collect_pi_bundle
    from .pihost.remote import Remote

    with tempfile.TemporaryDirectory(prefix="nova-pi-export-") as tmp:
        return collect_pi_bundle(prof, Remote(prof.ssh_target), since=args.since, day=args.day,
                                 last=args.last, workdir=Path(tmp), env_file=args.env,
                                 include_setup=bool(args.setup))


def _collect_thor_setup_part(args: argparse.Namespace) -> dict[str, bytes]:
    """Collect bounded setup transcripts from an optional configured inference host."""
    if not args.setup:
        return {}
    target = config.Settings.load(args.env).get("THOR_SSH_TARGET").strip()
    if not target:
        return {"NOT_CONFIGURED.txt": b"THOR_SSH_TARGET is unset; remote setup logs were not collected.\n"}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", target):
        return {"EXPORT_FAILED.txt": b"THOR_SSH_TARGET must be a simple SSH config alias.\n"}
    from .pihost.remote import Remote

    remote = Remote(target)
    home_res = remote.run('printf %s "$HOME"', timeout=10)
    if not home_res.ok:
        return {"EXPORT_FAILED.txt": b"Could not reach the configured inference host.\n"}
    home = home_res.out.strip()
    if not home.startswith("/") or "\n" in home:
        return {"EXPORT_FAILED.txt": b"Remote home directory response was invalid.\n"}
    listing = remote.run(
        'for d in "$HOME/.nova/logs" "$HOME/.local/share/nova-cabin/logs"; do '
        '[ -d "$d" ] && find "$d" -maxdepth 1 -type f -name "*setup*.log" -printf "%p\\t%s\\n"; '
        'done | sort', timeout=15)
    if not listing.ok:
        return {"EXPORT_FAILED.txt": b"Could not list remote setup transcripts.\n"}
    files: dict[str, bytes] = {}
    total = 0
    with tempfile.TemporaryDirectory(prefix="nova-thor-setup-") as tmp:
        for index, line in enumerate(listing.out.splitlines()):
            remote_file, sep, raw_size = line.rpartition("\t")
            name = Path(remote_file).name
            if not sep or not re.fullmatch(r"(?:pi-)?setup-[0-9]{8}-[0-9]{6}(?:-[0-9]+)?\.log", name):
                continue
            try:
                size = int(raw_size)
            except ValueError:
                continue
            if size < 0 or size > 64 * 1024 * 1024 or total + size > 256 * 1024 * 1024:
                files[f"{name}.omitted.txt"] = b"Transcript omitted because it exceeded the export size limit.\n"
                continue
            if remote_file not in (home + "/.nova/logs/" + name, home + "/.local/share/nova-cabin/logs/" + name):
                continue
            if not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote_file):
                continue
            local = Path(tmp) / f"{index}-{name}"
            copied = remote.copy_from(remote_file, local, timeout=120)
            if not copied.ok:
                files[f"{name}.copy-failed.txt"] = b"Copying this remote setup transcript failed.\n"
                continue
            data = local.read_bytes()
            if len(data) > 64 * 1024 * 1024 or total + len(data) > 256 * 1024 * 1024:
                files[f"{name}.omitted.txt"] = b"Transcript omitted because it exceeded the export size limit.\n"
                continue
            total += len(data)
            files[name] = data
    if not files:
        files["NO_SETUP_LOG.txt"] = b"No remote setup transcripts were found.\n"
    return files


def _cmd_logs(args: argparse.Namespace) -> int:
    paths = _paths(args.env)
    if args.day and args.since:
        print("logs: --day and --since cannot be combined", file=sys.stderr)
        return 2
    if args.day:
        try:
            time.strptime(args.day, "%Y-%m-%d")
        except ValueError:
            print(f"logs: invalid --day {args.day!r} (expected YYYY-MM-DD)", file=sys.stderr)
            return 2
    if args.last is not None and args.last < 1:
        print("logs: --last must be at least 1", file=sys.stderr)
        return 2
    try:
        since_ts = _parse_since(args.since)
    except ValueError as e:
        print(f"logs: {e}", file=sys.stderr)
        return 2

    if args.export is not None:
        target = Path(args.export) if args.export else None
        pi_bundle = _collect_pi_part(args)
        thor_setup_files = _collect_thor_setup_part(args)
        out_path, nfiles = export_debug_bundle(
            target, env_file=args.env, since_ts=since_ts, run_doctor=not args.no_doctor,
            day=args.day, last=args.last, pi_bundle=pi_bundle, thor_setup_files=thor_setup_files,
            include_setup=args.setup)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Exported debug bundle: {out_path} ({nfiles} files, {size_kb:.1f} KB)")
        return 0

    log_file = paths["logs"] / f"{args.stream}.jsonl"
    if args.follow:
        print(f"Following {log_file} (Ctrl+C to stop)...")
        pos = log_file.stat().st_size if log_file.is_file() else 0
        try:
            while True:
                if log_file.is_file():
                    size = log_file.stat().st_size
                    if size < pos:
                        pos = 0
                    if size > pos:
                        with log_file.open("r", encoding="utf-8", errors="replace") as fh:
                            fh.seek(pos)
                            for raw in fh:
                                rec = _parse_record(raw)
                                if not rec:
                                    continue
                                if args.errors and not _is_error_record(args.stream, rec):
                                    continue
                                print(_format_record(rec), flush=True)
                            pos = fh.tell()
                time.sleep(0.3)
        except KeyboardInterrupt:
            return 0

    lines: list[str] = []
    for src in _iter_stream_files(paths["logs"], args.stream):
        for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
            rec = _parse_record(raw)
            if not rec:
                continue
            ts = rec.get("ts")
            if since_ts is not None and isinstance(ts, (int, float)) and ts < since_ts:
                continue
            if args.errors and not _is_error_record(args.stream, rec):
                continue
            lines.append(_format_record(rec))

    if not lines:
        print(f"No matching records in {paths['logs']} ({args.stream}).")
        return 0
    for ln in lines[-max(1, args.lines):]:
        print(ln)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    paths = _paths(args.env)
    env_map, vault_map, vault_state = _register_known_secrets(paths)
    env_set = sum(1 for v in env_map.values() if v)
    log_files = list(paths["logs"].glob("*.jsonl")) if paths["logs"].is_dir() else []
    log_bytes = sum(p.stat().st_size for p in log_files)
    doc = _load_doctor()
    checks = doc.report()
    counts = {s: sum(c.state == s for c in checks) for s in ("ok", "degraded", "missing")}

    print("Nova Cabin Status")
    print(f"  Repo root     : {paths['root']}")
    print(f"  Data & logs   : {paths['logs']} ({len(log_files)} file(s), {log_bytes / 1024:.1f} KB)")
    print(f"  Nova models   : {paths['nova_models']}")
    print(f"  DriveOS models: {paths['driveos_models']}")
    print(f"  Vault (.env)  : {vault_state}; .env has {env_set} non-empty key(s); key={paths['vault_key']}")
    print(f"  Doctor        : {counts['ok']} ok, {counts['degraded']} degraded, {counts['missing']} missing")
    return doc.exit_code(checks)


def _run_with_signal_forwarding(cmd: list[str]) -> int:
    """Spawn ``cmd``, forward SIGINT/SIGTERM to the child so clean shutdown runs, and wait for exit."""
    proc = subprocess.Popen(cmd)
    prev_handlers: dict[int, Any] = {}

    def _forward(signum: int, _frame: object) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    can_signal = signal.getsignal(signal.SIGINT) is not None
    try:
        if can_signal:
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev_handlers[sig] = signal.signal(sig, _forward)
                except ValueError:
                    # Non-main thread (e.g. threadpool test runner): skip handler installation.
                    pass
        while True:
            try:
                return int(proc.wait())
            except InterruptedError:
                continue
    finally:
        for sig, prev in prev_handlers.items():
            signal.signal(sig, prev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nova", description="Nova Cabin unified CLI")
    ap.add_argument("--env", type=Path, default=ROOT / ".env", help="path to .env file")
    sub = ap.add_subparsers(dest="cmd", required=True)

    audit = sub.add_parser("config-check", help="validate cockpit settings without exposing values")
    audit.add_argument("--offline", action="store_true", help="skip live socket checks")
    audit.add_argument("--seal", action="store_true", help="restrict permissions and seal secrets first")
    audit.add_argument("--demo-keys", action="store_true", help="require search and navigation credentials")
    sub.add_parser("run", help="launch the Nova Cabin application (main.py)")
    sub.add_parser("setup", help="run setup.sh installer")
    sub.add_parser("doctor", help="run peripheral, model, key and vault health checks")
    sub.add_parser("status", help="show single-source paths, vault & log summary")
    sub.add_parser("pi", help="set up, check and manage the Pi peripheral host", add_help=False)
    sub.add_parser("vault", help="manage .env.vault secrets (seal, list, check, set, rotate, export-team)")

    lp = sub.add_parser("logs", help="view, follow, filter, or export redacted debug logs")
    lp.add_argument("-n", "--lines", type=int, default=50, help="number of recent records to show (default: 50)")
    lp.add_argument("--stream", choices=_STREAMS, default="app", help="telemetry stream (default: app)")
    lp.add_argument("--errors", action="store_true", help="only show warnings, errors, stderr, and failed tools")
    lp.add_argument("--since", help="only include records newer than duration (e.g. 30m, 2h, 7d)")
    lp.add_argument("--day", metavar="YYYY-MM-DD", help="only include records from this local calendar day")
    lp.add_argument("--last", type=int, metavar="N", help="keep only the newest N records per stream")
    lp.add_argument("-f", "--follow", action="store_true", help="follow live log output")
    lp.add_argument("--export", nargs="?", const="", default=None, metavar="ZIP",
                    help="export redacted logs + diagnostics into a zip bundle")
    lp.add_argument("--no-doctor", action="store_true", help="skip live doctor probes during --export")
    lp.add_argument("--no-pi", action="store_true", help="skip the paired Pi's part of --export")
    lp.add_argument("--setup", action="store_true", help="include the complete local installer transcript")

    pp = sub.add_parser("peripheral-daemon", help="run secured peripheral bridge (GPS, F455 FaceID RPC, cam, audio)")
    pp.add_argument("--host", default=None, help="bind host (default: PERIPHERAL_HOST or 127.0.0.1)")
    pp.add_argument("--port", type=int, default=None, help="bind port (default: PERIPHERAL_PORT or 8770)")
    pp.add_argument("--tls-cert", default=None, help="TLS certificate file path")
    pp.add_argument("--tls-key", default=None, help="TLS private key file path")
    pp.add_argument("--no-audio", action="store_true", help="disable /ws/audio duplex PCM streaming")
    pp.add_argument("--check", action="store_true", help="validate TLS/secret config and exit without starting")

    kbp = sub.add_parser("kb", help="ingest or search the vehicle Knowledge Library (manuals, diagnostics, DTCs)")
    kb_sub = kbp.add_subparsers(dest="kb_cmd", required=True)
    kb_ing = kb_sub.add_parser("ingest", help="ingest a file or folder into the Knowledge Library")
    kb_ing.add_argument("target", help="path to .md, .txt, .json, .pdf file or directory")
    kb_ing.add_argument("--category", default="manual", help="manual | diagnostics | dtc")
    kb_ing.add_argument("--db", type=Path, default=None, help="optional SQLite knowledge DB path")
    kb_sch = kb_sub.add_parser("search", help="search the Knowledge Library")
    kb_sch.add_argument("query", help="search query or DTC code")
    kb_sch.add_argument("--category", default="", help="optional category filter")
    kb_sch.add_argument("--limit", type=int, default=5)
    kb_sch.add_argument("--db", type=Path, default=None, help="optional SQLite knowledge DB path")

    from .trt_broker.daemon import add_arguments as add_trt_arguments

    tp = sub.add_parser("trt-daemon", help="run the engine daemon (TensorRT Edge-LLM) on the Unix socket")
    add_trt_arguments(tp)

    args, rest = ap.parse_known_args(argv)

    board = Path("/proc/device-tree/model")
    if board.is_file() and b"thor" in board.read_bytes().lower():
        home = Path(os.environ.get("NOVA_HOME") or Path.home() / ".nova")
        os.environ.setdefault("NOVA_MODEL_HOME", str(home / "models"))
        os.environ.setdefault("HF_HOME", str(home / "models/huggingface"))
    if args.cmd == "config-check":
        from .config_check import check
        return check(args.env, seal=args.seal, demo_keys=args.demo_keys, offline=args.offline)
    if args.cmd == "run":
        cmd = [sys.executable, str(ROOT / "main.py"), *rest]
        if "--env" not in rest and args.env != ROOT / ".env":
            cmd.extend(["--env", str(args.env)])
        return _run_with_signal_forwarding(cmd)
    if args.cmd == "setup":
        return subprocess.run(["bash", str(ROOT / "setup.sh"), *rest], check=False).returncode
    if args.cmd == "doctor":
        return _load_doctor().main(rest)
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd == "pi":
        from .pihost.cli import main as pi_main
        return pi_main(rest, env_file=args.env)
    if args.cmd == "vault":
        v_argv = list(rest)
        if "--env" not in v_argv:
            v_argv = ["--env", str(args.env), *v_argv]
        return vault.main(v_argv)
    if args.cmd == "logs":
        if rest == ["export"]:
            args.export = ""
        elif rest:
            ap.error("unexpected logs arguments")
        return _cmd_logs(args)
    if args.cmd == "peripheral-daemon":
        from .peripherals.daemon import run_daemon
        cfg = config.Settings.load(args.env if args.env.is_file() else None)
        tel = None
        if not args.check:
            from . import telemetry

            tel = telemetry.install_logging(cfg)
        return run_daemon(
            cfg,
            host=args.host,
            port=args.port,
            cert=args.tls_cert,
            key=args.tls_key,
            audio_enabled=not args.no_audio,
            check_only=args.check,
            telemetry=tel,
        )
    if args.cmd == "trt-daemon":
        from .trt_broker.daemon import main_from_args

        return main_from_args(args, config.Settings.load(args.env if args.env.is_file() else None))
    if args.cmd == "kb":
        from .agents.lc.models import embeddings_model
        from .memory.knowledge import KnowledgeLibrary

        cfg = config.Settings.load(args.env if args.env.is_file() else None)
        emb = embeddings_model(cfg)
        kb = KnowledgeLibrary(args.db, embedder=emb)
        if args.kb_cmd == "ingest":
            target = Path(args.target).expanduser()
            if target.is_dir():
                res = kb.ingest_dir(target, category=args.category)
                print(json.dumps({"ingested": len(res), "files": res}, indent=2))
            else:
                res = kb.ingest_file(target, category=args.category)
                print(json.dumps(res, indent=2))
            return 0
        if args.kb_cmd == "search":
            hits = kb.search(args.query, category=args.category, limit=args.limit)
            print(json.dumps({"query": args.query, "hits": hits}, indent=2))
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
