"""Unified `nova` CLI, `vault export-team`, `logs` filters/export, and `oauth.auth_url(hd=...)`."""
from __future__ import annotations

import json
import os
import subprocess
import time
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from cabin import cli, vault
from cabin.google import oauth
from cabin.telemetry.redact import clear_secrets

ROOT = Path(__file__).resolve().parents[1]


def test_nova_shim_syntax_and_help():
    syn = subprocess.run(["bash", "-n", str(ROOT / "nova")], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr
    hlp = subprocess.run([str(ROOT / "nova"), "--help"], capture_output=True, text=True, check=False, timeout=20)
    assert hlp.returncode == 0, hlp.stderr
    for sub in ("run", "setup", "doctor", "status", "vault", "logs"):
        assert sub in hlp.stdout


def test_vault_export_team_strips_personal_phone_and_twilio(tmp_path, monkeypatch, capsys):
    src_key = tmp_path / "personal.key"
    monkeypatch.setenv(vault.KEY_ENV, str(src_key))
    env = tmp_path / ".env"
    env.write_text(
        "OPENROUTER_API_KEY=or-team-secret-123\n"
        "MAPBOX_ACCESS_TOKEN=mb-team-secret-456\n"
        "DRIVER_PHONE=+15550100999\n"
        "PHONE_BACKUP=+15550100888\n"
        "TWILIO_ACCOUNT_SID=ACtest00000001\n"
        "TWILIO_AUTH_TOKEN=tw-secret-789\n",
        encoding="utf-8",
    )
    vault.seal(env)

    team_vault = tmp_path / "team.vault"
    team_key = tmp_path / "keys" / "team.key"
    rc = vault.main(["--env", str(env), "export-team", "--out", str(team_vault), "--key-out", str(team_key)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OPENROUTER_API_KEY" in out and "DRIVER_PHONE" in out
    assert "or-team-secret-123" not in out and "tw-secret-789" not in out

    assert os.stat(team_vault).st_mode & 0o777 == 0o600
    assert os.stat(team_key).st_mode & 0o777 == 0o600
    decrypted = vault.read(team_vault, team_key)
    assert decrypted == {
        "MAPBOX_ACCESS_TOKEN": "mb-team-secret-456",
        "OPENROUTER_API_KEY": "or-team-secret-123",
    }

    twilio_vault = tmp_path / "team-twilio.vault"
    twilio_key = tmp_path / "keys" / "team-twilio.key"
    kept, excluded = vault.export_team(
        twilio_vault, twilio_key, env=env, vault=vault.vault_path(env.parent), include_twilio=True)
    assert "TWILIO_AUTH_TOKEN" in kept and "DRIVER_PHONE" in excluded and "PHONE_BACKUP" in excluded


def test_logs_errors_since_and_lines(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    env.write_text("LOG_LEVEL=INFO\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    logs_dir = data_dir / "logs"
    logs_dir.mkdir(parents=True)
    monkeypatch.setenv("NOVA_CABIN_DATA", str(data_dir))

    now = time.time()
    records = [
        {"kind": "log", "ts": now - 7200, "level": "ERROR", "logger": "old", "msg": "old failure"},
        {"kind": "log", "ts": now - 60, "level": "INFO", "logger": "boot", "msg": "started ok"},
        {"kind": "log", "ts": now - 30, "level": "ERROR", "logger": "audio", "msg": "mic underrun"},
        {"kind": "stderr", "ts": now - 10, "msg": "Unhandled traceback line"},
    ]
    (logs_dir / "app.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    rc = cli.main(["--env", str(env), "logs", "--errors", "--since", "1h", "-n", "10"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "old failure" not in out
    assert "started ok" not in out
    assert "mic underrun" in out
    assert "Unhandled traceback line" in out


def test_logs_export_zip_and_redaction(tmp_path, monkeypatch, capsys):
    clear_secrets()
    try:
        key_path = tmp_path / "vault.key"
        monkeypatch.setenv(vault.KEY_ENV, str(key_path))
        data_dir = tmp_path / "data"
        logs_dir = data_dir / "logs"
        logs_dir.mkdir(parents=True)
        monkeypatch.setenv("NOVA_CABIN_DATA", str(data_dir))

        fake_or = "sk-or-v1-" + "UnitTestFakeKey0001"
        fake_mb = "pk." + "eyFakeMapboxPayload99999"
        fake_cs = "custom-oauth-secret-xyz987"
        fake_ph = "+15550199999"

        env = tmp_path / ".env"
        env.write_text(
            f"OPENROUTER_API_KEY={fake_or}\n"
            f"MAPBOX_ACCESS_TOKEN={fake_mb}\n"
            f"GOOGLE_OAUTH_CLIENT_SECRET={fake_cs}\n"
            f"DRIVER_PHONE={fake_ph}\n"
            "LLM_PROVIDER=openrouter\n"
            "MAP_3D=true\n",
            encoding="utf-8",
        )
        vault.seal(env)

        now = time.time()
        (logs_dir / "app.jsonl").write_text(
            json.dumps({"kind": "log", "ts": now - 20, "level": "ERROR", "logger": "net",
                        "msg": f"auth failed using {fake_or} and {fake_cs} and {fake_ph}"}) + "\n",
            encoding="utf-8",
        )
        (logs_dir / "tools.jsonl").write_text(
            json.dumps({"kind": "tool", "ts": now - 15, "name": "mapbox_route",
                        "duration_ms": 42.5, "error": f"bad token {fake_mb}"}) + "\n",
            encoding="utf-8",
        )
        (logs_dir / "perf.jsonl").write_text(
            "\n".join([
                json.dumps({"kind": "turn", "ts": now - 12, "ttfa_ms": 410.0, "total_ms": 820.0}),
                json.dumps({"kind": "turn", "ts": now - 5, "ttfa_ms": 520.0, "total_ms": 960.0}),
            ]) + "\n",
            encoding="utf-8",
        )

        out_zip = tmp_path / "bundle.zip"
        rc = cli.main(["--env", str(env), "logs", "--no-doctor", "--export", str(out_zip)])
        assert rc == 0
        assert "Exported debug bundle" in capsys.readouterr().out
        assert out_zip.is_file()

        with zipfile.ZipFile(out_zip) as zf:
            names = set(zf.namelist())
            assert {
                "logs/app.jsonl",
                "logs/tools.jsonl",
                "logs/perf.jsonl",
                "logs/errors.txt",
                "diagnostics/system.json",
                "diagnostics/config_keys.json",
                "diagnostics/perf_summary.json",
                "README.txt",
            } <= names
            for member in names:
                blob = zf.read(member).decode("utf-8", errors="replace")
                for secret in (fake_or, fake_mb, fake_cs, fake_ph):
                    assert secret not in blob, f"secret leaked into {member}"

            cfg_snap = json.loads(zf.read("diagnostics/config_keys.json"))
            assert cfg_snap["key_sources"]["OPENROUTER_API_KEY"] == "vault"
            assert cfg_snap["key_sources"]["GOOGLE_OAUTH_CLIENT_SECRET"] == "vault"
            assert cfg_snap["runtime_toggles"]["MAP_3D"] == "true"

            perf_snap = json.loads(zf.read("diagnostics/perf_summary.json"))
            assert perf_snap["turns"] == 2
            assert perf_snap["latency_ms"]["ttfa_ms"]["p50"] == 410.0
    finally:
        clear_secrets()


def test_oauth_auth_url_includes_optional_hd():
    pkce = oauth.new_pkce()
    url_with = oauth.auth_url("cid", "http://127.0.0.1:8765/oauth/callback", pkce, hd="example.org")
    assert parse_qs(urlsplit(url_with).query)["hd"] == ["example.org"]
    url_without = oauth.auth_url("cid", "http://127.0.0.1:8765/oauth/callback", pkce)
    assert "hd" not in parse_qs(urlsplit(url_without).query)


def test_uvicorn_info_on_stderr_is_not_an_error():
    from cabin.cli import _is_error_record

    assert not _is_error_record("app", {"kind": "stderr", "msg": "INFO:     Application startup complete."})
    assert _is_error_record("app", {"kind": "stderr", "msg": "ERROR:    Exception in ASGI application"})
    assert _is_error_record("app", {"kind": "stderr", "msg": "Unhandled traceback line"})
