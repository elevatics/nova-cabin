from pathlib import Path

from cabin import vault
from cabin.config_check import check


def test_private_demo_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(vault.KEY_ENV, str(tmp_path / "test.key"))
    env = tmp_path / ".env"
    text = Path(".env.example").read_text().replace("CUDA_STT_URL=", "CUDA_STT_URL=http://localhost:8766 ")
    keys = ("EXA_API_KEY", "TAVILY_API_KEY", "MAPBOX_ACCESS_TOKEN")
    for key in keys:
        text = text.replace(key+"=", key+"=private-fixture ")
    env.write_text(text)
    assert check(env, seal=True, demo_keys=True) == 0
    assert env.stat().st_mode & 0o777 == 0o600
    assert "private-fixture" not in env.read_text()
    assert "private-fixture" not in capsys.readouterr().out
    assert check(env, demo_keys=True) == 0


def test_reject_duplicates_before_sealing(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("EXA_API_KEY=private-fixture\nEXA_API_KEY=second\n")
    assert check(env, seal=True) == 1
    assert "private-fixture" not in capsys.readouterr().out
    assert not vault.vault_path(tmp_path).exists()


def test_offline_skips_stopped_services(tmp_path, capsys):
    env = tmp_path / ".env"
    text = Path(".env.example").read_text().replace("CUDA_STT_URL=", "CUDA_STT_URL=http://localhost:8766 ")
    env.write_text(text.replace("SCRFD_URL=", "SCRFD_URL=unix:///missing/detector.sock "))
    env.chmod(0o600)
    assert check(env, offline=True) == 0
    assert "Service availability unverified" in capsys.readouterr().out
    assert check(env) == 1
