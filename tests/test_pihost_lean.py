"""The Pi-side modules import without the voice/UI stack, and the daemon's dependency list is locked."""
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LEAN_MODULES = ["cabin.cli", "cabin.peripherals.daemon", "cabin.pihost.remote",
                "cabin.pihost.profile", "cabin.pihost.envfile", "cabin.pihost.render", "cabin.pihost.setup",
                "cabin.pihost.check", "cabin.pihost.cli", "cabin.pihost.export",
                "cabin.peripherals.health"]
BLOCKED = ("pipecat", "PySide6", "langchain", "langchain_core", "langgraph", "deepagents", "transcribe_cpp", "ollama", "torch")

REQUIRED_PACKAGES = {"fastapi", "starlette", "uvicorn", "websockets", "httpx", "numpy",
                     "opencv-python-headless", "cryptography", "psutil", "pyusb"}


def assert_lean(modules: list[str], body: str = "") -> None:
    code = (
        "import importlib, sys\n"
        f"BLOCKED = {BLOCKED!r}\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked: {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"for m in {modules!r}:\n"
        "    importlib.import_module(m)\n"
        f"{body}"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_lean_modules_import_without_heavy_packages():
    assert_lean(LEAN_MODULES)


def test_pi_side_export_path_is_lean(tmp_path):
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    (data / "logs" / "app.jsonl").write_text('{"ts": 1.0, "kind": "log", "msg": "x"}\n')
    out = tmp_path / "pi.zip"
    body = (
        "import os\n"
        f"os.environ['NOVA_CABIN_DATA'] = {str(data)!r}\n"
        "from cabin.cli import main\n"
        f"rc = main(['logs', '--export', {str(out)!r}, '--no-pi', '--no-doctor', '--last', '5'])\n"
        "assert rc == 0, rc\n"
        "assert 'cabin.server.app' not in sys.modules and 'cabin.server.session' not in sys.modules\n"
    )
    assert_lean(["cabin.cli"], body)
    assert out.is_file()


def test_peripheral_requirements_are_locked():
    lines = [ln.strip() for ln in (ROOT / "requirements" / "peripheral.in").read_text().splitlines()]
    names = [ln for ln in lines if ln and not ln.startswith("#")]
    locked = {p["name"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    assert set(names) >= REQUIRED_PACKAGES
    for name in names:
        assert name in locked, name
        assert not any(tok in name for tok in ("==", ">=", "@")), name


def test_is_loopback_lives_in_auth():
    from cabin.server import app, auth
    for host in ("127.0.0.1", "::1", "localhost"):
        assert auth.is_loopback(host)
    for host in ("192.0.2.10", "pi.example"):
        assert not auth.is_loopback(host)
    assert app.is_loopback is auth.is_loopback
