"""setup.sh: syntax, dry-run step list, lock file shape, and that nothing is executed in dry-run."""
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "setup.sh"

STEPS = ["preflight", "apt", "uv", "venv", "requirements", "driveos", "driveauth", "models", "cuda", "realsense", "audio", "map",
         "env", "desktop", "check"]


def _lock_rows():
    return [ln for ln in (ROOT / "models.lock").read_text().splitlines() if ln and not ln.startswith("#")]


def _dry(tmp_path, *args, env=None):
    env = {**os.environ, "SETUP_DRY_RUN": "1", "SETUP_PREFIX": str(tmp_path / "prefix"),
           "HOME": str(tmp_path / "home"), "SETUP_F455": "0", **(env or {})}
    (tmp_path / "home").mkdir(exist_ok=True)
    return subprocess.run(["bash", str(SETUP), "--yes", *args], check=False, capture_output=True, text=True, env=env,
                          cwd=tmp_path, timeout=60)


def test_bash_syntax():
    r = subprocess.run(["bash", "-n", str(SETUP)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_dry_run_lists_every_step_in_order(tmp_path):
    r = _dry(tmp_path)
    assert r.returncode == 0, r.stderr
    found = re.findall(r"^\[dry-run\] STEP (\w+):", r.stdout, re.MULTILINE)
    assert found == STEPS


def test_dry_run_executes_nothing(tmp_path):
    r = _dry(tmp_path)
    assert r.returncode == 0
    prefix = tmp_path / "prefix"
    assert not (prefix / "venv").exists()
    assert not (tmp_path / "home" / ".local").exists()
    assert not (tmp_path / "home" / ".cache" / "nova-cabin" / "drive-os-src").exists()


def test_no_apt_skips_apt_commands(tmp_path):
    r = _dry(tmp_path, "--no-apt", env={"SETUP_PKG": "apt"})
    assert "apt-get install" not in r.stdout
    assert "libportaudio2" not in r.stdout
    r = _dry(tmp_path, "--no-apt", env={"SETUP_PKG": "pacman"})
    assert "pacman -S" not in r.stdout
    r = _dry(tmp_path, env={"SETUP_PKG": "apt"})
    assert "libportaudio2 espeak-ng gpsd gpsd-clients libspeexdsp1 python3-venv" in r.stdout


def _fake_pacman(tmp_path, missing: str) -> str:
    """A pacman that reports every package installed except the space-separated names in ``missing``."""
    stub = tmp_path / "fake-pacman"
    stub.write_text(f'#!/bin/sh\nfor m in {missing}; do [ "$2" = "$m" ] && exit 1; done\nexit 0\n')
    stub.chmod(0o755)
    return str(stub)


def test_dry_run_on_arch_shows_pacman(tmp_path):
    every = "portaudio espeak-ng gpsd speexdsp python git curl cmake patchelf base-devel"
    out = _dry(tmp_path, env={"SETUP_PKG": "pacman", "PACMAN": _fake_pacman(tmp_path, every)}).stdout
    assert f"sudo pacman -S --needed --noconfirm {every}" in out
    assert "apt-get install" not in out


def test_pacman_installs_only_what_is_missing(tmp_path):
    out = _dry(tmp_path, env={"SETUP_PKG": "pacman", "PACMAN": _fake_pacman(tmp_path, "espeak-ng patchelf")}).stdout
    assert "missing: espeak-ng patchelf" in out
    assert "sudo pacman -S --needed --noconfirm espeak-ng patchelf" in out


def test_pacman_skips_when_everything_is_installed(tmp_path):
    out = _dry(tmp_path, env={"SETUP_PKG": "pacman", "PACMAN": _fake_pacman(tmp_path, "")}).stdout
    assert "all packages already installed" in out and "sudo pacman" not in out


def test_dry_run_installs_pinned_driveos_and_wheel(tmp_path):
    out = _dry(tmp_path).stdout
    assert "--extra pi" in out or "[pi]" in out
    assert "driveauth_edge-" in out


def test_check_without_doctor_is_tolerated(tmp_path):
    env = {**os.environ, "SETUP_DRY_RUN": "1", "SETUP_PREFIX": str(tmp_path / "p"), "HOME": str(tmp_path)}
    r = subprocess.run(["bash", str(SETUP), "--check"], check=False, capture_output=True, text=True, env=env,
                       cwd=tmp_path,
                       timeout=60)
    assert r.returncode in (0, 1)
    assert "doctor" in r.stdout + r.stderr


def test_models_lock_shape():
    rows = _lock_rows()
    assert len(rows) >= 8
    for ln in rows:
        name, path, sha, source = ln.split("|")
        assert name and path
        assert sha == "-" or re.fullmatch(r"[0-9a-f]{64}", sha)
        assert source.split(":", 1)[0] in ("url", "cmd", "build")
    names = {ln.split("|")[0] for ln in rows}
    assert {"silero_vad.onnx", "smart-turn-v3.2-cpu.onnx", "parakeet-tdt-ctc-110m", "phonon-31m-en"} <= names


def test_vendor_wheel_and_pi_requirements_present():
    assert list((ROOT / "packaging" / "vendor").glob("driveauth_edge-*.whl"))
    text = (ROOT / "pyproject.toml").read_text()
    assert "drive-os@v1.2.0" in text and "voice,biometrics" in text


def test_lock_has_nova_rows_and_pinned_nemotron():
    rows = {r.split("|")[0]: r.split("|") for r in _lock_rows()}
    assert rows["silero_vad.onnx"][1] == "@nova/silero_vad.onnx"
    assert rows["nemotron-q8_0"][2] == "b94545b313b3223fda7b2857a52681da813935c2127643d1e9ff0c23d988089c"
    assert rows["nemotron-f16"][2].startswith("f21a0cea") and rows["nemotron-f32"][2].startswith("fbbc82e8")
    assert "53ce288f69326b415aeef030cfcb02a08a8096dd" in rows["nemotron-f16"][3]


def test_dry_run_fetches_only_the_selected_quant(tmp_path):
    out = _dry(tmp_path).stdout
    assert "ensure nemotron-q8_0" in out and "ensure nemotron-f16" not in out
    assert "ensure transcribe-cuda" not in out
    out = _dry(tmp_path, "--cuda").stdout
    assert "ensure nemotron-f16" in out and "ensure nemotron-q8_0" not in out and "ensure transcribe-cuda" in out
    out = _dry(tmp_path, env={"NEMOTRON_QUANT": "f32"}).stdout
    assert "ensure nemotron-f32" in out


def test_unknown_quant_fails_before_anything_runs(tmp_path):
    r = _dry(tmp_path, env={"NEMOTRON_QUANT": "fp16"})
    assert r.returncode == 2 and "q8_0, f16, f32" in r.stderr and "STEP" not in r.stdout


def test_transcribe_wheels_are_pinned():
    text = (ROOT / "pyproject.toml").read_text()
    assert "transcribe-cpp==0.4.2" in text and "transcribe-cpp-native==0.4.2" in text


def test_cuda_step_is_skipped_without_the_flag(tmp_path):
    out = _dry(tmp_path).stdout
    assert "STEP cuda:" in out and "skipped (no --cuda)" in out and "TRANSCRIBE_CUDA" not in out


_TOOLS = {"NVCC": "/bin/true", "NVIDIA_SMI": "/bin/true", "PATCHELF": "/bin/true"}


def test_cuda_dry_run_builds_the_pinned_commit(tmp_path):
    r = _dry(tmp_path, "--cuda", env=_TOOLS)
    out = r.stdout
    assert r.returncode == 0, r.stderr
    assert "handy-computer/transcribe.cpp" in out and "adfc502" in out
    # transcribe.cpp forces GGML_CUDA / BUILD_SHARED_LIBS from its own options, so only these switch CUDA on
    for flag in ("-DTRANSCRIBE_CUDA=ON", "-DTRANSCRIBE_BUILD_SHARED=ON", "-DTRANSCRIBE_GGML_BACKEND_DL=ON",
                 "-DTRANSCRIBE_BUILD_TESTS=OFF", "-DTRANSCRIBE_BUILD_EXAMPLES=OFF"):
        assert flag in out, flag
    assert "-DGGML_CUDA" not in out and "--target transcribe" not in out   # backend modules are separate targets
    assert "ok   CUDA library" not in out


def _assert_cuda_stops(r, message):
    assert r.returncode == 1
    assert message in r.stderr
    assert "ok   CUDA library" not in r.stdout and "cmake -S" not in r.stdout


def test_cuda_without_nvcc_stops_cleanly(tmp_path):
    _assert_cuda_stops(_dry(tmp_path, "--cuda", env={**_TOOLS, "NVCC": "/nonexistent/nvcc"}), "nvcc not found")


def test_cuda_without_nvidia_smi_stops_cleanly(tmp_path):
    _assert_cuda_stops(_dry(tmp_path, "--cuda", env={**_TOOLS, "NVIDIA_SMI": "/nonexistent/nvidia-smi"}),
                       "nvidia-smi not found")


def test_cuda_without_patchelf_stops_cleanly(tmp_path):
    _assert_cuda_stops(_dry(tmp_path, "--cuda", env={**_TOOLS, "PATCHELF": "/nonexistent/patchelf"}),
                       "install patchelf and re-run setup.sh --cuda")


def test_cuda_rerun_does_not_rebuild(tmp_path):
    lib = tmp_path / "prefix" / "data" / "nova-cabin" / "models" / "transcribe-cuda" / "libtranscribe.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"")
    r = _dry(tmp_path, "--cuda", env=_TOOLS)
    assert r.returncode == 0, r.stderr
    assert "ok   CUDA library present" in r.stdout and "cmake -S" not in r.stdout and "git clone --quiet https://github.com/handy" not in r.stdout


def test_realsense_step_needs_a_camera(tmp_path):
    out = _dry(tmp_path).stdout
    assert "STEP realsense:" in out and "no F455 connected" in out


def test_realsense_dry_run_builds_for_the_venv_python(tmp_path):
    out = _dry(tmp_path, env={"SETUP_F455": "1"}).stdout
    assert "--branch v3.6.1" in out and "-DRSID_PY=ON" in out and "-DRSID_PREVIEW=ON" in out
    assert "-DPYTHON_EXECUTABLE=" in out and "/venv/bin/python" in out and "-DCMAKE_POLICY_VERSION_MINIMUM=3.5" in out


def test_help_prints_the_whole_header():
    r = subprocess.run(["bash", str(SETUP), "--help"], check=False, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0
    for word in ("--cuda", "NEMOTRON_QUANT", "SETUP_PKG", "SETUP_F455", "RSID_REPO", "NVCC", "PATCHELF"):
        assert word in r.stdout
    assert "set -euo" not in r.stdout


def _pick(*args):
    fn = subprocess.run(["sed", "-n", "/^nemotron_env_pick() {/,/^}/p", str(SETUP)], capture_output=True, text=True).stdout
    assert fn
    r = subprocess.run(["bash", "-c", fn + '\nnemotron_env_pick "$@"', "x", *args], capture_output=True, text=True, check=True)
    return r.stdout


def test_nemotron_env_pick_never_pairs_f16_with_cpu_wheel(tmp_path):
    f16, q8 = tmp_path / "f16.gguf", tmp_path / "q8.gguf"
    f16.write_text("x")
    assert _pick("1", "", str(f16), str(q8)) == ""
    q8.write_text("x")
    assert _pick("1", "", str(f16), str(q8)) == str(q8)
    assert _pick("1", "/lib/libtranscribe.so", str(f16), str(q8)) == str(f16)
    assert _pick("0", "", str(q8), str(q8)) == str(q8)
    assert _pick("0", "", str(tmp_path / "missing"), str(q8)) == ""


def test_cuda_step_rejects_unloadable_library():
    text = SETUP.read_text()
    assert "grep 'not found'" in text and "CUDA library cannot load" in text


def test_demo_host_check_and_later_pairing(tmp_path):
    host = _dry(tmp_path, "--demo", "--host-check")
    assert host.returncode == 0, host.stderr
    assert re.findall(r"STEP (\w+):", host.stdout) == ["preflight", "inference", "summary", "check"]
    assert "pi setup" not in host.stdout
    pair = _dry(tmp_path, "--demo", "--pair-only", "--pi", "peripheral", "--resume")
    assert pair.returncode == 0, pair.stderr
    assert re.findall(r"STEP (\w+):", pair.stdout) == ["pair", "summary", "check"]
    assert "--source local" in pair.stdout and "--no-frame" in pair.stdout
    assert _dry(tmp_path, "--demo", "--pair-only", env={"PI_TARGET": ""}).returncode == 2


def test_thor_demo_auto_installs_jetson_onnxruntime_gpu_and_links_driveos_models():
    text = SETUP.read_text()
    assert 'elif [[ "$profile" == demo && "$(uname -m)" == aarch64 ]]; then' in text
    assert 'https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple' in text
    assert 'onnxruntime-gpu==1.24.0' in text
    assert 'default_driveos="${XDG_DATA_HOME:-$HOME/.local/share}/drive-os/models"' in text
    assert 'ln -s "$entry" "$MODELS/$base"' in text
