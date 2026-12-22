"""Tests for scripts/thor_setup.sh: ONNX CUDA check target, ASR auto-discovery, and cuDNN path setup."""
from __future__ import annotations

import http.server
import os
import signal
import stat
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "thor_setup.sh"


def _make_stub(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    nova_home = tmp_path / "nova-home"
    return {
        **os.environ,
        "NOVA_HOME": str(nova_home),
        "NOVA_CONFIG": str(nova_home / "config" / "thor.env"),
        "NOVA_MODEL_HOME": str(nova_home / "models"),
        "TRT_EDGE_CACHE": str(nova_home / "models" / "trt-edgellm"),
        **extra,
    }


def _prepare_cfg(tmp_path: Path, env: dict[str, str]) -> None:
    cfg = Path(env["NOVA_CONFIG"])
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("TRT_ROLES=main,vlm\n", encoding="utf-8")
    cfg.chmod(0o600)


def test_thor_setup_bash_syntax():
    res = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_check_validates_onnx_cuda_in_app_python_not_asr_python(tmp_path):
    # TRT always passes
    trt_py = _make_stub(tmp_path / "trt_py", 'echo "TRT Python: ready"')
    # ASR passes CUDA torch + even claims CUDAExecutionProvider if queried
    asr_py = _make_stub(
        tmp_path / "asr_py",
        'case "$*" in\n'
        '  *"torch, transformers"*) echo "ASR Python: ready; CUDA: True"; exit 0 ;;\n'
        '  *"cuda.is_available"*) exit 0 ;;\n'
        '  *"onnxruntime"*) echo "ONNX Runtime CUDA providers (ASR): CUDAExecutionProvider"; exit 0 ;;\n'
        'esac\nexit 0',
    )
    # APP python reports CPU-only ONNX -> `check` must FAIL!
    app_cpu = _make_stub(
        tmp_path / "app_cpu",
        'echo "ONNX Runtime CUDA providers (app): CPUExecutionProvider"; exit 1',
    )
    env_fail = _env(tmp_path, TRT_PYTHON=str(trt_py), ASR_PYTHON=str(asr_py), APP_PYTHON=str(app_cpu))
    _prepare_cfg(tmp_path, env_fail)
    res_fail = subprocess.run(["bash", str(SCRIPT), "check"], env=env_fail, capture_output=True, text=True, check=False)
    assert res_fail.returncode != 0
    combined = res_fail.stdout + res_fail.stderr
    assert "CPUExecutionProvider" in combined
    assert "onnxruntime-gpu" in combined
    assert str(app_cpu) in combined

    # Now APP python reports CUDAExecutionProvider -> `check` must PASS!
    app_gpu = _make_stub(
        tmp_path / "app_gpu",
        'echo "ONNX Runtime CUDA providers (app): TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider"; exit 0',
    )
    env_ok = _env(tmp_path, TRT_PYTHON=str(trt_py), ASR_PYTHON=str(asr_py), APP_PYTHON=str(app_gpu))
    res_ok = subprocess.run(["bash", str(SCRIPT), "check"], env=env_ok, capture_output=True, text=True, check=False)
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
    assert "ONNX Runtime CUDA providers (app):" in res_ok.stdout
    assert "CUDAExecutionProvider" in res_ok.stdout


def test_start_stt_prepends_cudnn_lib_to_ld_library_path(tmp_path):
    cudnn_dir = tmp_path / "site-packages" / "nvidia" / "cudnn" / "lib"
    cudnn_dir.mkdir(parents=True)
    # Stub ASR python: reports torch/cuda ok, prints cudnn_dir on glob probe, prints LD_LIBRARY_PATH when launching server.
    asr_py = _make_stub(
        tmp_path / "asr_cudnn_py",
        f'if [[ "$1" == "-c" ]]; then\n'
        f'  case "$2" in\n'
        f'    *"torch, transformers"*) echo "ASR Python: ready; CUDA: True"; exit 0 ;;\n'
        f'    *"cuda.is_available"*) exit 0 ;;\n'
        f'    *"nvidia"*"cudnn"*) echo "{cudnn_dir}"; exit 0 ;;\n'
        f'  esac\n'
        f'fi\n'
        f'printf "LAUNCH_LD=%s\\n" "${{LD_LIBRARY_PATH:-}}"\n'
        f'printf "LAUNCH_ARGS=%s\\n" "$*"\n'
        f'exit 0',
    )
    env = _env(tmp_path, ASR_PYTHON=str(asr_py), LD_LIBRARY_PATH="/existing/lib")
    _prepare_cfg(tmp_path, env)
    res = subprocess.run(["bash", str(SCRIPT), "start-stt"], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    assert f"Added cuDNN library path: {cudnn_dir}" in res.stdout
    assert f"LAUNCH_LD={cudnn_dir}:/existing/lib" in res.stdout
    assert "scripts/stt_cuda_server.py --host 127.0.0.1 --port 8766 --default-model cuda_cohere --preload" in res.stdout


def test_start_all_waits_for_trt_then_starts_stt_and_cleans_up(tmp_path):
    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true,"loaded_models":["cuda_cohere"]}')

        def log_message(self, format, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cudnn_dir = tmp_path / "site-packages" / "nvidia" / "cudnn" / "lib"
        cudnn_dir.mkdir(parents=True)
        trt_pid_file = tmp_path / "trt.pid"
        stt_pid_file = tmp_path / "stt.pid"
        trt_py = _make_stub(
            tmp_path / "trt_all_py",
            f'case "$*" in\n'
            f'  *"cabin.trt_broker.cache_check"*) exit 0 ;;\n'
            f'  *"import tensorrt_edgellm"*) echo "TRT Python: ready"; exit 0 ;;\n'
            '''  *"--check"*) echo '{"ok":true,"engines":{"main":{"ready":true},"vlm":{"ready":true}}}'; exit 0 ;;\n'''
            f'esac\n'
            f'echo $$ > "{trt_pid_file}"\n'
            f'trap "exit 0" TERM INT\n'
            f'while true; do sleep 0.2; done',
        )
        asr_py = _make_stub(
            tmp_path / "asr_all_py",
            f'if [[ "$1" == "-c" ]]; then\n'
            f'  case "$2" in\n'
            f'    *"torch, transformers"*) echo "ASR Python: ready; CUDA: True"; exit 0 ;;\n'
            f'    *"cuda.is_available"*) exit 0 ;;\n'
            f'    *"nvidia"*"cudnn"*) echo "{cudnn_dir}"; exit 0 ;;\n'
            f'  esac\n'
            f'fi\n'
            f'echo $$ > "{stt_pid_file}"\n'
            f'printf "STT_LD=%s\\n" "${{LD_LIBRARY_PATH:-}}"\n'
            f'trap "exit 0" TERM INT\n'
            f'while true; do sleep 0.2; done',
        )
        env = _env(
            tmp_path,
            TRT_PYTHON=str(trt_py),
            ASR_PYTHON=str(asr_py),
            STT_PORT="0",  # stub process does not bind a real speech port
            STT_HEALTH_URL=f"http://127.0.0.1:{port}/healthz",
            TRT_READY_TIMEOUT_S="10",
            STT_READY_TIMEOUT_S="10",
            LD_LIBRARY_PATH="/base/lib",
        )
        _prepare_cfg(tmp_path, env)
        (Path(env["TRT_EDGE_CACHE"]) / "engines").mkdir(parents=True)

        (Path(env["TRT_EDGE_CACHE"]) / "engines" / "fixture").write_bytes(b"fixture")
        proc = subprocess.Popen(
            ["bash", str(SCRIPT), "start-all"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdin is not None
        proc.stdin.write("START main,vlm\n")
        proc.stdin.flush()
        proc.stdin.close()

        assert proc.stdout is not None
        lines: list[str] = []
        ready = False
        deadline = time.time() + 15
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if "All Thor services ready (TRT + STT)" in line:
                ready = True
                break
        assert ready, "".join(lines)
        proc.send_signal(signal.SIGINT)
        rest, _ = proc.communicate(timeout=10)
        out = "".join(lines) + (rest or "")

        assert f"Added cuDNN library path: {cudnn_dir}" in out
        assert f"STT_LD={cudnn_dir}:/base/lib" in out
        assert "Stopping STT" in out
        assert "Stopping TRT" in out
        assert trt_pid_file.is_file() and stt_pid_file.is_file()
        for pid_file in (trt_pid_file, stt_pid_file):
            pid = int(pid_file.read_text().strip())
            try:
                os.kill(pid, 0)
                raise AssertionError(f"child process {pid} still alive after SIGINT")
            except ProcessLookupError:
                pass
    finally:
        server.shutdown()
        server.server_close()


def test_start_trt_rejects_unrelated_cache_before_confirmation(tmp_path):
    trt = _make_stub(tmp_path / "trt", 'case "$*" in *cache_check*) exit 1 ;; esac')
    env = _env(tmp_path, TRT_PYTHON=str(trt))
    _prepare_cfg(tmp_path, env)
    engines = Path(env["TRT_EDGE_CACHE"]) / "engines"
    engines.mkdir(parents=True, exist_ok=True)
    (engines / "unrelated").write_text("cached")
    result = subprocess.run(["bash", str(SCRIPT), "start-trt"], env=env, input="",
                            text=True, capture_output=True, timeout=10)
    assert result.returncode != 0
    assert "No build attempted" in result.stdout + result.stderr
    assert "typing START" not in result.stdout
