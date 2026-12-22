#!/usr/bin/env bash
# Prepare/check the shared Thor model root and run Nova's existing TRT/STT services.
# A first broker start builds a missing engine. Use `build-trt` only when that is intended.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NOVA_HOME="${NOVA_HOME:-$HOME/.nova}"
NOVA_CONFIG="${NOVA_CONFIG:-$NOVA_HOME/config/thor.env}"
NOVA_MODEL_HOME="${NOVA_MODEL_HOME:-$NOVA_HOME/models}"
TRT_CACHE="${TRT_EDGE_CACHE:-$NOVA_MODEL_HOME/trt-edgellm}"
if [[ -z "${TRT_PYTHON:-}" && -d "$TRT_CACHE" ]]; then
  runtime="$(dirname "$(realpath "$TRT_CACHE")")"
  if [[ "$(basename "$runtime")" == trt-edgellm && -x "$runtime/.venv/bin/python" ]]; then
    TRT_PYTHON="$runtime/.venv/bin/python"
  fi
fi
TRT_PYTHON="${TRT_PYTHON:-$ROOT/.venv/bin/python}"
ASR_PYTHON="${ASR_PYTHON:-}"
APP_PYTHON="${APP_PYTHON:-$ROOT/.venv/bin/python}"
ROLES="${TRT_ROLES:-}"
SETUP_LOG=""

usage() {
  cat <<'EOF'
Usage: scripts/thor_setup.sh ACTION
  prepare    create the shared directory layout and a private starter config
  import-runtime FILE  copy only approved non-secret TRT/STT settings from a config file
  adopt-cache PATH     link the central TRT cache path to an existing cache (no copy)
  check      check TRT, ASR and ONNX Runtime availability without loading a model
  start-trt  start an existing compatible engine cache in the foreground
  build-trt  confirm and start the broker, allowing first-time engine compilation
  start-stt  start Cohere transcription in the configured ASR Python environment
  start-all  start TRT (wait until ready) and then Cohere STT together; Ctrl+C stops both

Optional paths are set with NOVA_HOME, NOVA_CONFIG, NOVA_MODEL_HOME, TRT_EDGE_CACHE,
TRT_PYTHON, ASR_PYTHON and APP_PYTHON. The app environment file is never printed.
EOF
}
fail() { printf 'setup: %s\n' "$1" >&2; exit 2; }

resolve_roles() {
  if [[ -z "$ROLES" && -f "$NOVA_CONFIG" ]]; then
    ROLES="$(PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 - "$NOVA_CONFIG" <<'PY'
import sys
from pathlib import Path
from cabin.config import load_dotenv
print(load_dotenv(Path(sys.argv[1])).get("TRT_ROLES", ""))
PY
)"
  fi
  ROLES="${ROLES:-main,vlm}"
  [[ "$ROLES" == main,vlm || "$ROLES" == vlm,main ]] || fail 'Use only main and vlm in the demo profile.'
}

capture_setup() {
  install -d -m 700 "$NOVA_HOME/logs"
  chmod 700 "$NOVA_HOME/logs"
  SETUP_LOG="$NOVA_HOME/logs/setup-$(date +%Y%m%d-%H%M%S)-$$.log"
  (umask 077; : > "$SETUP_LOG")
  exec > >(tee -a "$SETUP_LOG") 2>&1
}

finish_setup() {
  local rc=$?
  trap - EXIT
  if [[ -n "$SETUP_LOG" ]]; then
    printf '\nsetup_exit=%s finished_utc=%s\n' "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    chmod 600 "$SETUP_LOG"
  fi
  return "$rc"
}

action="${1:-help}"
case "$action" in help|-h|--help) usage; exit 0;; prepare|import-runtime|adopt-cache|check|start-trt|build-trt|start-stt|start-all) ;; *) usage >&2; exit 2;; esac
if [[ "$action" == import-runtime && $# -ne 2 ]]; then fail 'import-runtime requires one source config path.'; fi
if [[ "$action" == adopt-cache && $# -ne 2 ]]; then fail 'adopt-cache requires one existing cache path.'; fi
if [[ "$action" != check || "${NOVA_READ_ONLY:-0}" != 1 ]]; then capture_setup; fi
trap finish_setup EXIT

prepare() {
  install -d -m 700 "$NOVA_HOME" "$NOVA_HOME/config" "$NOVA_MODEL_HOME"
  [[ -d "$TRT_CACHE" ]] || install -d -m 700 "$TRT_CACHE"
  if [[ ! -f "$NOVA_CONFIG" ]]; then
    install -m 600 "$ROOT/.env.example" "$NOVA_CONFIG"
    sed -i -e 's/^TRT_MAIN_MAX_INPUT_LEN=.*/TRT_MAIN_MAX_INPUT_LEN=73728/' \
      -e 's/^TRT_MAIN_MAX_KV=.*/TRT_MAIN_MAX_KV=81920/' "$NOVA_CONFIG"
    printf 'Created private starter config at %s. Review it and add credentials to the vault before live use.\n' "$NOVA_CONFIG"
  else
    chmod 600 "$NOVA_CONFIG"
    printf 'Kept existing private config at %s.\n' "$NOVA_CONFIG"
  fi
  install -d -m 700 "$NOVA_MODEL_HOME/huggingface" "$NOVA_MODEL_HOME/phonon" "$NOVA_MODEL_HOME/drive-os"
  printf 'Shared model root: %s\n' "$NOVA_MODEL_HOME"
  printf 'TRT cache root: %s\n' "$TRT_CACHE"
}

import_runtime() {
  local source
  source="$(realpath -e -- "$2")"
  [[ -f "$source" ]] || fail 'Runtime source must be a regular config file.'
  PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 - "$source" "$NOVA_CONFIG" <<'PY'
import os
import sys
import tempfile
from pathlib import Path
from cabin.config import load_dotenv

allowed = {
    "LLM_PROVIDER", "TRT_MODEL", "TRT_ROLES", "TRT_MAIN_MODEL", "TRT_MAIN_DRAFT",
    "TRT_MAIN_SPEC_METHOD", "TRT_MAIN_BATCH", "TRT_MAIN_MAX_INPUT_LEN", "TRT_MAIN_MAX_KV",
    "TRT_MAIN_DRAFT_TOP_K", "TRT_MAIN_VERIFY_TOKENS", "TRT_MAIN_CACHE_SNAPSHOTS",
    "TRT_MAIN_PREEMPTION", "TRT_VLM_MODEL", "TRT_ROUTER_MODEL", "TRT_CACHE_MAX_GB",
    "TRT_THINK", "VLM_TRT_MODEL", "STT_PROVIDER", "CUDA_COHERE_MODEL",
}
src = load_dotenv(Path(sys.argv[1]))
dst = load_dotenv(Path(sys.argv[2]))
selected = {key: src[key] for key in sorted(allowed) if src.get(key)}
dst.update(selected)
target = Path(sys.argv[2])
target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
fd, tmp_name = tempfile.mkstemp(prefix=".thor-config-", dir=target.parent, text=True)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        for key, value in sorted(dst.items()):
            if "\n" in value or "\r" in value:
                raise ValueError("multiline config value rejected")
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            stream.write(f'{key}="{escaped}"\n')
    os.chmod(tmp_name, 0o600)
    os.replace(tmp_name, target)
finally:
    if os.path.exists(tmp_name):
        os.unlink(tmp_name)
print(f"Imported {len(selected)} approved non-secret runtime settings; secret keys were excluded.")
PY
  chmod 600 "$NOVA_CONFIG"
}

adopt_cache() {
  local source destination
  source="$(realpath -e -- "$2")"
  destination="$NOVA_MODEL_HOME/trt-edgellm"
  [[ -d "$source/engines" ]] || fail 'The source must contain an engines directory.'
  if [[ -L "$destination" && "$(realpath -e -- "$destination")" == "$source" ]]; then
    printf 'Central cache link already points to the selected cache.\n'
    return
  fi
  if [[ -d "$destination" && ! -L "$destination" ]]; then
    [[ -z "$(find "$destination" -mindepth 1 -maxdepth 1 -print -quit)" ]] || fail 'Central cache path is not empty; refusing to replace it.'
    rmdir "$destination"
  elif [[ -e "$destination" || -L "$destination" ]]; then
    fail 'Central cache path already exists; refusing to replace it.'
  fi
  ln -s "$source" "$destination"
  printf 'Central model cache link created; existing model files were not copied.\n'
}

check_trt() {
  [[ -n "$TRT_PYTHON" && -x "$TRT_PYTHON" ]] || fail 'Set TRT_PYTHON to the Python environment with tensorrt_edgellm and JetPack bindings.'
  "$TRT_PYTHON" -c 'import tensorrt_edgellm; print("TRT Python: ready")' || fail 'TRT runtime import failed.'
}

resolve_asr_python() {
  if [[ -n "$ASR_PYTHON" ]]; then
    return
  fi
  local candidate
  if [[ -x "$APP_PYTHON" ]] && "$APP_PYTHON" -c 'import torch,transformers,fastapi; import sys; sys.exit(not torch.cuda.is_available())' >/dev/null 2>&1; then
    ASR_PYTHON="$APP_PYTHON"
    return
  fi
  for candidate in "$ROOT/.venv-asr/bin/python" "$(dirname "$ROOT")/nova-cabin/.venv-asr/bin/python"; do
    if [[ -x "$candidate" ]]; then
      ASR_PYTHON="$candidate"
      return
    fi
  done
}

check_asr() {
  resolve_asr_python
  [[ -n "$ASR_PYTHON" && -x "$ASR_PYTHON" ]] || fail 'Set ASR_PYTHON to the Python environment with CUDA PyTorch and Transformers (checked .venv-asr and ../nova-cabin/.venv-asr).'
  "$ASR_PYTHON" -c 'import torch, transformers; print("ASR Python: ready; CUDA:", torch.cuda.is_available())' || fail 'ASR Python imports failed.'
  "$ASR_PYTHON" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || fail 'PyTorch cannot see CUDA in the ASR environment.'
}

prepend_cudnn_lib() {
  local cudnn_lib
  cudnn_lib="$("$ASR_PYTHON" -c 'import glob, os, sys; hits = sorted(d for p in sys.path for d in glob.glob(os.path.join(p, "nvidia", "cudnn", "lib")) if os.path.isdir(d)); print(hits[0] if hits else "")')"
  if [[ -n "$cudnn_lib" ]]; then
    export LD_LIBRARY_PATH="$cudnn_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    printf 'Added cuDNN library path: %s\n' "$cudnn_lib"
  fi
}

prepare_trt_env() {
  export NOVA_HOME NOVA_MODEL_HOME HF_HOME="$NOVA_MODEL_HOME/huggingface" TRT_EDGE_CACHE="$TRT_CACHE"
  export TRT_ROLES="$ROLES"
  unset TRT_MAIN_MODEL TRT_MAIN_DRAFT TRT_MAIN_BATCH TRT_MAIN_MAX_INPUT_LEN TRT_MAIN_MAX_KV TRT_MAIN_SPEC_METHOD
  unset TRT_MAIN_DRAFT_TOP_K TRT_MAIN_VERIFY_TOKENS TRT_MAIN_PREEMPTION TRT_MAIN_CACHE_SNAPSHOTS
  unset TRT_VLM_MODEL TRT_ROUTER_MODEL TRT_CACHE_MAX_GB TRT_THINK
}

verify_cache() (
  cd "$ROOT"
  prepare_trt_env
  export HF_HUB_OFFLINE=1
  timeout 90 "$TRT_PYTHON" -B -m cabin.trt_broker.cache_check "$NOVA_CONFIG" || fail 'Cannot verify cached engines. Check model settings and cache paths. No build attempted.'
)

stop_child() {
  local pid="${1:-}" label="${2:-process}"
  [[ -n "$pid" ]] || return 0
  if kill -0 "$pid" 2>/dev/null; then
    printf 'Stopping %s (pid %s)...\n' "$label" "$pid"
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || return 0
      sleep 0.5
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
}

trt_pid=""
stt_pid=""
cleanup_started=0

stop_all() {
  local rc=$?
  if [[ "$cleanup_started" -eq 1 ]]; then
    return "$rc"
  fi
  cleanup_started=1
  trap - EXIT INT TERM
  stop_child "$stt_pid" "STT"
  stop_child "$trt_pid" "TRT"
  if [[ -n "$SETUP_LOG" ]]; then
    printf '\nsetup_exit=%s finished_utc=%s\n' "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    chmod 600 "$SETUP_LOG"
  fi
  exit "$rc"
}

check_onnx_cuda() {
  local target_py label
  if [[ -n "$APP_PYTHON" && -x "$APP_PYTHON" ]]; then
    target_py="$APP_PYTHON"
    label="app"
  else
    resolve_asr_python
    [[ -n "$ASR_PYTHON" && -x "$ASR_PYTHON" ]] || fail 'Neither APP_PYTHON nor ASR_PYTHON is executable; cannot check ONNX Runtime CUDA providers.'
    target_py="$ASR_PYTHON"
    label="ASR fallback"
  fi
  "$target_py" -c 'import sys,onnxruntime as r; p=r.get_available_providers(); print("ONNX Runtime CUDA providers (" + sys.argv[1] + "):", ", ".join(p)); sys.exit(0 if any(x in p for x in ("CUDAExecutionProvider", "TensorrtExecutionProvider")) else 1)' "$label" \
    || fail "ONNX Runtime in $target_py ($label) has no CUDA or TensorRT execution provider. Install onnxruntime-gpu in that environment."
}

case "$action" in
  prepare) prepare ;;
  import-runtime) import_runtime "$@" ;;
  adopt-cache) adopt_cache "$@" ;;
  check)
    [[ -f "$NOVA_CONFIG" ]] || fail 'Run prepare first.'
    resolve_roles
    [[ "$(stat -c %a "$NOVA_CONFIG")" == 600 ]] || fail 'Config must have mode 0600.'
    check_trt
    check_asr
    if [[ -d "$TRT_CACHE/engines" ]]; then
      printf 'Engine cache directory exists at the configured root.\n'
    else
      printf 'No engine cache found at the configured root.\nFirst build requires explicit build-trt and can take tens of minutes.\n'
    fi
    check_onnx_cuda
    verify_cache
    ;;
  start-trt|build-trt)
    [[ -f "$NOVA_CONFIG" ]] || fail 'Run prepare and configure the runtime first.'
    resolve_roles
    check_trt
    if [[ "$action" == start-trt && -z "$(find "$TRT_CACHE/engines" -type f -size +0c -print -quit)" ]]; then
      fail 'No engine cache. Run check, inspect the model settings, then explicitly use build-trt.'
    fi
    if [[ "$action" == start-trt ]]; then
      verify_cache
      export HF_HUB_OFFLINE=1
      printf 'Review the private model/shape settings against the cache manifest before starting. Roles: %s.\n' "$ROLES"
      printf 'Confirm the verified cache by typing START %s: ' "$ROLES"
      read -r reply
      [[ "$reply" == "START $ROLES" ]] || fail 'Startup not confirmed.'
    fi
    if [[ "$action" == build-trt ]]; then
      printf 'This starts the broker and permits missing engines to compile in %s. Roles: %s.\n' "$TRT_CACHE" "$ROLES"
      printf 'Confirm by typing BUILD %s: ' "$ROLES"
      read -r reply
      [[ "$reply" == "BUILD $ROLES" ]] || fail 'Build not confirmed.'
    fi
    cd "$ROOT"
    prepare_trt_env
    # Engine shape and model settings are read only from the private config. Never
    # inject defaults here: a mismatch can trigger an expensive engine rebuild.
    "$TRT_PYTHON" -m cabin.trt_broker --env "$NOVA_CONFIG" --roles "$ROLES"
    ;;
  start-stt)
    [[ -f "$NOVA_CONFIG" ]] || fail 'Run prepare and configure the runtime first.'
    check_asr
    prepend_cudnn_lib
    cd "$ROOT"
    export NOVA_HOME NOVA_MODEL_HOME HF_HOME="$NOVA_MODEL_HOME/huggingface" HF_HUB_CACHE="$NOVA_MODEL_HOME/huggingface/hub"
    "$ASR_PYTHON" scripts/stt_cuda_server.py --host 127.0.0.1 --port "${STT_PORT:-8766}" --default-model cuda_cohere --preload
    ;;
  start-all)
    [[ -f "$NOVA_CONFIG" ]] || fail 'Run prepare and configure the runtime first.'
    resolve_roles
    check_trt
    check_asr
    [[ -d "$TRT_CACHE/engines" && -n "$(find "$TRT_CACHE/engines" -type f -size +0c -print -quit)" ]] || fail 'No engine cache. Run check, inspect the model settings, then explicitly use build-trt.'
    verify_cache
    printf 'Review the private model/shape settings against the cache manifest before starting. Roles: %s.\n' "$ROLES"
    printf 'Confirm the verified cache by typing START %s: ' "$ROLES"
    read -r reply
    [[ "$reply" == "START $ROLES" ]] || fail 'Startup not confirmed.'
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap stop_all EXIT
    cd "$ROOT"
    stt_port="${STT_PORT:-8766}"
    if python3 -c 'import socket,sys; s=socket.socket(); s.settimeout(2); sys.exit(s.connect_ex(("localhost",int(sys.argv[1]))))' "$stt_port"; then
      fail 'Speech port already occupied. Check the running service before starting another.'
    fi
    trt_timeout="${TRT_READY_TIMEOUT_S:-180}"
    stt_timeout="${STT_READY_TIMEOUT_S:-120}"
    stt_health_url="${STT_HEALTH_URL:-http://localhost:$stt_port/healthz}"
    (
      prepare_trt_env
      export HF_HUB_OFFLINE=1
      exec "$TRT_PYTHON" -m cabin.trt_broker --env "$NOVA_CONFIG" --roles "$ROLES"
    ) &
    trt_pid=$!
    printf 'Waiting up to %ss for TRT broker (pid %s)...\n' "$trt_timeout" "$trt_pid"
    elapsed=0
    trt_ready=0
    while (( elapsed < trt_timeout )); do
      kill -0 "$trt_pid" 2>/dev/null || fail 'TRT broker exited before becoming ready.'
      if timeout 6 "$TRT_PYTHON" -m cabin.trt_broker --env "$NOVA_CONFIG" --check 2>/dev/null |
          python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(not (d.get("ok") and all(d["engines"][role]["ready"] for role in ("main","vlm"))))' 2>/dev/null; then
        trt_ready=1
        break
      fi
      sleep 2
      elapsed=$((elapsed + 2))
    done
    (( trt_ready == 1 )) || fail "TRT broker did not become ready within ${trt_timeout}s."
    printf 'TRT broker ready. Starting Cohere STT...\n'
    (
      prepend_cudnn_lib
      export NOVA_HOME NOVA_MODEL_HOME HF_HOME="$NOVA_MODEL_HOME/huggingface" HF_HUB_CACHE="$NOVA_MODEL_HOME/huggingface/hub"
      exec "$ASR_PYTHON" scripts/stt_cuda_server.py --host 127.0.0.1 --port "${STT_PORT:-8766}" --default-model cuda_cohere --preload
    ) &
    stt_pid=$!
    elapsed=0
    stt_ready=0
    while (( elapsed < stt_timeout )); do
      kill -0 "$stt_pid" 2>/dev/null || fail 'STT server exited before becoming ready.'
      if curl -fsS --max-time 3 --noproxy localhost,127.0.0.1 "$stt_health_url" 2>/dev/null |
          python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(not (d.get("ok") and "cuda_cohere" in d["loaded_models"]))' 2>/dev/null; then
        stt_ready=1
        break
      fi
      sleep 2
      elapsed=$((elapsed + 2))
    done
    (( stt_ready == 1 )) || fail "STT server did not become ready within ${stt_timeout}s."
    printf 'All Thor services ready (TRT + STT). Press Ctrl+C to stop both.\n'
    while kill -0 "$trt_pid" 2>/dev/null && kill -0 "$stt_pid" 2>/dev/null; do
      sleep 1
    done
    fail 'One of the Thor services exited unexpectedly; stopping remaining service.'
    ;;
esac
