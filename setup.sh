#!/usr/bin/env bash
# Nova Cabin setup for a fresh Raspberry Pi 5 (also works on a Linux laptop). Idempotent: re-run it any time.
#
#   ./setup.sh               full setup (asks before using sudo or installing uv)
#   ./setup.sh --demo --pi TARGET   Thor cockpit and LAN peripheral setup
#   ./setup.sh --dev --pi TARGET    laptop cockpit and LAN peripheral setup
#   ./setup.sh --demo --host-check  verify installed Thor without pairing a Pi
#   ./setup.sh --demo --pair-only --pi TARGET  provision LAN peripherals later
#   ./setup.sh --resume             retry incomplete steps for the same options
#   ./setup.sh --yes         answer yes to every question (non-interactive)
#   ./setup.sh --no-apt      skip system packages (they are never installed without a yes)
#   ./setup.sh --check       only run the doctor (scripts/doctor.py) and exit
#   ./setup.sh --cuda        also use the CUDA speech library (needs an NVIDIA GPU); picks the f16 model
#
# Environment:
#   NEMOTRON_QUANT=<q>       Nemotron speech model quantization: q8_0 (default), f16 (default with --cuda), f32
#   SETUP_DRY_RUN=1          print every step and command, execute nothing
#   SETUP_STEPS="a b"        run only the named steps (preflight apt uv venv requirements driveos driveauth models cuda
#                            realsense audio map env desktop check); default is all of them
#   SETUP_PREFIX=<dir>       keep the venv, models, caches and scratch under <dir>; touches nothing else
#                            (no .env, no desktop entry, no audio routing)
#   SETUP_PKG=apt|pacman     system package manager to use (default: detected from the OS)
#   SETUP_F455=1|0           treat the RealSense F455 camera as connected (1) or absent (0); default: detect it
#   RSID_REPO=<dir>          where the RealSense ID SDK is cloned and built (default ~/repos/RealSenseID)
#   NVCC, NVIDIA_SMI, PATCHELF=<path>
#                            tools the --cuda step uses (defaults: nvcc, nvidia-smi, patchelf from PATH)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY="${SETUP_DRY_RUN:-0}"
SETUP_START_TS="$(date +%s)"
SETUP_LOG=""

capture_setup() {
  [[ "$DRY" == 1 || -n "${NOVA_STEP:-}" ]] && return 0
  local log_dir="${XDG_DATA_HOME:-$HOME/.local/share}/nova-cabin/logs"
  [[ -z "${NOVA_CABIN_DATA:-}" ]] || log_dir="$NOVA_CABIN_DATA/logs"
  [[ -z "${SETUP_PREFIX:-}" ]] || log_dir="$SETUP_PREFIX/data/nova-cabin/logs"
  mkdir -p "$log_dir"
  chmod 700 "$log_dir"
  SETUP_LOG="$log_dir/setup-$(date +%Y%m%d-%H%M%S)-$$.log"
  (umask 077; : > "$SETUP_LOG")
  exec 3>&1 4>&2
  exec > >(tee -a "$SETUP_LOG") 2>&1
}

finish_setup() {
  local rc=$?
  trap - EXIT
  if [[ -n "$SETUP_LOG" ]]; then
    printf '\nsetup_exit=%s elapsed_seconds=%s\n' "$rc" "$(( $(date +%s) - SETUP_START_TS ))"
    chmod 600 "$SETUP_LOG"
  fi
  return "$rc"
}



PREFIX="${SETUP_PREFIX:-}"
YES=0
NO_APT=0
CHECK_ONLY=0
CUDA=0

args=("$@")
phase=full
profile=auto
resume=0
pi_target="${PI_TARGET:-}"
while (($#)); do
  arg="$1"
  shift
  case "$arg" in
    --host-check|--pair-only)
      [[ "$phase" == full ]] || { echo "Choose one setup phase" >&2; exit 2; }
      phase="$arg" ;;
    --demo) profile=demo ;;
    --dev) profile=dev ;;
    --resume) resume=1 ;;
    --pi) pi_target="${1:?supply a Pi SSH target}"; shift ;;
    --yes|-y) YES=1 ;;
    --no-apt) NO_APT=1 ;;
    --check) CHECK_ONLY=1 ;;
    --cuda) CUDA=1 ;;
    -h|--help) sed -n '2,${/^#/!q;p}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

capture_setup
trap finish_setup EXIT

if [[ "$CUDA" == 1 ]]; then NEMOTRON_QUANT="${NEMOTRON_QUANT:-f16}"; else NEMOTRON_QUANT="${NEMOTRON_QUANT:-q8_0}"; fi
case "$NEMOTRON_QUANT" in
  q8_0|f16|f32) ;;
  *) echo "unknown NEMOTRON_QUANT: $NEMOTRON_QUANT (allowed: q8_0, f16, f32)" >&2; exit 2 ;;
esac

DRIVEOS_REF="v1.2.0"
DRIVEOS_REPO="https://github.com/Senthi1Kumar/drive-os.git"
APT_PACKAGES="libportaudio2 espeak-ng gpsd gpsd-clients libspeexdsp1 python3-venv"
APT_BUILD_PACKAGES="git curl cmake patchelf build-essential portaudio19-dev"
PACMAN_PACKAGES="portaudio espeak-ng gpsd speexdsp python git curl cmake patchelf base-devel"

if [[ -n "$PREFIX" ]]; then
  PREFIX="${PREFIX/#\~/$HOME}"
  VENV="$PREFIX/venv"
  SCRATCH="$PREFIX/scratch"
  export XDG_DATA_HOME="$PREFIX/data" XDG_CONFIG_HOME="$PREFIX/config" XDG_CACHE_HOME="$PREFIX/cache"
  export HF_HOME="$PREFIX/hf" UV_CACHE_DIR="$PREFIX/uv-cache"
else
  VENV="$ROOT/.venv"
  SCRATCH="$HOME/.cache/nova-cabin"
fi
if [[ "$profile" == auto ]]; then
  profile=desktop
  if [[ -r /proc/device-tree/model ]]; then
    if grep -aiq 'Thor' /proc/device-tree/model; then profile=demo
    elif grep -aiq 'Raspberry Pi' /proc/device-tree/model; then profile=pi; fi
  fi
fi
if [[ "$profile" == demo && -z "$PREFIX" ]]; then
  export NOVA_HOME="${NOVA_HOME:-$HOME/.nova}"
  export NOVA_MODEL_HOME="${NOVA_MODEL_HOME:-$NOVA_HOME/models}"
  export HF_HOME="${HF_HOME:-$NOVA_MODEL_HOME/huggingface}"
fi
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
if [[ -n "${NOVA_MODEL_HOME:-}" ]]; then
  NOVA_MODELS="${NOVA_MODEL_HOME/#\~/$HOME}"
  MODELS="$NOVA_MODELS/drive-os"
  HF_DEFAULT="$NOVA_MODELS/huggingface"
else
  MODELS="$DATA_HOME/drive-os/models"
  NOVA_MODELS="$DATA_HOME/nova-cabin/models"
  HF_DEFAULT="$HOME/.cache/huggingface"
fi
HUB="${HF_HUB_CACHE:-${HF_HOME:-$HF_DEFAULT}/hub}"
DRIVEOS_SRC="$SCRATCH/drive-os-src"
UV=""
CUDA_LIB=""
TRANSCRIBE_CUDA_REPO="https://github.com/handy-computer/transcribe.cpp"
TRANSCRIBE_CUDA_REF="adfc502"
FAILED=()
STEP_IDX=0
STEP_TOTAL=15

say()  { printf '%s\n' "$*"; }
ok()   { printf '  ok   %s\n' "$*"; }
warn() { printf '  warn %s\n' "$*" >&2; }
bad()  { printf '  FAIL %s\n' "$*" >&2; FAILED+=("$*"); }

run() {
  if [[ "$DRY" == 1 ]]; then printf '  + %s\n' "$*"; else "$@"; fi
}

fmt_dur() {
  local s="${1:-0}"
  printf '%d:%02d' $((s / 60)) $((s % 60))
}

step() {
  if [[ "$DRY" == 1 ]]; then
    printf '[dry-run] STEP %s: %s\n' "$1" "$2"
    return 0
  fi
  STEP_IDX=$((STEP_IDX + 1))
  local total="${STEP_TOTAL:-15}"
  (( total < STEP_IDX )) && total="$STEP_IDX"
  local done_steps=$((STEP_IDX - 1))
  local pct=$(( STEP_IDX * 100 / total ))
  local filled=$(( pct * 20 / 100 ))
  local empty=$(( 20 - filled ))
  local bar="" i
  for ((i=0; i<filled; i++)); do bar+="█"; done
  for ((i=0; i<empty; i++)); do bar+="░"; done
  local elapsed=$(( $(date +%s) - ${SETUP_START_TS:-$(date +%s)} ))
  local eta_str="--:--"
  if (( done_steps >= 1 && elapsed > 0 )); then
    eta_str="~$(fmt_dur $(( elapsed * (total - done_steps) / done_steps )))"
  fi
  printf '\n[%2d/%2d] %s %3d%%  elapsed %s  ETA %s  ==> %s: %s\n' \
    "$STEP_IDX" "$total" "$bar" "$pct" "$(fmt_dur "$elapsed")" "$eta_str" "$1" "$2"
}

ask() {
  # ask "question" -> 0 on yes. Never blocks without a terminal: no yes flag and no tty means no.
  [[ "$YES" == 1 ]] && return 0
  [[ "$DRY" == 1 ]] && { printf '  ? %s [would ask]\n' "$1"; return 0; }
  [[ -t 0 ]] || return 1
  local answer=""
  read -r -p "$1 [Y/n] " answer || answer=n
  case "${answer:-Y}" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

pip_install() {
  if [[ -n "$UV" ]]; then run "$UV" pip install --python "$VENV/bin/python" "$@"
  else run "$VENV/bin/python" -m pip install "$@"; fi
}

uv_sync() {
  local extra=("$@") lock=()
  [[ -f "$ROOT/uv.lock" ]] && lock=(--frozen)
  if [[ "$profile" == demo ]]; then
    [[ -n "$UV" ]] || { bad "Install uv to preserve the Thor GPU runtime"; return 1; }
    extra+=(--no-install-package onnxruntime)
  fi
  if [[ -n "$UV" ]]; then
    run env UV_PROJECT_ENVIRONMENT="$VENV" "$UV" sync --project "$ROOT" --no-dev --inexact "${lock[@]}" "${extra[@]}"
  elif [[ "$*" == *"--extra pi"* ]]; then
    run "$VENV/bin/python" -m pip install -e "$ROOT[pi]"
  else
    run "$VENV/bin/python" -m pip install -e "$ROOT"
  fi
}

drive_src() {
  # Shallow clone of the pinned DriveOS tag: build_parakeet.sh and pi_audio_setup.sh live there.
  if [[ -f "$DRIVEOS_SRC/scripts/build_parakeet.sh" ]]; then return 0; fi
  run mkdir -p "$SCRATCH"
  run git clone --quiet --depth 1 --branch "$DRIVEOS_REF" "$DRIVEOS_REPO" "$DRIVEOS_SRC"
}

lock_rows() {
  grep -v '^[[:space:]]*#' "$ROOT/models.lock" | grep -v '^[[:space:]]*$' || true
}

lock_path() {
  # Resolve a lock path (with optional @hf/ prefix and glob) to an existing file, or print nothing.
  local rel="$1" pat f
  case "$rel" in
    @hf/*) pat="$HUB/${rel#@hf/}" ;;
    @nova/*) pat="$NOVA_MODELS/${rel#@nova/}" ;;
    *) pat="$MODELS/$rel" ;;
  esac
  # newest first, so a newer Phonon snapshot wins over a stale one
  while IFS= read -r f; do [[ -f "$f" ]] && { printf '%s' "$f"; return 0; }; done \
    < <(compgen -G "$pat" | while IFS= read -r g; do printf '%s\t%s\n' "$(stat -c %Y "$g" 2>/dev/null || echo 0)" "$g"; done \
        | sort -rn | cut -f2-)
  return 0
}

lock_dest() {
  # Where a downloaded lock row is stored.
  case "$1" in
    @nova/*) printf '%s' "$NOVA_MODELS/${1#@nova/}" ;;
    *) printf '%s' "$MODELS/$1" ;;
  esac
}

lock_wanted() {
  # lock_wanted NAME: 0 when the row should be fetched on this run.
  case "$1" in
    nemotron-*) [[ "$1" == "nemotron-$NEMOTRON_QUANT" ]] ;;
    transcribe-cuda) [[ "$CUDA" == 1 ]] ;;
    *) return 0 ;;
  esac
}

env_value() {
  # env_value NAME: the value of NAME in .env, read without sourcing it (it may hold secrets).
  local line v
  [[ -f "$ROOT/.env" ]] || return 0
  line="$(grep -E "^${1}=" "$ROOT/.env" | head -n1 || true)"
  [[ -n "$line" ]] || return 0
  v="${line#*=}"
  v="${v%%[[:space:]]#*}"
  v="${v#"${v%%[![:space:]]*}"}"; v="${v%"${v##*[![:space:]]}"}"
  v="${v#[\"\']}"; v="${v%[\"\']}"
  printf '%s' "${v/#\~/$HOME}"
}

lock_file() {
  # lock_file NAME REL SHA: the row's file; a model that .env points at elsewhere counts when its sha256 matches.
  local name="$1" rel="$2" sha="$3" file var alt
  file="$(lock_path "$rel")"
  if [[ -z "$file" && "$sha" != "-" ]]; then
    case "$name" in
      nemotron-*) var=NEMOTRON_MODEL ;;
      silero_vad.onnx) var=SILERO_MODEL ;;
      smart-turn-v3.2-cpu.onnx) var=SMART_TURN_MODEL ;;
      *) var="" ;;
    esac
    if [[ -n "$var" ]]; then
      alt="$(env_value "$var")"
      if [[ -n "$alt" && -f "$alt" && "$(sha256_of "$alt")" == "$sha" ]]; then file="$alt"; fi
    fi
  fi
  printf '%s' "$file"
}

nemotron_file_for() {
  # nemotron_file_for QUANT: the models.lock destination of the nemotron-QUANT row under $NOVA_MODELS.
  local n rel rest
  while IFS='|' read -r n rel rest; do
    if [[ "$n" == "nemotron-$1" ]]; then printf '%s' "$NOVA_MODELS/${rel#@nova/}"; return 0; fi
  done < <(lock_rows)
  return 0
}

nemotron_env_pick() {
  # nemotron_env_pick CUDA CUDA_LIB SELECTED Q8: the GGUF to write into .env (may be empty).
  # f16/f32 are only usable with the CUDA library, so without one fall back to q8_0.
  local cuda="$1" lib="$2" selected="$3" q8="$4"
  if [[ "$cuda" == 1 && -z "$lib" ]]; then
    [[ -n "$q8" && -f "$q8" ]] && printf '%s' "$q8"
  else
    [[ -n "$selected" && -f "$selected" ]] && printf '%s' "$selected"
  fi
  return 0
}

NEMOTRON_FILE="$(nemotron_file_for "$NEMOTRON_QUANT")"

# ── steps ───────────────────────────────────────────────────────────────────────────────────────────────────

step_preflight() {
  step preflight "check the machine (OS, git, curl, disk)"
  local missing=()
  for tool in git curl; do command -v "$tool" >/dev/null 2>&1 || missing+=("$tool"); done
  if ((${#missing[@]})); then warn "missing: ${missing[*]} (installed by the apt step, or install them yourself)"; fi
  [[ "$(uname -s)" == Linux ]] || warn "this script targets Linux; continuing anyway"
  local free_kb disk_dir="$HOME"
  [[ -n "$PREFIX" && -d "$PREFIX" ]] && disk_dir="$PREFIX"
  free_kb="$(df -Pk "$disk_dir" 2>/dev/null | awk 'NR==2{print $4}' || true)"
  if [[ -n "$free_kb" ]]; then
    ok "free disk: $((free_kb / 1024 / 1024)) GB (needs about 6 GB)"
    ((free_kb > 6 * 1024 * 1024)) || warn "less than 6 GB free; the install may fail"
  fi
  local line
  while IFS= read -r line; do [[ -n "$line" ]] && warn "$line"; done < <(python3 "$ROOT/scripts/serial_access.py" 2>/dev/null || true)
  run mkdir -p "$SCRATCH"
}

pkg_manager() {
  case "${SETUP_PKG:-}" in apt | pacman) echo "$SETUP_PKG"; return ;; esac
  if command -v apt-get >/dev/null 2>&1; then echo apt
  elif command -v pacman >/dev/null 2>&1; then echo pacman
  else echo apt; fi
}

step_apt() {
  step apt "system packages (audio, speech, gpsd, build tools)"
  if [[ "$NO_APT" == 1 ]]; then say "  skipped (--no-apt)"; return 0; fi
  if [[ "$(pkg_manager)" == pacman ]]; then
    # Only what is missing is installed; base-devel is a package on current Arch and a group on older installs.
    local pacman="${PACMAN:-pacman}" need=() p
    for p in $PACMAN_PACKAGES; do
      "$pacman" -Qq "$p" >/dev/null 2>&1 || "$pacman" -Qg "$p" >/dev/null 2>&1 || need+=("$p")
    done
    if ((${#need[@]} == 0)); then ok "all packages already installed"; return 0; fi
    say "  missing: ${need[*]}"
    local pac="sudo pacman -S --needed"
    [[ "$YES" == 1 ]] && pac="$pac --noconfirm"
    if [[ "$DRY" == 1 ]]; then
      run $pac "${need[@]}" || bad "pacman install failed (needs sudo)"
    elif ask "Install them with: $pac ${need[*]} ?"; then
      $pac "${need[@]}" || bad "pacman install failed (needs sudo)"
    else
      say "  skipped. Install later with: sudo pacman -S --needed ${need[*]}"
    fi
    return 0
  fi
  if [[ "$DRY" != 1 ]] && command -v dpkg >/dev/null 2>&1; then
    local need=() p
    for p in $APT_PACKAGES $APT_BUILD_PACKAGES; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
    if ((${#need[@]} == 0)); then ok "all packages already installed"; return 0; fi
    say "  missing: ${need[*]}"
    if ask "Install them with sudo apt-get?"; then
      sudo apt-get update || bad "apt-get update failed (needs sudo)"
      sudo apt-get install -y "${need[@]}" || bad "apt-get install failed (needs sudo)"
    else
      say "  skipped. Install later with: sudo apt-get install -y ${need[*]}"
    fi
    return 0
  fi
  run sudo apt-get update || bad "apt-get update failed (needs sudo)"
  run sudo apt-get install -y $APT_PACKAGES $APT_BUILD_PACKAGES || bad "apt-get install failed (needs sudo)"
}

step_uv() {
  step uv "uv (fast installer); falls back to python -m venv and pip"
  if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then UV="$HOME/.local/bin/uv"; fi
  if [[ -n "$UV" ]]; then ok "uv at $UV"; return 0; fi
  if ask "uv is not installed. Install it to ~/.local/bin (https://astral.sh/uv)?"; then
    run mkdir -p "$SCRATCH"
    run curl -LsSf -o "$SCRATCH/uv-install.sh" https://astral.sh/uv/install.sh
    run env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh "$SCRATCH/uv-install.sh"
    UV="$HOME/.local/bin/uv"
    [[ "$DRY" == 1 || -x "$UV" ]] || { warn "uv install failed; using pip"; UV=""; }
  else
    say "  skipped; using python -m venv and pip"
  fi
}

step_venv() {
  step venv "virtualenv at $VENV (Python 3.12)"
  if [[ -x "$VENV/bin/python" ]]; then ok "exists: $VENV"; return 0; fi
  if [[ -n "$UV" ]]; then
    run "$UV" venv --python 3.12 "$VENV"
  else
    local py=""
    for c in python3.12 python3.13 python3.11 python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)'; then
        py="$c"; break
      fi
    done
    [[ -n "$py" || "$DRY" == 1 ]] || { bad "Python 3.11-3.13 not found"; return 0; }
    run "${py:-python3}" -m venv "$VENV"
    run "$VENV/bin/python" -m pip install --quiet --upgrade pip wheel
  fi
}

step_requirements() {
  step requirements "base dependencies (pyproject.toml / uv.lock)"
  uv_sync
}

step_driveos() {
  step driveos "DriveOS $DRIVEOS_REF with voice and biometrics (extra: pi)"
  uv_sync --extra pi
}

step_driveauth() {
  step driveauth "DriveAuth wheel from packaging/vendor"
  local wheel
  wheel="$(ls "$ROOT"/packaging/vendor/driveauth_edge-*.whl 2>/dev/null | sort | tail -n1 || true)"
  if [[ -z "$wheel" ]]; then
    if [[ "$DRY" == 1 ]]; then wheel="$ROOT/packaging/vendor/driveauth_edge-<version>.whl"
    else bad "packaging/vendor/driveauth_edge-*.whl is missing"; return 0; fi
  fi
  pip_install "$wheel"
}

verify_lock() {
  # Print one line per lock row; record failures. Returns the number of missing or mismatched rows.
  local name rel sha src file got n=0
  while IFS='|' read -r name rel sha src; do
    if ! lock_wanted "$name"; then ok "$name (not selected)"; continue; fi
    file="$(lock_file "$name" "$rel" "$sha")"
    if [[ -z "$file" ]]; then
      if [[ "$name" == transcribe-cuda ]]; then warn "$name: not built (run setup.sh --cuda)"
      elif [[ "$src" == build:* ]]; then warn "$name: not built (speech falls back to faster-whisper)"
      else bad "$name: missing ($rel)"; n=$((n + 1)); fi
    elif [[ "$sha" == "-" ]]; then ok "$name (not pinned)"
    elif [[ "$(sha256_of "$file")" == "$sha" ]]; then ok "$name sha256 verified"
    else bad "$name: sha256 mismatch ($rel)"; n=$((n + 1)); fi
  done < <(lock_rows)
  return 0
}

step_models() {
  step models "models from models.lock (Silero, Smart Turn, Nemotron $NEMOTRON_QUANT, Parakeet, Phonon, speaker/anti-spoof)"
  run mkdir -p "$MODELS" "$NOVA_MODELS" "$SCRATCH"
  if [[ "$DRY" == 1 ]]; then
    local name rel sha src
    while IFS='|' read -r name rel sha src; do
      lock_wanted "$name" || continue
      printf '  + ensure %s (%s) sha256=%s\n' "$name" "${src%%:*}" "${sha:0:12}"
    done < <(lock_rows)
    run "$VENV/bin/driveos" fetch-models
    return 0
  fi

  local name rel sha src file tmp need_cmd=0 need_build=0
  while IFS='|' read -r name rel sha src; do
    lock_wanted "$name" || continue
    file="$(lock_file "$name" "$rel" "$sha")"
    case "$src" in
      url:*)
        if [[ -n "$file" && "$(sha256_of "$file")" == "$sha" ]]; then ok "$name present"; continue; fi
        tmp="$SCRATCH/$name.part"
        say "  downloading $name"
        local curl_flags=(--silent --show-error)
        [[ -t 2 ]] && curl_flags=(--progress-bar)
        if curl -fL --retry 3 "${curl_flags[@]}" -o "$tmp" "${src#url:}"; then
          if [[ "$(sha256_of "$tmp")" == "$sha" ]]; then mkdir -p "$(dirname "$(lock_dest "$rel")")"; mv "$tmp" "$(lock_dest "$rel")"
          else rm -f "$tmp"; bad "$name: downloaded file does not match the pinned sha256"; fi
        else rm -f "$tmp"; bad "$name: download failed"; fi ;;
      cmd:*)
        if [[ -z "$file" || ( "$sha" != "-" && "$(sha256_of "$file")" != "$sha" ) ]]; then need_cmd=1; fi ;;
      build:transcribe-cuda) ;;
      build:*)
        [[ -n "$file" ]] || need_build=1 ;;
    esac
  done < <(lock_rows)

  if [[ "$need_cmd" == 1 ]]; then
    if [[ -x "$VENV/bin/driveos" ]]; then
      "$VENV/bin/driveos" fetch-models || warn "driveos fetch-models reported failures"
      local default_driveos="${XDG_DATA_HOME:-$HOME/.local/share}/drive-os/models"
      if [[ "$MODELS" != "$default_driveos" && -d "$default_driveos" ]]; then
        local entry base
        for entry in "$default_driveos"/*; do
          [[ -e "$entry" ]] || continue
          base="$(basename "$entry")"
          [[ -e "$MODELS/$base" || -L "$MODELS/$base" ]] || ln -s "$entry" "$MODELS/$base"
        done
      fi
    else
      bad "driveos is not installed in $VENV; cannot fetch Parakeet, Phonon and biometric models"
    fi
  fi
  if [[ "$need_build" == 1 ]]; then
    local missing=()
    for t in git cmake patchelf g++; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
    if ((${#missing[@]})); then
      warn "cannot build libparakeet.so (missing: ${missing[*]}); install them (apt step) and re-run. Speech uses faster-whisper until then"
    else
      drive_src && bash "$DRIVEOS_SRC/scripts/build_parakeet.sh" "$MODELS/parakeet" || warn "libparakeet.so build failed"
    fi
  fi
  say "  verifying against models.lock"
  verify_lock
}

step_cuda() {
  step cuda "transcribe.cpp CUDA speech library (needs --cuda)"
  if [[ "$CUDA" != 1 ]]; then say "  skipped (no --cuda)"; return 0; fi
  local nvcc="${NVCC:-nvcc}" smi="${NVIDIA_SMI:-nvidia-smi}" patchelf="${PATCHELF:-patchelf}"
  if ! command -v "$smi" >/dev/null 2>&1; then bad "nvidia-smi not found: --cuda needs an NVIDIA driver; skipping the CUDA build"; return 0; fi
  if ! command -v "$nvcc" >/dev/null 2>&1; then bad "nvcc not found: --cuda needs the CUDA toolkit; skipping the CUDA build"; return 0; fi
  local out="$NOVA_MODELS/transcribe-cuda" tmp="$NOVA_MODELS/.transcribe-cuda.tmp"
  local src="$SCRATCH/transcribe.cpp" build="$SCRATCH/transcribe.cpp/build-cuda"
  if [[ -f "$out/libtranscribe.so" ]]; then
    ok "CUDA library present: $out/libtranscribe.so"; CUDA_LIB="$out/libtranscribe.so"; return 0
  fi
  if ! command -v "$patchelf" >/dev/null 2>&1; then
    bad "patchelf not found: install patchelf and re-run setup.sh --cuda"; return 0
  fi
  local t
  for t in git cmake; do
    if ! command -v "$t" >/dev/null 2>&1; then bad "cannot build the CUDA library: $t not found"; return 0; fi
  done
  run mkdir -p "$SCRATCH" "$NOVA_MODELS"
  if [[ ! -d "$src/.git" ]]; then
    run git clone --quiet "$TRANSCRIBE_CUDA_REPO" "$src" || { bad "CUDA build: git clone failed"; return 0; }
  fi
  run git -C "$src" checkout --quiet "$TRANSCRIBE_CUDA_REF" || { bad "CUDA build: cannot check out $TRANSCRIBE_CUDA_REF"; return 0; }
  # transcribe.cpp sets GGML_CUDA and BUILD_SHARED_LIBS from its own TRANSCRIBE_* options (FORCE), so those are the
  # switches. With backend modules on, the CUDA and CPU backends are separate targets loaded from the library's folder.
  run cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
      -DTRANSCRIBE_CUDA=ON -DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_GGML_BACKEND_DL=ON \
      -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_CUDA_COMPILER="$(command -v "$nvcc" || echo "$nvcc")" \
    || { bad "CUDA build: cmake configure failed"; return 0; }
  run cmake --build "$build" --parallel "$(nproc)" || { bad "CUDA build: compile failed"; return 0; }
  if [[ "$DRY" == 1 ]]; then
    run find "$build" '(' -name 'libtranscribe.so*' -o -name 'libggml*.so*' ')' -exec cp -a '{}' "$tmp/" ';'
    run "$patchelf" --set-rpath '$ORIGIN' "$tmp"/lib*.so
    run mv "$tmp" "$out"
    return 0
  fi
  local f
  rm -rf "$tmp"; mkdir -p "$tmp"
  while IFS= read -r f; do cp -a "$f" "$tmp/"; done \
    < <(find "$build" '(' -name 'libtranscribe.so*' -o -name 'libggml*.so*' ')' '(' -type f -o -type l ')')
  if [[ ! -f "$tmp/libtranscribe.so" ]]; then rm -rf "$tmp"; bad "CUDA build produced no libtranscribe.so"; return 0; fi
  for f in "$tmp"/lib*.so*; do
    [[ -L "$f" ]] && continue
    "$patchelf" --set-rpath '$ORIGIN' "$f" || { rm -rf "$tmp"; bad "patchelf failed on $(basename "$f")"; return 0; }
  done
  rm -rf "$out"
  mv "$tmp" "$out" || { bad "cannot move the CUDA library into $out"; return 0; }
  local unresolved
  unresolved="$(ldd "$out/libtranscribe.so" 2>&1 | grep 'not found' | awk '{print $1}' | tr '\n' ' ' || true)"
  if [[ -n "$unresolved" ]]; then
    bad "CUDA library cannot load, unresolved: $unresolved(not written to .env; fix the CUDA runtime and re-run setup.sh --cuda)"
    return 0
  fi
  ok "CUDA library built: $out/libtranscribe.so"
  CUDA_LIB="$out/libtranscribe.so"
}

f455_connected() {
  case "${SETUP_F455:-}" in 1) return 0 ;; 0) return 1 ;; esac
  local d
  for d in /dev/serial/by-id/*F45*; do [[ -e "$d" ]] && return 0; done
  if command -v lsusb >/dev/null 2>&1; then
    lsusb 2>/dev/null | grep -qi 'ID 2aad:' && return 0
  fi
  return 1
}

step_realsense() {
  step realsense "RealSense ID SDK for the F455 face camera"
  if ! f455_connected; then say "  skipped (no F455 connected)"; return 0; fi
  local repo="${RSID_REPO:-$HOME/repos/RealSenseID}" py="$VENV/bin/python"
  if [[ "$DRY" != 1 && -x "$py" ]] && "$py" -c "from driveos.biometrics.f455 import load_sdk; load_sdk()" >/dev/null 2>&1; then
    ok "RealSense ID SDK already built"; return 0
  fi
  local t
  for t in git cmake; do
    if ! command -v "$t" >/dev/null 2>&1; then bad "cannot build RealSense ID: $t not found"; return 0; fi
  done
  if ! ask "Build the RealSense ID SDK into $repo?"; then say "  skipped"; return 0; fi
  if [[ -d "$repo/.git" ]]; then
    local tag
    tag="$(git -C "$repo" describe --tags --exact-match 2>/dev/null || true)"
    [[ "$tag" == v3.6.1 ]] || warn "$repo is not at RealSense ID v3.6.1 (found: ${tag:-no tag}); building it anyway"
  else
    run mkdir -p "$(dirname "$repo")"
    run git clone --depth 1 --branch v3.6.1 https://github.com/realsenseai/RealSenseID.git "$repo" \
      || { bad "RealSense ID: git clone failed"; return 0; }
  fi
  local gen=()
  if command -v ninja >/dev/null 2>&1; then gen=(-G Ninja); fi
  # RSID_PREVIEW gives the live camera square in the checkout card.
  run cmake -S "$repo" -B "$repo/build-device" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release -DRSID_PY=ON -DRSID_SAMPLES=ON \
      -DRSID_PREVIEW=ON -DRSID_PIPELINE=OFF -DPYTHON_EXECUTABLE="$py" -DPython_EXECUTABLE="$py" \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    || { bad "RealSense ID: cmake configure failed"; return 0; }
  if ! run cmake --build "$repo/build-device" -j"$(nproc)"; then
    # libjpeg-turbo installs to lib64 on some distributions (Arch, Fedora) but RealSense ID links lib/libjpeg.a.
    local jpeg="$repo/build-device/_deps/libjpeg-turbo-build/Release"
    if [[ -f "$jpeg/lib64/libjpeg.a" && ! -e "$jpeg/lib/libjpeg.a" ]]; then
      mkdir -p "$jpeg/lib" && ln -s ../lib64/libjpeg.a "$jpeg/lib/libjpeg.a"
      run cmake --build "$repo/build-device" -j"$(nproc)" || { bad "RealSense ID: build failed"; return 0; }
    else
      bad "RealSense ID: build failed"; return 0
    fi
  fi
  if [[ "$DRY" == 1 ]]; then
    ok "RealSense ID SDK built: $repo/build-device/lib"
  elif "$py" -c "from driveos.biometrics.f455 import load_sdk; load_sdk()" >/dev/null 2>&1; then
    ok "RealSense ID SDK built: $repo/build-device/lib"
  else
    bad "RealSense ID: built, but the SDK still does not load in $py"
  fi
}

step_audio() {
  step audio "audio routing (WM8960 HAT or XVF3800)"
  if [[ -n "$PREFIX" ]]; then say "  skipped (SETUP_PREFIX)"; return 0; fi
  if [[ "$DRY" == 1 ]]; then
    run bash "$DRIVEOS_SRC/scripts/pi_audio_setup.sh" --user
    return 0
  fi
  if { arecord -l 2>/dev/null; pactl list short sources 2>/dev/null; } | grep -qi 'xvf3800'; then
    drive_src && bash "$DRIVEOS_SRC/scripts/pi_audio_setup.sh" --user || warn "pi_audio_setup.sh reported a problem"
  elif aplay -l 2>/dev/null | grep -qi 'wm8960'; then
    ok "WM8960 sound card detected; the app uses PipeWire's default devices with software echo cancellation"
  else
    warn "no XVF3800 or WM8960 audio device found. For the WM8960 HAT add 'dtoverlay=wm8960-soundcard' to /boot/firmware/config.txt and reboot. Without a microphone the app uses the keyboard"
  fi
}

step_map() {
  step map "map service (prebuilt, if shipped)"
  local drive="${DRIVEOS_SOURCE:-$ROOT/../drive-os}"
  if [[ -f "$drive/hmi_lvgl/src/map/map_engine.c" ]]; then
    local arch=x64
    [[ "$(uname -m)" != aarch64 ]] || arch=arm64
    local preset="linux-gnu-$arch-egl"
    local sdk="${DOS_MAPLIBRE_PREFIX:-$drive/hmi_lvgl/.deps/maplibre/$preset/maplibre-native-c-$preset}"
    if [[ -f "$sdk/include/maplibre_native_c.h" ]]; then
      run cmake -S mapservice -B mapservice/build -DDOS_MAP_DIR="$drive/hmi_lvgl/src/map" -DDOS_INC_DIR="$drive/hmi_lvgl/src" -DDOS_MAPLIBRE_PREFIX="$sdk"
      run cmake --build mapservice/build --target nova_map -j2
      return 0
    fi
  fi
  [[ -s mapservice/build/libnova_map.so || -s packaging/map-service/libnova_map.so ]] && return 0
  local pkg
  pkg="$(ls "$ROOT"/packaging/vendor/map-service-*.tar.gz 2>/dev/null | sort | tail -n1 || true)"
  if [[ -z "$pkg" ]]; then
    [[ "$profile" != demo || "$DRY" == 1 ]] || bad "3D map missing. Set DRIVEOS_SOURCE and DOS_MAPLIBRE_PREFIX."
    say "  no prebuilt map service in packaging/vendor; the 2D map is used"
    return 0
  fi
  run mkdir -p "$ROOT/packaging/map-service"
  run tar -xzf "$pkg" -C "$ROOT/packaging/map-service"
}

fill_env_blank() {
  # fill_env_blank NAME VALUE: set NAME only when its line exists and is empty (a trailing comment is kept).
  local name="$1" value="$2"
  local line comment
  line="$(grep -E "^${name}=[[:space:]]*(#.*)?$" "$ROOT/.env" | head -n1 || true)"
  [[ -n "$line" ]] || return 0
  comment=""
  [[ "$line" == *"#"* ]] && comment="  #${line#*#}"
  NAME="$name" NEW="${name}=${value}${comment}" \
    awk -v n="^${name}=[[:space:]]*(#.*)?$" '$0 ~ n && !d { print ENVIRON["NEW"]; d=1; next } { print }' "$ROOT/.env" > "$ROOT/.env.tmp" \
    && mv "$ROOT/.env.tmp" "$ROOT/.env"
  chmod 600 "$ROOT/.env"
}

step_env() {
  step env ".env from .env.example (mode 600; adds settings new in .env.example)"
  if [[ -n "$PREFIX" ]]; then say "  skipped (SETUP_PREFIX)"; return 0; fi
  if [[ ! -f "$ROOT/.env" ]]; then
    run install -m 600 "$ROOT/.env.example" "$ROOT/.env"
    if [[ ( "$profile" == demo || "$profile" == dev ) && "$DRY" != 1 ]]; then
      sed -i -e 's/^LLM_PROVIDER=.*/LLM_PROVIDER=trt_edgellm/' -e 's/^TTS_PROVIDER=.*/TTS_PROVIDER=phonon/' \
        -e 's/^STT_PROVIDER=.*/STT_PROVIDER=cuda_cohere/' \
        -e 's/^DSPY_ROUTER_ENABLED=.*/DSPY_ROUTER_ENABLED=false/' -e 's/^DSPY_FIREWALL_ENABLED=.*/DSPY_FIREWALL_ENABLED=false/' "$ROOT/.env"
    fi
  else
    run chmod 600 "$ROOT/.env"
    say "  .env exists; existing values stay, new settings from .env.example are added"
  fi
  if [[ "$DRY" != 1 && -f "$ROOT/.env" ]]; then
    local added
    added="$(python3 "$ROOT/scripts/env_sync.py" --example "$ROOT/.env.example" --env "$ROOT/.env" | tr '\n' ' ')"
    [[ -z "$added" ]] || say "  added to .env from .env.example: $added"
    if [[ "$profile" == dev ]]; then
      fill_env_blank TRT_DAEMON_SOCK "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/nova-trt-thor.sock"
      fill_env_blank CUDA_STT_URL http://localhost:18766
    elif [[ "$profile" == demo ]]; then
      fill_env_blank CUDA_STT_URL http://localhost:8766
    fi
    fill_env_blank SILERO_MODEL "$NOVA_MODELS/silero_vad.onnx"
    fill_env_blank SMART_TURN_MODEL "$NOVA_MODELS/smart-turn-v3.2-cpu.onnx"
    if [[ "$CUDA" == 1 && -z "$CUDA_LIB" && -f "$NOVA_MODELS/transcribe-cuda/libtranscribe.so" ]]; then
      CUDA_LIB="$NOVA_MODELS/transcribe-cuda/libtranscribe.so"
    fi
    local pick
    pick="$(nemotron_env_pick "$CUDA" "$CUDA_LIB" "$NEMOTRON_FILE" "$(nemotron_file_for q8_0)")"
    if [[ "$CUDA" == 1 && -z "$CUDA_LIB" ]]; then
      warn "CUDA library missing: using q8_0 on CPU; re-run setup.sh --cuda"
    fi
    [[ -z "$pick" ]] || fill_env_blank NEMOTRON_MODEL "$pick"
    [[ -z "$CUDA_LIB" ]] || fill_env_blank TRANSCRIBE_LIBRARY "$CUDA_LIB"
    say "  configure credentials for selected providers with nova vault"
  else
    say "  + add settings missing from .env, then set SILERO_MODEL, SMART_TURN_MODEL, NEMOTRON_MODEL and TRANSCRIBE_LIBRARY when blank"
  fi
}

step_desktop() {
  step desktop "desktop entry"
  if [[ -n "$PREFIX" ]]; then say "  skipped (SETUP_PREFIX)"; return 0; fi
  local dir="$DATA_HOME/applications" file
  file="$dir/nova-cabin.desktop"
  if [[ "$DRY" == 1 ]]; then printf '  + write %s\n' "$file"; return 0; fi
  mkdir -p "$dir"
  cat > "$file" <<EOF
[Desktop Entry]
Type=Application
Name=Nova Cabin
Comment=In-car voice assistant
Exec=$VENV/bin/python $ROOT/main.py --fullscreen
Path=$ROOT
Terminal=false
Categories=Utility;
EOF
  ok "wrote $file"
  if [[ -x "$ROOT/nova" ]]; then
    mkdir -p "$HOME/.local/bin"
    ln -sf "$ROOT/nova" "$HOME/.local/bin/nova"
    ok "installed CLI: $HOME/.local/bin/nova"
  fi
}

step_check() {
  step check "doctor"
  if ! run_doctor; then
    warn "doctor reported a missing required item (see the table above)"
    FAILED+=("doctor reported a missing required item")
  fi
}

run_doctor() {
  local doctor="$ROOT/scripts/doctor.py" py="$VENV/bin/python"
  if [[ ! -f "$doctor" ]]; then
    say "  doctor not available yet (scripts/doctor.py is missing); skipping the check"
    return 0
  fi
  [[ -x "$py" ]] || py="$(command -v python3)"
  if [[ "$DRY" == 1 ]]; then printf '  + %s %s\n' "$py" "$doctor"; return 0; fi
  "$py" "$doctor"
}

# ── main ────────────────────────────────────────────────────────────────────────────────────────────────────

cd "$ROOT"

if [[ "$CHECK_ONLY" == 1 ]]; then
  say "Nova Cabin doctor"
  run_doctor
  exit $?
fi

ALL_STEPS="preflight apt uv venv requirements driveos driveauth models cuda realsense audio map env desktop check"
step_store() {
  step store "shared inference storage"
  run bash scripts/thor_setup.sh prepare
  awk '/MemAvailable/ {print "Available memory (GiB)", int($2/1048576)}' /proc/meminfo
}

step_cached_voice() {
  step cached_voice "reuse verified local Phonon weights"
  local repo=models--gradium--phonon-31m-en
  local source="$HOME/.cache/huggingface/hub/$repo" expected file
  [[ "$profile" == demo && -z "$PREFIX" && -d "$source" && ! -e "$HUB/$repo" && ! -L "$HUB/$repo" ]] || return 0
  expected="$(awk -F'|' '$1=="phonon-31m-en"{print $3}' models.lock)"
  [[ -n "$expected" ]] || return 0
  local files=("$source"/snapshots/*/model.safetensors)
  [[ "${#files[@]}" == 1 && -f "${files[0]}" ]] || return 0
  file="${files[0]}"
  [[ "$(sha256sum "$file" | cut -d' ' -f1)" == "$expected" ]] || return 0
  run mkdir -p "$HUB"
  run ln -sT "$source" "$HUB/$repo"
}

step_inference() {
  step inference "accelerator dependencies and engine cache"
  if [[ -n "${NOVA_GPU_REQUIREMENTS:-}" ]]; then
    pip_install --require-hashes -r "$NOVA_GPU_REQUIREMENTS"
  elif [[ "$profile" == demo && "$(uname -m)" == aarch64 ]]; then
    local ort_idx="${JETSON_WHEEL_INDEX:-https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple}"
    local ort_pkg="${THOR_ORT_GPU_PKG:-onnxruntime-gpu==1.24.0}"
    if [[ "$DRY" == 1 ]]; then
      pip_install --extra-index-url "$ort_idx" "$ort_pkg"
    elif ! "$VENV/bin/python" -c 'import onnxruntime as ort, sys; p=ort.get_available_providers(); sys.exit(0 if any(x in p for x in ("CUDAExecutionProvider", "TensorrtExecutionProvider")) else 1)' >/dev/null 2>&1; then
      say "  installing Jetson GPU ONNX Runtime ($ort_pkg)"
      pip_install --extra-index-url "$ort_idx" "$ort_pkg" || bad "Failed to install $ort_pkg from $ort_idx"
    fi
  fi
  run bash scripts/thor_setup.sh check || bad "Verify TRT_PYTHON, ASR_PYTHON and GPU runtime wheels"
  if [[ "$DRY" != 1 ]]; then
    local detector="${FACE_MODEL:-$NOVA_MODEL_HOME/scrfd_2.5g_kps.onnx}"
    if [[ ! -s "$detector" ]]; then
      bad "SCRFD weights missing. Provision scrfd_2.5g_kps.onnx under NOVA_MODEL_HOME or export FACE_MODEL."
    elif ! "$VENV/bin/python" -c 'from cabin.vision.scrfd_onnx import model_path; import onnxruntime as ort; raise SystemExit(not (model_path().is_file() and "CUDAExecutionProvider" in ort.get_available_providers()))'; then
      bad "Check SCRFD model path and ONNX CUDA provider"
    fi
    local cache="${TRT_EDGE_CACHE:-$NOVA_MODEL_HOME/trt-edgellm}"
    [[ -n "$(find "$cache/engines" -type f -size +0c -print -quit)" ]] || bad "No cached engines. Adopt an existing cache or review first-build settings."
  fi
}

step_pair() {
  step pair "LAN peripherals"
  # Seal before pairing can make a backup of the app configuration.
  run "$VENV/bin/nova" vault seal || { bad "Cannot seal credentials before pairing"; return 1; }
  if [[ -z "$pi_target" && "$DRY" != 1 && -t 0 ]]; then
    read -r -t 90 -p "Pi SSH alias or user@host (blank for saved pairing): " pi_target || true
  fi
  if [[ -n "$pi_target" ]]; then
    [[ "$pi_target" =~ ^[[:alnum:]_][[:alnum:]_.@+-]*$ ]] || { bad "Invalid Pi SSH target"; return 1; }
    if [[ "$DRY" != 1 && "$resume" == 1 && -f "$NOVA_STATE/paired" && "$(<"$NOVA_STATE/paired")" == "$pi_target" ]] && "$VENV/bin/nova" pi check --no-frame; then
      ok "paired peripheral checks passed"
    else
      run "$VENV/bin/nova" pi setup "$pi_target" --via lan --source "${PI_SOURCE:-local}" || bad "Pi setup incomplete"
      if [[ "$DRY" != 1 && ${#FAILED[@]} == 0 ]]; then printf '%s\n' "$pi_target" > "$NOVA_STATE/paired"; fi
    fi
  fi
  if [[ "$DRY" != 1 ]] && grep -qE '^SESSION_TOKEN_SECRET=[^#[:space:]]+' .env; then
    run "$VENV/bin/nova" vault seal
  fi
  run "$VENV/bin/nova" pi status || bad "Pi status unavailable"
  run "$VENV/bin/nova" pi check --no-frame
}

step_summary() {
  step summary "configuration and vault status"
  run "$VENV/bin/nova" status
  if [[ "$profile" == demo || "$profile" == dev ]]; then
    run "$VENV/bin/nova" trt-daemon --check || bad "Check inference service or development tunnel"
    if [[ "$DRY" != 1 ]]; then
      local endpoint
      endpoint="$("$VENV/bin/python" -c 'from cabin.config import Settings; print(Settings.load().get("CUDA_STT_URL"))')"
      if [[ -z "$endpoint" ]] || ! curl --max-time 5 --noproxy localhost,127.0.0.1 -fsS "${endpoint%/}/healthz" |
          python3 -c 'import sys,json; d=json.load(sys.stdin); sys.exit(not (d.get("ok") and "cuda_cohere" in d["loaded_models"]))'; then
        bad "Cohere unavailable. Check CUDA_STT_URL and the speech service."
      fi
    fi
  fi
}

if [[ "$profile" == demo ]]; then
  ALL_STEPS="preflight store cached_voice apt uv venv requirements driveos driveauth models cuda realsense audio map env desktop inference pair summary check"
elif [[ -n "$pi_target" || "$profile" == dev ]]; then
  ALL_STEPS="${ALL_STEPS% check} pair summary check"
fi
if [[ "$phase" != full ]]; then
  [[ "$profile" == demo && -z "${SETUP_STEPS:-}" ]] || { echo "Use --demo without SETUP_STEPS for this phase" >&2; exit 2; }
  if [[ "$phase" == --host-check ]]; then
    ALL_STEPS="preflight inference summary check"
    export NOVA_READ_ONLY=1
    unset NOVA_GPU_REQUIREMENTS
  else
    [[ -n "$pi_target" ]] || { echo "Supply --pi TARGET for pairing" >&2; exit 2; }
    ALL_STEPS="pair summary check"
  fi
fi
read -ra RUN_STEPS <<< "${SETUP_STEPS:-$ALL_STEPS}"
STEP_TOTAL="${#RUN_STEPS[@]}"
if [[ -n "${NOVA_STEP:-}" ]]; then
  STEP_IDX="$NOVA_INDEX"
  SETUP_START_TS="$NOVA_STARTED"
  UV="$(command -v uv || true)"
  if [[ -z "$UV" && -x "$HOME/.local/bin/uv" ]]; then UV="$HOME/.local/bin/uv"; fi
  "step_$NOVA_STEP"
  exit "${#FAILED[@]}"
fi

echo "Setup profile: $profile"
state="$SCRATCH/setup-state"
if [[ "$DRY" != 1 ]]; then
  mkdir -p -m 700 "$state"
  signature="$( { printf '%s\0' "$ROOT" "$profile" "$VENV" "$NOVA_MODELS" "$pi_target" "$CUDA" "$NEMOTRON_QUANT" "$NO_APT"; sha256sum setup.sh models.lock pyproject.toml uv.lock; } | sha256sum | cut -d' ' -f1)"
  state="$state/$signature"
  mkdir -p -m 700 "$state"
fi
blocked=()
for s in "${RUN_STEPS[@]}"; do
  declare -F "step_$s" >/dev/null || { echo "unknown step: $s" >&2; exit 2; }
  if [[ "$DRY" == 1 ]]; then "step_$s"; continue; fi
  case "$s" in
    requirements|driveos|driveauth|realsense|pair|summary)
      if [[ ! -x "$VENV/bin/python" ]]; then
        blocked+=("$s requires venv"); ((++STEP_IDX)); continue
      fi ;;
  esac
  if [[ "$resume" == 1 && -f "$state/$s" ]]; then
    case "$s" in
      requirements|driveos|driveauth)
        module=PySide6
        [[ "$s" != driveos ]] || module=driveos
        [[ "$s" != driveauth ]] || module=driveauth_edge
        if timeout 15 "$VENV/bin/python" -c 'import importlib.util,sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)' "$module"; then
          step "$s" "already installed"; continue
        fi ;;
    esac
  fi
  rm -f -- "$state/$s"
  tty_opts=()
  if [[ "$s" == pair && -t 0 ]]; then tty_opts=(--foreground); fi
  if NOVA_STATE="$state" NOVA_STEP="$s" NOVA_INDEX="$STEP_IDX" NOVA_STARTED="$SETUP_START_TS" timeout "${tty_opts[@]}" -k 15 "${SETUP_TIMEOUT:-3600}" bash "$ROOT/setup.sh" "${args[@]}"; then
    touch "$state/$s"
  else
    rc=$?
    [[ "$rc" != 130 && "$rc" != 143 ]] || exit "$rc"
    bad "$s failed (exit $rc). Review the transcript and rerun with --resume."
  fi
  ((++STEP_IDX))
done
if (( ${#blocked[@]} )); then FAILED+=("${blocked[@]}"); fi

say
if ((${#FAILED[@]})); then
  say "Setup finished with problems:"
  printf '  - %s\n' "${FAILED[@]}"
  exit 1
fi
if [[ "$DRY" == 1 ]]; then
  say "Dry run complete; nothing was changed."
else
  if [[ "$phase" == --host-check ]]; then
    say "Thor host checks passed. LAN peripherals remain unverified. Connect the Pi and run ./nova setup --demo --pair-only --pi TARGET"
    exit 0
  fi
  say "Setup complete in $(fmt_dur $(( $(date +%s) - SETUP_START_TS ))). Run: $VENV/bin/python $ROOT/main.py"
  say "  Models : $NOVA_MODELS | $MODELS"
  say "  Vault  : $HOME/.config/nova-cabin/vault.key"
  say "  Logs   : $DATA_HOME/nova-cabin/logs"
  say "  CLI    : ./nova doctor | ./nova logs export --setup | ./nova run"
  if [[ -z "${SETUP_STEPS:-}$PREFIX" && -t 0 && "$YES" == 0 ]]; then
    read -r -t 30 -p "Launch Nova now? [y/N] " launch || launch=n
    if [[ "$launch" =~ ^[Yy]$ ]]; then
      finish_setup
      exec "$VENV/bin/nova" run >&3 2>&4
    fi
  fi
fi
