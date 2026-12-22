# Install Nova Cabin

## 1. Start on the cockpit host

Choose **Jetson AGX Thor** for a standalone cockpit (`--demo`) or a **Linux laptop** for remote development (`--dev`). Use a clean checkout on each host.

```bash
git clone --branch main --single-branch https://github.com/elevatics/nova-cabin.git
cd nova-cabin
umask 077
test -f .env || install -m 600 .env.example .env
chmod 600 .env
export PI_TARGET='operator@peripheral.local'  # example only
```

`.env` is created with owner-only (`0600`) permissions if absent and holds host-specific settings. Keep secrets blank until setup completes.

Set `PI_TARGET` to `<pi-user>@<hostname-or-lan-ip>` (or an SSH alias) reachable on the cockpit network. You can also omit `--pi "$PI_TARGET"` during interactive setup to be prompted.

```mermaid
flowchart LR
  subgraph P[Peripheral Pi]
    HW[USB camera · GPS · RealSense ID] --> D[Peripheral daemon]
  end
  subgraph T[Thor]
    A[Demo cockpit] --> B[TRT main and vision]
    A --> S[Cohere STT]
    A --> F[SCRFD CUDA]
  end
  D <-->|LAN HTTPS and WSS · Demo| A
  D <-->|LAN HTTPS and WSS · Dev| L[Laptop cockpit]
  L <-->|SSH socket| B
  L <-->|SSH port forward| S
  L -. optional SSH socket .-> F
```

Each cockpit pairs with its own Raspberry Pi. The cockpit runs the Qt Quick UI, tool orchestration, audio I/O, Phonon TTS, and maps; the Pi serves cabin camera frames over WebSocket, GPS updates, and RealSense F455 Face ID status. Standalone Demo deployments do not require a laptop.

## 2. Prepare Thor

Ensure JetPack, CUDA, and the TensorRT Edge-LLM / CUDA ASR Python environments are installed on Thor. Keep the TRT and ASR environments separate when they require different `transformers` versions. Set `TRT_PYTHON` and `ASR_PYTHON` explicitly if auto-discovery does not find them, and optionally supply a hash-pinned wheel list via `NOVA_GPU_REQUIREMENTS`.

Place the SCRFD-2.5G ONNX weights at `~/.nova/models/scrfd_2.5g_kps.onnx` (or override the path with `FACE_MODEL`). Setup checks both the weight file and ONNX Runtime CUDA provider availability.

For native 3D maps on either cockpit, set `DRIVEOS_SOURCE` to the DriveOS checkout and `DOS_MAPLIBRE_PREFIX` to the installed MapLibre Native C SDK for your architecture. Setup compiles Nova's bridge library against that SDK.

On Thor, run from the repository checkout:

```bash
scripts/thor_setup.sh prepare
# Optional: link an existing engine cache outside ~/.nova/models/trt-edgellm
# scripts/thor_setup.sh adopt-cache "$HOME/path/to/cache"
scripts/thor_setup.sh check
# First-time engine compilation only (if no compatible cache exists yet):
# scripts/thor_setup.sh build-trt
scripts/thor_setup.sh start-all
```

Verify that `~/.nova/config/thor.env` matches your engine cache manifest (roles `main,vlm`) before confirming startup. For a fresh host with no existing engines, use `build-trt` once to compile into `~/.nova/models/trt-edgellm`; subsequent starts reuse the cache via `start-all`. If `check` reports missing app dependencies on a fresh host, complete step 3 first, then re-run `check` and `start-all`. Keep the `start-all` terminal open while using Nova.

## 3. Install and pair

Enable SSH on the Raspberry Pi and connect its peripherals (webcam, GPS receiver, RealSense F455). For Dev mode, open the [inference tunnel](#dev-tunnel) first so setup can verify remote services.

```bash
./nova setup --demo --pi "$PI_TARGET"   # Thor standalone cockpit
# OR
./nova setup --dev --pi "$PI_TARGET"    # Laptop development cockpit
```

Setup offers to create an SSH key if needed. Verify the host fingerprint against the Pi console before accepting; SSH may prompt for the Pi password once to install the public key, and package installation may prompt for `sudo`.

Setup deploys the peripheral daemon over SSH, configures the Pi environment and user service, generates or reuses the session secret and TLS certificate, verifies the live certificate against the SSH copy, and stores the paired URL and trust bundle locally. If a certificate mismatch is reported, stop and verify the target device before continuing.

To set up Thor first and pair the Raspberry Pi later:

```bash
./nova setup --demo --host-check
# Once the Pi is connected on the LAN
./nova setup --demo --pair-only --pi "$PI_TARGET" --resume
```

## 4. Add credentials and launch

Edit `.env` to add keys for the external services you want to enable (`EXA_API_KEY`, `TAVILY_API_KEY`, `MAPBOX_ACCESS_TOKEN`, and optional Google OAuth client credentials). Transfer shared team credentials through a password manager or secret store rather than chat or email, and leave host-specific paths, URLs, SSH settings, and pairing entries intact.

```bash
nano .env
./nova config-check --seal --demo-keys
./nova vault check
./nova pi check --no-frame
./nova doctor
./nova run
```

`config-check --seal` enforces `0600` permissions on `.env`, moves recognized secrets into the local encrypted vault, and reports key names only (never values). The `--demo-keys` flag checks for Exa, Tavily, and Mapbox credentials; omit it for local-only voice operation. Google Workspace connectors require OAuth client credentials in the vault and per-user sign-in under **Driver → Apps**. Keep `~/.config/nova-cabin/vault.key` backed up separately from the encrypted vault file.

## Dev tunnel

To offload SCRFD face detection to Thor during laptop development, start the detector service on Thor in a separate terminal (set `FACE_MODEL` if the weights live outside `~/.nova/models`):

```bash
.venv/bin/python -m cabin.vision.remote_scrfd "$XDG_RUNTIME_DIR/nova-scrfd.sock"
```

On the laptop, replace `thor-dev` with your Thor SSH alias and keep the tunnel open (omit the SCRFD forward if unused):

```bash
host=thor-dev
remote=$(ssh -o ClearAllForwardings=yes "$host" 'printf %s "$XDG_RUNTIME_DIR"')
test -n "$remote" && ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L "$XDG_RUNTIME_DIR/nova-trt-thor.sock:$remote/nova-trt.sock" \
  -L localhost:18766:localhost:8766 \
  -L "$XDG_RUNTIME_DIR/nova-scrfd.sock:$remote/nova-scrfd.sock" "$host"
```

To enable remote face detection, print the socket URI on the laptop with `printf 'unix://%s/nova-scrfd.sock\n' "$XDG_RUNTIME_DIR"` and set `SCRFD_URL` in `.env` (leave it blank on Thor). The remote detector runs on CUDA and falls back to local detection if the tunnel drops.

## Offline verification

When Thor services are stopped, validate saved settings and vault entries without connecting to live endpoints:

```bash
./nova config-check --offline --demo-keys
```

After starting the inference services, run `./nova trt-daemon --check`, `./nova config-check`, and `./nova doctor` for full live checks.

## Recovery

Re-run the same `./nova setup` command with `--resume` after resolving an error; independent stages continue even if one step fails. To collect redacted diagnostics, run:

```bash
./nova logs export --setup --no-doctor
```

Bootstrap transcripts are stored under `logs/` inside the Nova data directory (`~/.local/share/nova-cabin` or `~/.nova`). Check audio input and output routing on the cockpit with `wpctl status`.

## First driver and returning users

1. Open **Driver → Face ID**. Confirm the RealSense F455 is connected and review biometric consent. For a new user, choose **I agree**, enter a display name, select **Enroll new face**, and follow the single-face capture prompt.
2. If an enrolled face already exists on the camera, select **Use** (or **Rename** to update its label). Use **Re-enroll** only to replace an existing template.
3. Open **Driver → Profile**. Select an existing profile or **Add profile**, save the driver name, then select and authenticate the matching face to link it. Confirm **Face linked** appears—profiles link by verified biometric authentication, not by display name.
4. Once presence recognition works, connect the Google Workspace apps you need under **Driver → Apps**, then try a read-only query and a simulated vehicle control. Keep checkout in test mode; presence recognition does not replace payment approval.
