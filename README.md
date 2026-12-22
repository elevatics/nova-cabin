# Nova Cabin

Nova is a Qt Quick voice cockpit with on-device speech, vehicle simulation, navigation, cabin vision, and connected Workspace tools.

**[Install and pair Nova](INSTALL.md)** · [Development tunnel](INSTALL.md#dev-tunnel) · [Driver enrollment](INSTALL.md#first-driver-and-returning-users)

| Deployment | Cockpit | Inference | Peripherals |
| --- | --- | --- | --- |
| Demo | Jetson AGX Thor | Local TensorRT Edge-LLM, Cohere STT, Phonon TTS, and SCRFD | Raspberry Pi over LAN |
| Dev | Linux laptop | Thor LLM, VLM, and STT over SSH (optional remote SCRFD); local Phonon and audio I/O | Raspberry Pi over LAN |

## What runs where

The cockpit host owns the conversation loop, safety policy checks, tool execution, vehicle state, and UI. The paired Raspberry Pi serves camera frames, GPS fixes, and RealSense F455 Face ID over TLS. The Thor inference broker serves both the main LLM and vision roles. Vehicle controls operate on the built-in simulated vehicle model by default.

Web search uses Exa then Tavily when configured; background research runs through the LangChain/LangGraph pipeline. Store API keys in the local encrypted vault—driver profiles and device pairing keys remain strictly on-device.

## Daily use

After installation and inference startup:

```bash
./nova config-check
./nova pi check --no-frame
./nova run
```

Use `./nova run --sim` for the offline simulator. Note that `--demo` on `./nova setup` selects the Thor standalone deployment, whereas `--demo` on `./nova run` starts a guided simulation tour.

## Quick tryout

1. **Vehicle controls** — Ask for the fuel level and range, or say *"Set the sunroof to 30 percent."* Controls update in sync with the Vehicle Controls panel, and Park-only actions stay blocked while motion is unknown or active.
2. **Navigation** — Say *"Find a nearby café"* and then *"Navigate there."* Check the route preview, turn guidance, and arrival view.
3. **Mail** — Ask Nova to open a recent email, draft a reply, read it back, and edit it. Saving never sends; *"Send the draft"* always confirms recipients and requires explicit spoken approval. Background research cannot send email.
4. **Research** — Request a cited research brief, review the generated sections and sources, and confirm before exporting to Google Drive.
5. **Cabin camera & biometrics** — Open **Camera → Scene Scan** after pairing and consent to track cabin items in memory (no images or video are saved). Enrolled Face ID profiles handle greeting personalization and payment verification independently.

## Troubleshooting

Run `./nova config-check --offline` when inference services are stopped, or `./nova doctor` for full live checks. Inspect audio routing with `wpctl status`, and launch the cockpit from the active desktop session on the target display.

## Licence

Licensed for evaluation. For licensing enquiries, contact Elevatics AI: info@elevatics.com
