"""Isolated worker subprocess for ``Qwen/Qwen3-ASR-0.6B`` and ``1.7B`` using ``qwen-asr``."""
from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import logging
import sys
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("qwen_asr_worker")


def _disable_broken_cudnn() -> None:
    """Preload bundled cuDNN 9.x libs and disable cuDNN if conv2d probe fails on Thor."""
    try:
        import nvidia.cudnn  # type: ignore[import-not-found]

        lib_dir = Path(next(iter(nvidia.cudnn.__path__))) / "lib"
        if lib_dir.is_dir():
            for name in (
                "libcudnn.so.9",
                "libcudnn_ops.so.9",
                "libcudnn_graph.so.9",
                "libcudnn_heuristic.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_engines_runtime_compiled.so.9",
                "libcudnn_engines_tensor_ir.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn_adv.so.9",
            ):
                p = lib_dir / name
                if p.is_file():
                    try:
                        ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass
    except Exception as exc:  # noqa: BLE001
        log.debug("nvidia.cudnn preload skipped: %s", exc)

    try:
        import torch
        import torch.nn.functional as F

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            x = torch.zeros(1, 1, 8, 8, device="cuda", dtype=dtype)
            w = torch.zeros(2, 1, 3, 3, device="cuda", dtype=dtype)
            F.conv2d(x, w)
    except Exception as exc:  # noqa: BLE001
        log.debug("cuDNN conv2d probe failed (%s); disabling cuDNN fallback", exc)
        try:
            import torch

            torch.backends.cudnn.enabled = False
        except Exception as exc2:  # noqa: BLE001
            log.debug("failed to disable cudnn: %s", exc2)


def _decode_wav_b64(wav_b64: str) -> tuple[np.ndarray, int]:
    raw = base64.b64decode(wav_b64)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        pcm = wf.readframes(wf.getnframes())
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, sr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Qwen3-ASR JSON-line worker")
    parser.add_argument("--model", required=True, help="HF repo ID or local path")
    args = parser.parse_args(argv)

    proto_out = sys.stdout
    # Keep noisy third-party prints off stdout so only JSON lines reach the parent process.
    sys.stdout = sys.stderr

    _disable_broken_cudnn()
    import torch
    from qwen_asr import Qwen3ASRModel

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device_map = "cuda:0"
    else:
        dtype = torch.float32
        device_map = "cpu"

    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=device_map,
        max_new_tokens=256,
    )

    proto_out.write(json.dumps({"ready": True}) + "\n")
    proto_out.flush()

    for line in sys.stdin:
        text_line = line.strip()
        if not text_line:
            continue
        try:
            req = json.loads(text_line)
            if req.get("quit"):
                break
            audio, sr = _decode_wav_b64(req["wav_b64"])
            if audio.size == 0:
                proto_out.write(json.dumps({"text": ""}) + "\n")
            else:
                lang = req.get("language")
                results = model.transcribe(audio=(audio, sr), language=lang)
                transcript = (results[0].text if results else "").strip()
                proto_out.write(json.dumps({"text": transcript}) + "\n")
        except Exception as exc:  # noqa: BLE001
            proto_out.write(json.dumps({"error": str(exc)}) + "\n")
        proto_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
