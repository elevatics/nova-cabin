"""On-device CUDA Speech-to-Text provider for NVIDIA Jetson AGX Thor.

Supports:
- ``cuda_cohere``: ``CohereLabs/cohere-transcribe-2.0-nano`` (or ``cohere-transcribe-2.0``)
- ``cuda_nemotron``: ``nvidia/nemotron-speech-streaming-en-0.6b``

All ``torch`` / ``transformers`` imports stay lazy so CPU-only CI environments never
require CUDA wheels when importing ``cabin.stt`` or passing mocked transducers.
"""
from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from ..audio import MIC_SR, wav_bytes

log = logging.getLogger("stt.cuda")

DEFAULT_COHERE_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
DEFAULT_NEMOTRON_MODEL = "nvidia/nemotron-speech-streaming-en-0.6b"
MIN_UTTERANCE_BYTES = int(MIC_SR * 0.25) * 2  # 250 ms @ 16 kHz mono PCM16

_DEFAULT_MODELS: dict[str, str] = {
    "cuda_cohere": DEFAULT_COHERE_MODEL,
    "cuda_nemotron": DEFAULT_NEMOTRON_MODEL,
}

_LABELS: dict[str, str] = {
    "cuda_cohere": "Cohere Transcribe 2 Nano (CUDA)",
    "cuda_nemotron": "Nemotron Streaming 0.6B (CUDA)",
}

_CUDNN_CHECKED = False


def _ensure_cudnn() -> None:
    """Preload bundled cuDNN 9.x libs and fall back to cuDNN disabled if probe mismatches."""
    global _CUDNN_CHECKED
    if _CUDNN_CHECKED:
        return
    _CUDNN_CHECKED = True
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
        log.warning("cuDNN conv2d probe failed (%s); disabling cuDNN fallback", exc)
        try:
            import torch

            torch.backends.cudnn.enabled = False
        except Exception as exc2:  # noqa: BLE001
            log.debug("failed to disable cudnn: %s", exc2)


class _CudaBufferedSession:
    """Buffers 16 kHz PCM16 frames and runs ``transcribe_sync`` asynchronously on ``finish()``."""

    def __init__(self, stt: CudaSTT) -> None:
        self._stt = stt
        self._pcm = bytearray()

    async def feed(self, pcm: bytes) -> None:
        if pcm:
            self._pcm.extend(pcm)

    async def finish(self) -> str:
        if len(self._pcm) < MIN_UTTERANCE_BYTES:
            return ""
        raw = bytes(self._pcm)
        return (await asyncio.to_thread(self._stt.transcribe_sync, raw)).strip()

    async def cancel(self) -> None:
        self._pcm.clear()


class CudaSTT:
    """Thor CUDA ASR backend compatible with ``SessionStore``/``Engine`` and ``ParakeetCppSTTService``."""

    def __init__(
        self,
        kind: str = "cuda_cohere",
        model: str | None = None,
        lang: str = "en",
        *,
        base_url: str | None = None,
        http_client: httpx.Client | None = None,
        transcribe_fn: Callable[[bytes], str] | None = None,
    ) -> None:
        if kind not in _DEFAULT_MODELS:
            raise ValueError(f"Unsupported CUDA STT kind {kind!r}; expected one of {tuple(_DEFAULT_MODELS)}")
        self.kind = kind
        self.model = model or _DEFAULT_MODELS[kind]
        self.lang = (lang or "en").split("-")[0]
        self.label = _LABELS[kind]
        self._base_url = (base_url or "").strip().rstrip("/") or None
        self._http_client = http_client
        self._transcribe_fn = transcribe_fn
        self._processor: Any = None
        self._hf_model: Any = None
        self._device = "cpu"
        self._dtype: Any = None
        self._loaded = (transcribe_fn is not None) or (self._base_url is not None)

    def _load(self) -> None:
        if self._loaded:
            return
        import torch

        if torch.cuda.is_available():
            _ensure_cudnn()
            self._device = "cuda"
            self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self._device = "cpu"
            self._dtype = torch.float32

        if self.kind == "cuda_cohere":
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.model)
            self._hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model,
                dtype=self._dtype,
            ).to(self._device)
        else:
            from transformers import AutoModelForRNNT, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.model)
            self._hf_model = AutoModelForRNNT.from_pretrained(
                self.model,
                dtype=self._dtype,
            ).to(self._device)
        self._hf_model.eval()
        self._loaded = True

    def warm(self) -> None:
        """Eagerly load weights onto Thor GPU."""
        self._load()

    def session(self, _on_partial: Any = None) -> _CudaBufferedSession:
        return _CudaBufferedSession(self)

    def transcribe_sync(self, pcm: bytes) -> str:
        """Transcribe raw 16 kHz mono PCM16 bytes synchronously."""
        if not pcm or len(pcm) < MIN_UTTERANCE_BYTES:
            return ""
        if self._transcribe_fn is not None:
            return str(self._transcribe_fn(pcm) or "").strip()
        if self._base_url is not None:
            payload = {"model": self.kind, "language": self.lang, "response_format": "json"}
            files = {"file": ("speech.wav", wav_bytes(pcm), "audio/wav")}
            url = f"{self._base_url}/v1/audio/transcriptions"
            if self._http_client is not None:
                resp = self._http_client.post(url, data=payload, files=files)
            else:
                resp = httpx.post(url, data=payload, files=files, timeout=30.0)
            resp.raise_for_status()
            return str(resp.json().get("text") or "").strip()

        self._load()
        import torch

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""

        if self.kind == "cuda_cohere":
            if hasattr(self._processor, "apply_transcription_request"):
                inputs = self._processor.apply_transcription_request(audio, language=self.lang)
            else:
                inputs = self._processor(audio, sampling_rate=MIC_SR, return_tensors="pt")
            inputs = inputs.to(self._device, dtype=self._dtype)
            with torch.inference_mode():
                outputs = self._hf_model.generate(**inputs)
            decode_kw: dict[str, Any] = {"skip_special_tokens": True}
            if "audio_chunk_index" in inputs:
                decode_kw["audio_chunk_index"] = inputs["audio_chunk_index"]
            decoded = self._processor.decode(outputs, **decode_kw)
            text = decoded[0] if isinstance(decoded, list) and decoded else (decoded or "")
            return str(text).strip()

        inputs = self._processor(audio, sampling_rate=MIC_SR, return_tensors="pt")
        inputs = inputs.to(self._device, dtype=self._dtype)
        with torch.inference_mode():
            outputs = self._hf_model.generate(**inputs)
        decoded = self._processor.batch_decode(outputs, skip_special_tokens=True)
        return (decoded[0] if decoded else "").strip()


def load_cuda_stt(
    kind: str = "cuda_cohere",
    model: str | None = None,
    lang: str = "en",
    *,
    base_url: str | None = None,
    http_client: httpx.Client | None = None,
    transcribe_fn: Callable[[bytes], str] | None = None,
) -> CudaSTT | None:
    """Create a ``CudaSTT`` provider if local CUDA deps, ``base_url``, or ``transcribe_fn`` are present."""
    if kind not in _DEFAULT_MODELS:
        raise ValueError(f"Unsupported CUDA STT kind {kind!r}; expected one of {tuple(_DEFAULT_MODELS)}")
    clean_url = (base_url or "").strip().rstrip("/") or None
    if transcribe_fn is None and clean_url is None and (
        importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None
    ):
        log.warning(
            "STT_PROVIDER=%s requested, but torch/transformers and CUDA_STT_URL are missing in this Python env "
            "(use .venv-asr on Thor, run scripts/stt_cuda_server.py, or pass mocked transcribe_fn)",
            kind,
        )
        return None
    return CudaSTT(kind=kind, model=model, lang=lang, base_url=clean_url, http_client=http_client, transcribe_fn=transcribe_fn)
