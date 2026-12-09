"""Unified streaming and batch ASR backend adapters for Jetson AGX Thor benchmarking."""
from __future__ import annotations

import base64
import ctypes
import gc
import io
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cabin.pipeline.pseudo_stream import PrefixStabilizer

from .asr_metrics import ensure_memory_headroom

log = logging.getLogger("asr.backends")

SAMPLE_RATE = 16000
_QWEN_ASR_TAG_RE = re.compile(r"^(?:language\s+[^\n<]+)?<asr_text>", re.IGNORECASE)


@dataclass(frozen=True)
class ASRModelSpec:
    id: str
    label: str
    repo_or_model: str
    runtime: str
    streaming_native: bool
    notes: str = ""


ASR_SPECS: dict[str, ASRModelSpec] = {
    "nemotron-streaming-0.6b": ASRModelSpec(
        id="nemotron-streaming-0.6b",
        label="NVIDIA Nemotron Speech Streaming 0.6B (CUDA)",
        repo_or_model="nvidia/nemotron-speech-streaming-en-0.6b",
        runtime="transformers-cuda",
        streaming_native=True,
        notes="Cache-aware FastConformer-RNNT via transformers AutoModelForRNNT on Thor CUDA",
    ),
    "nemotron-streaming-gguf": ASRModelSpec(
        id="nemotron-streaming-gguf",
        label="NVIDIA Nemotron Speech Streaming 0.6B (transcribe.cpp Q8)",
        repo_or_model="nvidia/nemotron-speech-streaming-en-0.6b",
        runtime="transcribe-cpp",
        streaming_native=True,
        notes="GGUF Q8_0 streaming via transcribe-cpp Vulkan GPU on Thor",
    ),
    "parakeet-tdt-0.6b-v3": ASRModelSpec(
        id="parakeet-tdt-0.6b-v3",
        label="NVIDIA Parakeet TDT 0.6B v3 (CUDA)",
        repo_or_model="nvidia/parakeet-tdt-0.6b-v3",
        runtime="transformers-cuda",
        streaming_native=False,
        notes="Multilingual FastConformer-TDT via transformers AutoModelForTDT on Thor CUDA",
    ),
    "parakeet-tdt-0.6b-v2": ASRModelSpec(
        id="parakeet-tdt-0.6b-v2",
        label="NVIDIA Parakeet TDT 0.6B v2 (onnx-asr CUDA/TRT)",
        repo_or_model="nemo-parakeet-tdt-0.6b-v2",
        runtime="onnx-asr-gpu",
        streaming_native=False,
        notes="English FastConformer-TDT via onnx-asr + onnxruntime-gpu",
    ),
    "cohere-transcribe-2.0-nano": ASRModelSpec(
        id="cohere-transcribe-2.0-nano",
        label="Cohere Transcribe 2.0 Nano 450M (CUDA)",
        repo_or_model="CohereLabs/cohere-transcribe-2.0-nano",
        runtime="transformers-cuda",
        streaming_native=False,
        notes="CohereAsrV2 450M via transformers AutoModelForSpeechSeq2Seq on Thor CUDA",
    ),
    "cohere-transcribe-2.0": ASRModelSpec(
        id="cohere-transcribe-2.0",
        label="Cohere Transcribe 2.0 2.15B (CUDA)",
        repo_or_model="CohereLabs/cohere-transcribe-2.0",
        runtime="transformers-cuda",
        streaming_native=False,
        notes="CohereAsrV2 2.15B via transformers AutoModelForSpeechSeq2Seq on Thor CUDA",
    ),
    "qwen3-asr-0.6b": ASRModelSpec(
        id="qwen3-asr-0.6b",
        label="Qwen3-ASR 0.6B (CUDA)",
        repo_or_model="Qwen/Qwen3-ASR-0.6B",
        runtime="transformers-cuda",
        streaming_native=False,
        notes="Qwen3ASRForConditionalGeneration 0.6B on Thor CUDA",
    ),
    "qwen3-asr-1.7b": ASRModelSpec(
        id="qwen3-asr-1.7b",
        label="Qwen3-ASR 1.7B (CUDA)",
        repo_or_model="Qwen/Qwen3-ASR-1.7B",
        runtime="transformers-cuda",
        streaming_native=False,
        notes="Qwen3ASRForConditionalGeneration 1.7B on Thor CUDA",
    ),
    "lfm3-audio-2b": ASRModelSpec(
        id="lfm3-audio-2b",
        label="LFM3-Audio 2B (Local Ollama)",
        repo_or_model="lfm3-audio:2b",
        runtime="ollama-audio",
        streaming_native=False,
        notes="Multimodal audio completion via local Ollama /v1/chat/completions",
    ),
    "mock": ASRModelSpec(
        id="mock",
        label="Mock ASR (Offline Test)",
        repo_or_model="mock",
        runtime="mock",
        streaming_native=True,
        notes="Deterministic offline mock backend for unit tests and UI dry runs",
    ),
}


def list_specs(*, include_mock: bool = False) -> list[dict[str, Any]]:
    return [asdict(s) for k, s in ASR_SPECS.items() if include_mock or k != "mock"]


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def pcm16_to_wav_bytes(pcm: bytes, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


class BaseASRBackend:
    """Common interface for batch + streaming ASR evaluation."""

    def __init__(self, spec: ASRModelSpec) -> None:
        self.spec = spec
        self.loaded = False
        self._buf = bytearray()
        self._last_partial_at = 0.0
        self._last_partial_bytes = 0
        self._stabilizer = PrefixStabilizer()
        self._partial_interval_s = 0.65
        self._min_partial_bytes = int(0.6 * SAMPLE_RATE) * 2
        self._min_new_bytes = int(0.25 * SAMPLE_RATE) * 2

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            log.debug("cuda cache empty skipped: %s", exc)

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        raise NotImplementedError

    def start_stream(self) -> None:
        self._buf.clear()
        self._last_partial_at = 0.0
        self._last_partial_bytes = 0
        self._stabilizer = PrefixStabilizer()

    def feed_pcm16(self, pcm: bytes) -> str | None:
        """Feed live speech audio; returns a stabilized partial string when available."""
        if not pcm:
            return None
        self._buf.extend(pcm)
        now = time.monotonic()
        if (
            len(self._buf) < self._min_partial_bytes
            or len(self._buf) - self._last_partial_bytes < self._min_new_bytes
            or now - self._last_partial_at < self._partial_interval_s
        ):
            return None
        self._last_partial_at = now
        self._last_partial_bytes = len(self._buf)
        # Bound pseudo-streaming window to latest 12s for low-latency partials
        tail_bytes = int(12.0 * SAMPLE_RATE) * 2
        window = bytes(self._buf[-tail_bytes:])
        try:
            hyp = self.transcribe_pcm16(window, SAMPLE_RATE)
        except Exception:  # noqa: BLE001
            return None
        stable = self._stabilizer.update(hyp)
        return stable or None

    def finish_stream(self) -> str:
        pcm = bytes(self._buf)
        self._buf.clear()
        self._stabilizer = PrefixStabilizer()
        if len(pcm) < int(0.15 * SAMPLE_RATE) * 2:
            return ""
        return self.transcribe_pcm16(pcm, SAMPLE_RATE).strip()


class MockASRBackend(BaseASRBackend):
    def __init__(self, spec: ASRModelSpec, reply: str = "navigate to the nearest supercharger") -> None:
        super().__init__(spec)
        self._reply = reply
        self._partial_interval_s = 0.05
        self._min_partial_bytes = 320
        self._min_new_bytes = 320

    def feed_pcm16(self, pcm: bytes) -> str | None:
        self._buf.extend(pcm)
        words = self._reply.split()
        if len(self._buf) >= 1600 and words:
            k = min(len(words), max(1, len(self._buf) // 3200))
            return " ".join(words[:k])
        return None

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        _ = (pcm, sr)
        return self._reply


_CUDNN_INITIALIZED = False


def _ensure_cudnn_loaded() -> None:
    """Preload bundled cuDNN 9.26 shared libraries in dependency order for PyTorch on Thor."""
    global _CUDNN_INITIALIZED
    if _CUDNN_INITIALIZED:
        return
    _CUDNN_INITIALIZED = True
    try:
        import nvidia.cudnn  # type: ignore[import-not-found]

        lib_dir = Path(next(iter(nvidia.cudnn.__path__))) / "lib"
        if lib_dir.is_dir():
            order = (
                "libcudnn.so.9",
                "libcudnn_ops.so.9",
                "libcudnn_graph.so.9",
                "libcudnn_heuristic.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_engines_runtime_compiled.so.9",
                "libcudnn_engines_tensor_ir.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn_adv.so.9",
            )
            for name in order:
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
        log.warning("cuDNN conv2d check failed (%s); disabling cuDNN fallback", exc)
        try:
            import torch

            torch.backends.cudnn.enabled = False
        except Exception as exc2:  # noqa: BLE001
            log.debug("failed to disable cudnn: %s", exc2)


def _pick_torch_device_and_dtype():
    import torch

    if torch.cuda.is_available():
        _ensure_cudnn_loaded()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


class NemotronStreamingTransformersBackend(BaseASRBackend):
    """``nvidia/nemotron-speech-streaming-en-0.6b`` via ``transformers`` ``AutoModelForRNNT``."""

    def __init__(self, spec: ASRModelSpec, lookahead_tokens: int = 6) -> None:
        super().__init__(spec)
        self._lookahead_tokens = lookahead_tokens
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._dtype = None
        self._stream_q: queue.Queue[np.ndarray | None] | None = None
        self._stream_thread: threading.Thread | None = None
        self._partial_text = ""
        self._final_text = ""
        self._stream_err: Exception | None = None
        self._stream_lock = threading.Lock()

    def load(self) -> None:
        if self.loaded:
            return
        ensure_memory_headroom(15.0)
        from transformers import AutoModelForRNNT, AutoProcessor

        self._device, self._dtype = _pick_torch_device_and_dtype()
        self._processor = AutoProcessor.from_pretrained(self.spec.repo_or_model)
        if hasattr(self._processor, "set_num_lookahead_tokens"):
            self._processor.set_num_lookahead_tokens(self._lookahead_tokens)
        self._model = AutoModelForRNNT.from_pretrained(
            self.spec.repo_or_model,
            dtype=self._dtype,
        ).to(self._device)
        self._model.eval()
        self.loaded = True
        self.transcribe_pcm16(b"\x00\x00" * (SAMPLE_RATE // 2), SAMPLE_RATE)

    def unload(self) -> None:
        self._finish_worker()
        self._model = None
        self._processor = None
        super().unload()

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        if not self.loaded:
            self.load()
        import torch

        audio = pcm16_to_float(pcm)
        if audio.size == 0:
            return ""
        inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
        inputs = inputs.to(self._device, dtype=self._dtype)
        with torch.inference_mode():
            output = self._model.generate(**inputs, return_dict_in_generate=True)
        decoded = self._processor.decode(output.sequences, skip_special_tokens=True)
        if isinstance(decoded, list):
            return (decoded[0] if decoded else "").strip()
        return str(decoded).strip()

    def start_stream(self) -> None:
        super().start_stream()
        if not self.loaded:
            self.load()
        self._finish_worker()
        self._partial_text = ""
        self._final_text = ""
        self._stream_err = None
        self._pending_samples = np.zeros(0, dtype=np.float32)
        self._first_chunk_sent = False

        # Start background cache-aware streaming generation when supported by processor
        proc = self._processor
        if not hasattr(proc, "num_samples_first_audio_chunk"):
            return
        self._stream_q = queue.Queue()
        self._stream_thread = threading.Thread(target=self._run_streaming_worker, daemon=True, name="nemotron-stream")
        self._stream_thread.start()

    def _run_streaming_worker(self) -> None:
        import torch
        from transformers import TextIteratorStreamer

        proc = self._processor
        q = self._stream_q
        assert q is not None
        first_n = int(proc.num_samples_first_audio_chunk)
        first_mel = int(proc.num_mel_frames_first_audio_chunk)
        step_samples = int(proc.num_samples_per_audio_chunk)
        step_mel = int(proc.num_mel_frames_per_audio_chunk)
        hop = int(proc.feature_extractor.hop_length)
        n_fft = int(proc.feature_extractor.n_fft)

        pending = np.zeros(0, dtype=np.float32)
        closed = False

        def pull_until(need: int) -> np.ndarray | None:
            nonlocal pending, closed
            while len(pending) < need and not closed:
                item = q.get()
                if item is None:
                    closed = True
                    break
                pending = np.concatenate([pending, item])
            if len(pending) == 0 and closed:
                return None
            if len(pending) < need:
                pad = np.zeros(need - len(pending), dtype=np.float32)
                out = np.concatenate([pending, pad])
                pending = np.zeros(0, dtype=np.float32)
                return out
            return pending

        try:
            chunk0 = pull_until(first_n)
            if chunk0 is None:
                return
            first_in = proc(
                chunk0[:first_n],
                sampling_rate=SAMPLE_RATE,
                is_streaming=True,
                is_first_audio_chunk=True,
                return_tensors="pt",
            ).to(self._device, dtype=self._dtype)

            consumed = first_mel * hop - n_fft // 2
            if consumed > 0:
                pending = pending[consumed:]

            def feat_gen():
                nonlocal pending, closed
                yield first_in.input_features[:, :first_mel, :]
                while True:
                    avail = pull_until(step_samples)
                    if avail is None:
                        break
                    seg = avail[:step_samples]
                    feat_in = proc(
                        seg,
                        sampling_rate=SAMPLE_RATE,
                        is_streaming=True,
                        is_first_audio_chunk=False,
                        return_tensors="pt",
                    ).to(self._device, dtype=self._dtype)
                    yield feat_in.input_features
                    adv = step_mel * hop
                    if adv > 0 and len(pending) >= adv:
                        pending = pending[adv:]
                    else:
                        pending = np.zeros(0, dtype=np.float32)
                    if closed and len(pending) == 0:
                        break

            streamer = TextIteratorStreamer(proc.tokenizer, skip_special_tokens=True)
            gen_kw = {**first_in, "input_features": feat_gen(), "streamer": streamer}
            with torch.inference_mode():
                t = threading.Thread(target=self._model.generate, kwargs=gen_kw, daemon=True)
                t.start()
                parts: list[str] = []
                for tok in streamer:
                    if tok:
                        parts.append(tok)
                        with self._stream_lock:
                            self._partial_text = "".join(parts).strip()
                t.join()
                with self._stream_lock:
                    self._final_text = "".join(parts).strip()
        except Exception as exc:  # noqa: BLE001
            self._stream_err = exc
            log.debug("nemotron streaming fallback triggered: %s", exc)

    def _finish_worker(self) -> None:
        if self._stream_q is not None:
            self._stream_q.put(None)
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=8.0)
        self._stream_q = None
        self._stream_thread = None

    def feed_pcm16(self, pcm: bytes) -> str | None:
        self._buf.extend(pcm)
        if self._stream_q is not None and self._stream_err is None:
            self._stream_q.put(pcm16_to_float(pcm))
            with self._stream_lock:
                txt = self._partial_text
            if txt and txt != getattr(self, "_last_emitted_partial", ""):
                self._last_emitted_partial = txt
                return txt
            return None
        return super().feed_pcm16(pcm)

    def finish_stream(self) -> str:
        pcm = bytes(self._buf)
        self._finish_worker()
        self._buf.clear()
        self._last_emitted_partial = ""
        if self._stream_err is None and self._final_text:
            return self._final_text
        if len(pcm) < int(0.15 * SAMPLE_RATE) * 2:
            return ""
        return self.transcribe_pcm16(pcm, SAMPLE_RATE).strip()


class NemotronGGUFBackend(BaseASRBackend):
    """``nvidia/nemotron-speech-streaming-en-0.6b`` Q8_0 GGUF via ``transcribe-cpp``."""

    def __init__(self, spec: ASRModelSpec) -> None:
        super().__init__(spec)
        self._tc = None
        self._model_path: str | None = None
        self._session_cm = None
        self._session = None

    def _resolve_gguf(self) -> str:
        env_path = os.environ.get("NEMOTRON_MODEL", "").strip()
        if env_path and Path(env_path).is_file():
            return env_path
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=self.spec.repo_or_model,
            filename="nemotron-speech-streaming-en-0.6b.q8_0.gguf",
        )

    def load(self) -> None:
        if self.loaded:
            return
        import transcribe_cpp

        self._model_path = self._resolve_gguf()
        self._tc = transcribe_cpp
        self.loaded = True

    def unload(self) -> None:
        self._close_session()
        self._tc = None
        super().unload()

    def _close_session(self) -> None:
        if self._session_cm is not None:
            try:
                self._session_cm.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                log.debug("transcribe.cpp session close ignored: %s", exc)
        self._session_cm = None
        self._session = None

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        if not self.loaded:
            self.load()
        assert self._tc is not None and self._model_path is not None
        with self._tc.Session(self._model_path, language="en-US", n_threads=4) as sess, sess.stream() as st:
            st.feed(pcm, sample_rate=sr)
            return (st.finish() or "").strip()

    def start_stream(self) -> None:
        super().start_stream()
        if not self.loaded:
            self.load()
        self._close_session()
        assert self._tc is not None and self._model_path is not None
        self._session_cm = self._tc.Session(self._model_path, language="en-US", n_threads=4)
        self._session = self._session_cm.__enter__()
        self._stream_cm = self._session.stream()
        self._stream_obj = self._stream_cm.__enter__()

    def feed_pcm16(self, pcm: bytes) -> str | None:
        self._buf.extend(pcm)
        if getattr(self, "_stream_obj", None) is not None and pcm:
            text = (self._stream_obj.feed(pcm, sample_rate=SAMPLE_RATE) or "").strip()
            if text and text != getattr(self, "_last_gguf_partial", ""):
                self._last_gguf_partial = text
                return text
        return None

    def finish_stream(self) -> str:
        self._buf.clear()
        self._last_gguf_partial = ""
        text = ""
        st = getattr(self, "_stream_obj", None)
        st_cm = getattr(self, "_stream_cm", None)
        if st is not None:
            try:
                text = (st.finish() or "").strip()
            finally:
                if st_cm is not None:
                    try:
                        st_cm.__exit__(None, None, None)
                    except Exception as exc:  # noqa: BLE001
                        log.debug("transcribe.cpp stream close ignored: %s", exc)
                self._stream_obj = None
                self._stream_cm = None
                self._close_session()
        return text


class ParakeetTDTTransformersBackend(BaseASRBackend):
    """``nvidia/parakeet-tdt-0.6b-v3`` via ``transformers`` ``AutoModelForTDT``."""

    def __init__(self, spec: ASRModelSpec) -> None:
        super().__init__(spec)
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._dtype = None

    def load(self) -> None:
        if self.loaded:
            return
        ensure_memory_headroom(15.0)
        from transformers import AutoModelForTDT, AutoProcessor

        self._device, self._dtype = _pick_torch_device_and_dtype()
        self._processor = AutoProcessor.from_pretrained(self.spec.repo_or_model)
        self._model = AutoModelForTDT.from_pretrained(
            self.spec.repo_or_model,
            dtype=self._dtype,
        ).to(self._device)
        self._model.eval()
        self.loaded = True
        self.transcribe_pcm16(b"\x00\x00" * (SAMPLE_RATE // 2), SAMPLE_RATE)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        super().unload()

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        if not self.loaded:
            self.load()
        import torch

        audio = pcm16_to_float(pcm)
        if audio.size == 0:
            return ""
        inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
        inputs = inputs.to(self._device, dtype=self._dtype)
        with torch.inference_mode():
            output = self._model.generate(**inputs, return_dict_in_generate=True)
        decoded = self._processor.decode(output.sequences, skip_special_tokens=True)
        if isinstance(decoded, list):
            return (decoded[0] if decoded else "").strip()
        return str(decoded).strip()


_ONNX_ASR_HF_REPOS = {
    "nemo-parakeet-tdt-0.6b-v2": "istupakov/parakeet-tdt-0.6b-v2-onnx",
    "nemo-parakeet-tdt-0.6b-v3": "istupakov/parakeet-tdt-0.6b-v3-onnx",
}


def _materialize_flat_onnx_dir(model_name: str) -> Path | None:
    """Resolve HF symlinks into hardlinked real files so ONNXRuntime ExternalData validation succeeds."""
    hf_repo = _ONNX_ASR_HF_REPOS.get(model_name)
    if not hf_repo:
        return None
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(repo_id=hf_repo))
    flat = Path.home() / ".cache" / "nova-asr-onnx" / model_name
    flat.mkdir(parents=True, exist_ok=True)
    for item in snap.iterdir():
        if item.name.startswith("."):
            continue
        src = item.resolve()
        dst = flat / item.name
        if src.is_file():
            if dst.exists() or dst.is_symlink():
                if not dst.is_symlink() and dst.stat().st_ino == src.stat().st_ino:
                    continue
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    return flat


class OnnxAsrBackend(BaseASRBackend):
    """``onnx-asr`` backend (``nemo-parakeet-tdt-0.6b-v2`` / ``v3``) on CUDA/TRT/CPU."""

    def __init__(self, spec: ASRModelSpec) -> None:
        super().__init__(spec)
        self._model = None
        self.active_providers: list[str] = []

    def load(self) -> None:
        if self.loaded:
            return
        ensure_memory_headroom(15.0)
        import onnx_asr
        import onnxruntime as ort

        flat_dir = _materialize_flat_onnx_dir(self.spec.repo_or_model)
        load_kw: dict[str, Any] = {}
        if flat_dir is not None:
            load_kw["path"] = str(flat_dir)
        avail = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not preferred:
            preferred = ["CPUExecutionProvider"]
        try:
            self._model = onnx_asr.load_model(self.spec.repo_or_model, providers=preferred, **load_kw)
            self.active_providers = preferred
        except Exception as exc:  # noqa: BLE001
            log.warning("onnx-asr CUDA load failed (%s); falling back to CPUExecutionProvider", exc)
            self._model = onnx_asr.load_model(self.spec.repo_or_model, providers=["CPUExecutionProvider"], **load_kw)
            self.active_providers = ["CPUExecutionProvider"]
        self.loaded = True
        self.transcribe_pcm16(b"\x00\x00" * (SAMPLE_RATE // 2), SAMPLE_RATE)

    def unload(self) -> None:
        self._model = None
        super().unload()

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        if not self.loaded:
            self.load()
        audio = pcm16_to_float(pcm)
        if audio.size == 0:
            return ""
        res = self._model.recognize(audio, sample_rate=sr)
        return str(res or "").strip()


class CohereTranscribeBackend(BaseASRBackend):
    """``CohereLabs/cohere-transcribe-2.0-nano`` and ``cohere-transcribe-2.0``."""

    def __init__(self, spec: ASRModelSpec) -> None:
        super().__init__(spec)
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._dtype = None

    def load(self) -> None:
        if self.loaded:
            return
        ensure_memory_headroom(15.0)
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._device, self._dtype = _pick_torch_device_and_dtype()
        self._processor = AutoProcessor.from_pretrained(self.spec.repo_or_model)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.spec.repo_or_model,
            dtype=self._dtype,
        ).to(self._device)
        self._model.eval()
        self.loaded = True
        self.transcribe_pcm16(b"\x00\x00" * (SAMPLE_RATE // 2), SAMPLE_RATE)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        super().unload()

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        if not self.loaded:
            self.load()
        import torch

        audio = pcm16_to_float(pcm)
        if audio.size == 0:
            return ""
        if hasattr(self._processor, "apply_transcription_request"):
            inputs = self._processor.apply_transcription_request(audio, language="en")
        else:
            inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
        inputs = inputs.to(self._device, dtype=self._dtype)
        with torch.inference_mode():
            outputs = self._model.generate(**inputs)
        decode_kw: dict[str, Any] = {"skip_special_tokens": True}
        if "audio_chunk_index" in inputs:
            decode_kw["audio_chunk_index"] = inputs["audio_chunk_index"]
        decoded = self._processor.decode(outputs, **decode_kw)
        if isinstance(decoded, list):
            return (decoded[0] if decoded else "").strip()
        return str(decoded).strip()


class Qwen3ASRBackend(BaseASRBackend):
    """``Qwen/Qwen3-ASR-0.6B`` and ``Qwen/Qwen3-ASR-1.7B`` via isolated ``.venv-qwen-asr`` worker or ``transformers``."""

    def __init__(self, spec: ASRModelSpec) -> None:
        super().__init__(spec)
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._dtype = None
        self._proc: subprocess.Popen[str] | None = None
        self._proc_lock = threading.Lock()

    @staticmethod
    def _worker_paths() -> tuple[Path, Path]:
        repo_root = Path(__file__).resolve().parent.parent
        worker_py = repo_root / ".venv-qwen-asr" / "bin" / "python"
        worker_script = Path(__file__).resolve().parent / "qwen_asr_worker.py"
        return worker_py, worker_script

    def _read_worker_json(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                rc = self._proc.poll()
                err = ""
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().strip()
                raise RuntimeError(f"qwen_asr_worker exited (rc={rc}): {err[-1000:]}")
            stripped = line.strip()
            if stripped.startswith("{"):
                return json.loads(stripped)

    def load(self) -> None:
        if self.loaded:
            return
        ensure_memory_headroom(15.0)
        worker_py, worker_script = self._worker_paths()
        if worker_py.is_file() and worker_script.is_file():
            self._proc = subprocess.Popen(
                [str(worker_py), str(worker_script), "--model", self.spec.repo_or_model],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            ready = self._read_worker_json()
            if "error" in ready:
                self.unload()
                raise RuntimeError(f"qwen_asr_worker failed on load: {ready['error']}")
            if not ready.get("ready"):
                self.unload()
                raise RuntimeError(f"Unexpected qwen_asr_worker handshake: {ready!r}")
            self.loaded = True
            self.transcribe_pcm16(b"\x00\x00" * (SAMPLE_RATE // 2), SAMPLE_RATE)
            return

        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

        self._device, self._dtype = _pick_torch_device_and_dtype()
        self._processor = AutoProcessor.from_pretrained(self.spec.repo_or_model)
        self._model = Qwen3ASRForConditionalGeneration.from_pretrained(
            self.spec.repo_or_model,
            dtype=self._dtype,
        ).to(self._device)
        self._model.eval()
        self.loaded = True
        self.transcribe_pcm16(b"\x00\x00" * (SAMPLE_RATE // 2), SAMPLE_RATE)

    def unload(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    try:
                        proc.stdin.write(json.dumps({"quit": True}) + "\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    proc.stdin.close()
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            finally:
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None and not stream.closed:
                        stream.close()
        self._model = None
        self._processor = None
        super().unload()

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        if not self.loaded:
            self.load()
        if not pcm:
            return ""
        if self._proc is not None:
            wav_b64 = base64.b64encode(pcm16_to_wav_bytes(pcm, sr)).decode("ascii")
            with self._proc_lock:
                if self._proc is None or self._proc.stdin is None:
                    raise RuntimeError("qwen_asr_worker is not running")
                self._proc.stdin.write(json.dumps({"wav_b64": wav_b64}) + "\n")
                self._proc.stdin.flush()
                resp = self._read_worker_json()
            if "error" in resp:
                raise RuntimeError(f"qwen_asr_worker inference error: {resp['error']}")
            return _QWEN_ASR_TAG_RE.sub("", str(resp.get("text") or "")).strip()

        import torch

        audio = pcm16_to_float(pcm)
        if audio.size == 0:
            return ""
        prompt = self._processor.apply_chat_template(
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            ],
            add_generation_prompt=True,
        )
        inputs = self._processor(text=prompt, audio=audio, return_tensors="pt")
        audio_cfg = getattr(self._model.config, "audio_config", None) or getattr(self._model.config, "thinker_config", None)
        n_win = int(getattr(audio_cfg, "n_window", 50) or 50)
        chunk_len = n_win * 2
        if "input_features" in inputs:
            t_len = inputs["input_features"].shape[-1]
            rem = t_len % chunk_len
            if rem:
                pad_n = chunk_len - rem
                inputs["input_features"] = torch.nn.functional.pad(inputs["input_features"], (0, pad_n))
                for mask_key in ("input_features_mask", "feature_attention_mask"):
                    if mask_key in inputs:
                        inputs[mask_key] = torch.nn.functional.pad(inputs[mask_key], (0, pad_n))
        inputs = inputs.to(self._device, dtype=self._dtype)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            outputs = self._model.generate(**inputs, max_new_tokens=256)
        gen_ids = outputs[:, prompt_len:]
        raw = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return _QWEN_ASR_TAG_RE.sub("", raw).strip()


class OllamaAudioBackend(BaseASRBackend):
    """``lfm3-audio:2b`` via local Ollama ``/v1/chat/completions`` ``input_audio``."""

    def __init__(self, spec: ASRModelSpec, base_url: str = "http://127.0.0.1:11434") -> None:
        super().__init__(spec)
        self._base_url = base_url.rstrip("/")

    def load(self) -> None:
        if self.loaded:
            return
        ensure_memory_headroom(12.0, keep_models=(self.spec.repo_or_model,))
        t = np.linspace(0, 0.5, SAMPLE_RATE // 2, endpoint=False)
        tone = (np.sin(2 * np.pi * 440 * t) * 400).astype(np.int16).tobytes()
        self.transcribe_pcm16(tone, SAMPLE_RATE)
        self.loaded = True

    def transcribe_pcm16(self, pcm: bytes, sr: int = SAMPLE_RATE) -> str:
        wav_b64 = base64.b64encode(pcm16_to_wav_bytes(pcm, sr)).decode("ascii")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=json.dumps({
                "model": self.spec.repo_or_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Perform ASR. Output only the exact words spoken in the audio.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                            {"type": "text", "text": "Transcribe the audio word for word."},
                        ],
                    },
                ],
                "stream": False,
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "keep_alive": -1,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "").strip()


def make_backend(model_id: str, *, ollama_base_url: str = "http://127.0.0.1:11434") -> BaseASRBackend:
    key = (model_id or "").strip()
    if key not in ASR_SPECS:
        raise ValueError(f"Unknown ASR model_id {model_id!r}; expected one of {sorted(ASR_SPECS)}")
    spec = ASR_SPECS[key]
    if key == "mock":
        return MockASRBackend(spec)
    if key == "nemotron-streaming-0.6b":
        return NemotronStreamingTransformersBackend(spec)
    if key == "nemotron-streaming-gguf":
        return NemotronGGUFBackend(spec)
    if key == "parakeet-tdt-0.6b-v3":
        return ParakeetTDTTransformersBackend(spec)
    if key == "parakeet-tdt-0.6b-v2":
        return OnnxAsrBackend(spec)
    if key in ("cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"):
        return CohereTranscribeBackend(spec)
    if key in ("qwen3-asr-0.6b", "qwen3-asr-1.7b"):
        return Qwen3ASRBackend(spec)
    if key == "lfm3-audio-2b":
        return OllamaAudioBackend(spec, base_url=ollama_base_url)
    raise ValueError(f"No backend registered for {key!r}")
