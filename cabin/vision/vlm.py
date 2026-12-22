"""Parent-side wrapper for Qwen3-VL / Qwen2-VL scene questions running in a spawned child."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import multiprocessing as mp
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from ..guard import is_local_url
from ..guard.pii import Redactor
from ..think_filter import ThinkStripper, strip_think_tags
from ..trt_broker.openai_transport import BASE_URL as TRT_BASE_URL
from ..trt_broker.openai_transport import trt_async_http_client
from . import hailo_models
from .scene_answer import SCENE_SCHEMA, STRUCTURED_SUFFIX, parse_scene_answer

log = logging.getLogger("vision.vlm")

QUESTIONS: dict[str, str] = {
    "rear_occupied": "Is anyone sitting in the back seat? Answer yes or no.",
    "seat_items": "List objects left on the seats, at most 5 words.",
    "driver_holding": "What is the driver holding? At most 4 words.",
}
MAX_ANSWER_CHARS = 80
PARKED_MAX_KMH = 2.0
DEFAULT_IDLE_S = 300.0
DEFAULT_MAX_TOKENS = 48
STRUCTURED_MAX_TOKENS = 512
STRUCTURED_SUMMARY_CHARS = 160
STARTUP_TIMEOUT_S = 180.0
SYSTEM_PROMPT = "You are a concise, accurate cabin assistant. Answer plainly in a few words."


def resolve_vlm_hef(model: str | None = None) -> Path:
    """Resolve the requested Hailo VLM HEF, falling back from qwen3-vl to qwen2-vl when absent."""
    choice = (model or os.environ.get("HAILO_VLM", "qwen3-vl") or "qwen3-vl").strip().lower()
    if choice == "qwen2-vl":
        return hailo_models.hef("Qwen2-VL-2B-Instruct.hef")
    try:
        return hailo_models.hef("Qwen3-VL-2B-Instruct.hef")
    except FileNotFoundError:
        return hailo_models.hef("Qwen2-VL-2B-Instruct.hef")


def fit_frame(img: np.ndarray, shape: tuple[int, ...], dtype=np.uint8) -> np.ndarray:
    """Letterbox ``img`` (HxWx3 RGB) into the VLM input ``shape`` (h, w[, 3])."""
    import cv2

    h, w = int(shape[0]), int(shape[1])
    ih, iw = img.shape[:2]
    s = min(w / max(iw, 1), h / max(ih, 1))
    nw, nh = max(1, round(iw * s)), max(1, round(ih * s))
    resized = cv2.resize(np.ascontiguousarray(img), (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return np.array(canvas, dtype=dtype, order="C")


def build_prompt(question: str, with_image: bool = True) -> list[dict]:
    parts: list[dict] = []
    if with_image:
        parts.append({"type": "image"})
    parts.append({"type": "text", "text": question})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": parts},
    ]


def resolve_prompt(question_id: str, *, free_text: str | None = None,
                   speed_kmh: float = 0.0) -> tuple[str, str]:
    """Validate and resolve a canned ``question_id`` or parked-only ``free`` question."""
    qid = (question_id or "").strip()
    if qid in QUESTIONS:
        return qid, QUESTIONS[qid]
    if qid == "free" and free_text and free_text.strip():
        if speed_kmh >= PARKED_MAX_KMH:
            raise ValueError("free-text scene questions are only allowed when parked")
        return "free", free_text.strip()
    raise ValueError(f"unknown scene question: {question_id!r}")


def sanitize_answer(raw: str, redactor: Redactor | None = None, *, redact: bool = True,
                    limit: int = MAX_ANSWER_CHARS) -> str:
    """Strip think/special tokens, normalize whitespace, optionally redact PII, and cap at ``MAX_ANSWER_CHARS``."""
    text = strip_think_tags((raw or "").replace("<|im_end|>", " "))
    text = " ".join(text.split())
    clean = (redactor or Redactor()).redact(text) if redact else text
    if len(clean) > limit:
        clean = clean[:limit].rstrip()
    return clean


def encode_frame_jpeg_b64(img: np.ndarray, max_dim: int = 768) -> str:
    """Encode an HxWx3 RGB uint8 numpy frame as a base64 JPEG for Ollama vision."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    if max(pil.size) > max_dim:
        pil.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _ProcessWorker:
    """Manages a spawned ``vlm_worker`` child process over a Pipe."""

    def __init__(self, hef_path: Path) -> None:
        from .vlm_worker import worker_main

        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker_main, args=(child, str(hef_path)), daemon=True, name="vlm-worker")
        proc.start()
        child.close()
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while not parent.poll(0.2):
            if not proc.is_alive() or time.monotonic() > deadline:
                proc.kill()
                proc.join(5)
                parent.close()
                raise RuntimeError("VLM worker did not start")
        msg = parent.recv()
        if msg[0] != "ready":
            proc.kill()
            proc.join(5)
            parent.close()
            raise RuntimeError(msg[1])
        self._proc = proc
        self._conn = parent
        self.shape = tuple(msg[1])
        self.dtype = str(msg[2])

    def generate(self, prompt: list[dict], frames: list[np.ndarray], max_tokens: int,
                 timeout_s: float = 30.0) -> str:
        self._conn.send(("gen", prompt, frames, max_tokens))
        parts: list[str] = []
        deadline = time.monotonic() + timeout_s
        while True:
            if time.monotonic() > deadline:
                try:
                    self._conn.send(("stop",))
                except (OSError, BrokenPipeError):
                    pass
                raise TimeoutError("VLM generation timed out")
            if not self._conn.poll(0.05):
                if not self._proc.is_alive():
                    raise RuntimeError("VLM worker process died")
                continue
            msg = self._conn.recv()
            if msg[0] == "tok":
                parts.append(msg[1])
            elif msg[0] == "done":
                return "".join(parts)
            elif msg[0] == "error":
                raise RuntimeError(msg[1])

    def close(self) -> None:
        try:
            self._conn.send(("quit",))
        except (OSError, BrokenPipeError):
            pass
        self._proc.join(10)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(5)
        try:
            self._conn.close()
        except OSError:
            pass


class HailoVlm:
    """Lazy-loading, idle-unloading parent handle for scene questions."""

    def __init__(self, *, hef: str | Path | None = None, model: str | None = None, bus=None,
                 speed_kmh: Callable[[], float] | None = None, idle_s: float = DEFAULT_IDLE_S,
                 redactor: Redactor | None = None, worker_factory: Callable[[Path], object] | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS, gen_timeout_s: float = 30.0) -> None:
        self._hef = Path(hef) if hef is not None else None
        self._model = model
        self._bus = bus
        self._speed_kmh = speed_kmh or (lambda: 0.0)
        self._idle_s = max(float(idle_s), 0.0)
        self._redactor = redactor or Redactor()
        self._worker_factory = worker_factory
        self._max_tokens = int(max_tokens)
        self._gen_timeout_s = float(gen_timeout_s)
        self._worker = None
        self._lock: asyncio.Lock | None = None
        self._idle_handle: asyncio.TimerHandle | None = None
        self._unload_task: asyncio.Task | None = None
        self._closed = False

    @property
    def loaded(self) -> bool:
        return self._worker is not None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _cancel_idle(self) -> None:
        if self._idle_handle is not None:
            self._idle_handle.cancel()
            self._idle_handle = None

    def _arm_idle(self) -> None:
        self._cancel_idle()
        if self._idle_s <= 0 or self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._idle_handle = loop.call_later(self._idle_s, self._on_idle_timeout)

    def _on_idle_timeout(self) -> None:
        self._idle_handle = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._unload_task is None or self._unload_task.done():
            self._unload_task = loop.create_task(self.unload())

    def _spawn_process(self, hef_path: Path):
        return _ProcessWorker(hef_path)

    def _ensure_worker(self):
        if self._worker is not None:
            return self._worker
        hef_path = self._hef if self._hef is not None else resolve_vlm_hef(self._model)
        factory = self._worker_factory or self._spawn_process
        self._worker = factory(hef_path)
        return self._worker

    async def unload(self) -> None:
        self._cancel_idle()
        async with self._get_lock():
            worker, self._worker = self._worker, None
            if worker is not None:
                try:
                    await asyncio.to_thread(worker.close)
                except Exception:
                    log.debug("vlm worker close failed", exc_info=True)

    async def close(self) -> None:
        self._closed = True
        self._cancel_idle()
        task = self._unload_task
        if task is not None and not task.done():
            task.cancel()
        await self.unload()

    async def ask(self, frame: np.ndarray, question_id: str, *, free_text: str | None = None) -> str:
        """Answer a scene question for ``frame`` and publish ``vlm.answer``."""
        qid, question = resolve_prompt(question_id, free_text=free_text, speed_kmh=float(self._speed_kmh()))
        async with self._get_lock():
            if self._closed:
                raise RuntimeError("VLM is closed")
            self._cancel_idle()
            worker = await asyncio.to_thread(self._ensure_worker)
            shape = getattr(worker, "shape", (336, 336, 3))
            dtype_str = str(getattr(worker, "dtype", "uint8")).lower()
            dtype = np.float32 if "float" in dtype_str else np.uint8
            fitted = fit_frame(frame, shape, dtype=dtype)
            prompt = build_prompt(question, with_image=True)
            stop = threading.Event()
            try:
                _ = stop
                raw = await asyncio.to_thread(worker.generate, prompt, [fitted],
                                              self._max_tokens, self._gen_timeout_s)
            finally:
                self._arm_idle()
        clean = sanitize_answer(raw, self._redactor)
        if self._bus is not None:
            self._bus.publish("vlm.answer", {"question_id": qid, "label": clean})
        return clean


class OllamaVlm:
    """Local/LAN Ollama multimodal VLM (``gemma4:e4b``) for cabin scene questions."""

    def __init__(
        self,
        *,
        model: str = "gemma4:e4b",
        base_url: str = "http://127.0.0.1:11434",
        bus=None,
        speed_kmh: Callable[[], float] | None = None,
        redactor: Redactor | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        gen_timeout_s: float = 30.0,
        keep_alive: int | str = -1,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = (model or "gemma4:e4b").strip()
        self._base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
        self._bus = bus
        self._speed_kmh = speed_kmh or (lambda: 0.0)
        self._redactor = redactor or Redactor()
        self._max_tokens = int(max_tokens)
        self._gen_timeout_s = float(gen_timeout_s)
        self._keep_alive = keep_alive
        self._http = http
        self._owns_http = http is None
        self._closed = False
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self._gen_timeout_s)
            self._owns_http = True
        return self._http

    async def unload(self) -> None:
        self._loaded = False

    async def close(self) -> None:
        self._closed = True
        self._loaded = False
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    async def ask(self, frame: np.ndarray, question_id: str, *, free_text: str | None = None) -> str:
        """Answer a scene question for ``frame`` via ``/api/chat`` and publish ``vlm.answer``."""
        qid, question = resolve_prompt(question_id, free_text=free_text, speed_kmh=float(self._speed_kmh()))
        if self._closed:
            raise RuntimeError("VLM is closed")
        img_b64 = encode_frame_jpeg_b64(frame)
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question, "images": [img_b64]},
            ],
            "stream": False,
            "think": False,
            "keep_alive": self._keep_alive,
            "options": {"num_predict": self._max_tokens},
        }
        r = await self._client().post(f"{self._base_url}/api/chat", json=body, timeout=self._gen_timeout_s)
        r.raise_for_status()
        data = r.json()
        self._loaded = True
        raw = ((data.get("message") or {}).get("content")) or ""
        clean = sanitize_answer(raw, self._redactor, redact=not is_local_url(self._base_url))
        if self._bus is not None:
            self._bus.publish("vlm.answer", {"question_id": qid, "label": clean})
        return clean

    async def ask_structured(self, frame: np.ndarray, question_id: str, *, free_text: str | None = None) -> dict:
        """Like ``ask`` but with a JSON schema in ``format``: summary plus normalized object boxes."""
        qid, question = resolve_prompt(question_id, free_text=free_text, speed_kmh=float(self._speed_kmh()))
        if self._closed:
            raise RuntimeError("VLM is closed")
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question + STRUCTURED_SUFFIX, "images": [encode_frame_jpeg_b64(frame)]},
            ],
            "stream": False,
            "think": False,
            "format": SCENE_SCHEMA,
            "keep_alive": self._keep_alive,
            "options": {"num_predict": STRUCTURED_MAX_TOKENS, "temperature": 0},
        }
        r = await self._client().post(f"{self._base_url}/api/chat", json=body, timeout=self._gen_timeout_s)
        r.raise_for_status()
        self._loaded = True
        raw = ((r.json().get("message") or {}).get("content")) or ""
        return finish_structured(qid, raw, self._redactor, self._bus, redact=not is_local_url(self._base_url))


# Match only complete JSON string units, leaving a split escape for the next delta.
_SUMMARY_PREFIX = re.compile(r'[,{]\s*"summary"\s*:\s*"((?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*)')


def _partial_summary(text: str) -> str:
    match = _SUMMARY_PREFIX.search(text)
    if not match:
        return ""
    summary = json.loads('"' + match.group(1) + '"')
    # A surrogate pair or a special token may span multiple deltas.
    if summary and "\ud800" <= summary[-1] <= "\udbff":
        summary = summary[:-1]
    pos = summary.rfind("<")
    if pos >= 0 and "<|im_end|>".startswith(summary[pos:]):
        summary = summary[:pos]
    return sanitize_answer(ThinkStripper()(summary), redact=False, limit=STRUCTURED_SUMMARY_CHARS)


class TrtVlm:
    """Cabin scene questions answered by the ``vlm`` engine of the local TensorRT Edge-LLM daemon."""

    def __init__(
        self,
        *,
        sock_path: str,
        model: str = "vlm",
        bus=None,
        speed_kmh: Callable[[], float] | None = None,
        redactor: Redactor | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        gen_timeout_s: float = 30.0,
    ) -> None:
        self._sock_path = sock_path
        self._model = (model or "vlm").strip()
        self._bus = bus
        self._speed_kmh = speed_kmh or (lambda: 0.0)
        self._redactor = redactor or Redactor()
        self._max_tokens = int(max_tokens)
        self._gen_timeout_s = float(gen_timeout_s)
        self._http: httpx.AsyncClient | None = None
        self._closed = False
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = trt_async_http_client(self._sock_path, lane="omni_interactive", timeout=self._gen_timeout_s)
        return self._http

    async def unload(self) -> None:
        self._loaded = False

    async def close(self) -> None:
        self._closed = True
        self._loaded = False
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def ask(self, frame: np.ndarray, question_id: str, *, free_text: str | None = None) -> str:
        """Answer a scene question for ``frame`` on the daemon's interactive lane and publish ``vlm.answer``."""
        qid, question = resolve_prompt(question_id, free_text=free_text, speed_kmh=float(self._speed_kmh()))
        if self._closed:
            raise RuntimeError("VLM is closed")
        img_b64 = encode_frame_jpeg_b64(frame)
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ]},
            ],
            "stream": False,
            "max_tokens": self._max_tokens,
            "temperature": 0.0,
        }
        r = await self._client().post(f"{TRT_BASE_URL}/chat/completions", json=body, timeout=self._gen_timeout_s)
        r.raise_for_status()
        self._loaded = True
        raw = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        clean = sanitize_answer(raw, self._redactor, redact=False)       # on-device socket
        if self._bus is not None:
            self._bus.publish("vlm.answer", {"question_id": qid, "label": clean})
        return clean

    def _structured_request(self, frame: np.ndarray, question_id: str, free_text: str | None,
                            *, stream: bool) -> tuple[str, dict]:
        qid, question = resolve_prompt(question_id, free_text=free_text, speed_kmh=float(self._speed_kmh()))
        if self._closed:
            raise RuntimeError("VLM is closed")
        img_b64 = encode_frame_jpeg_b64(frame)
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": question + STRUCTURED_SUFFIX},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ]},
            ],
            "stream": stream,
            "max_tokens": STRUCTURED_MAX_TOKENS,
            "temperature": 0.0,
            "guided_decoding": {"json_schema": SCENE_SCHEMA, "jump_forward": True},
        }
        return qid, body

    async def ask_structured(self, frame: np.ndarray, question_id: str, *, free_text: str | None = None) -> dict:
        """Like ``ask`` but with guided JSON: ``{"summary": str, "objects": [{label, confidence, box}]}``."""
        qid, body = self._structured_request(frame, question_id, free_text, stream=False)
        r = await self._client().post(f"{TRT_BASE_URL}/chat/completions", json=body, timeout=self._gen_timeout_s)
        r.raise_for_status()
        self._loaded = True
        raw = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        return finish_structured(qid, raw, self._redactor, self._bus, redact=False)

    async def ask_structured_stream(self, frame: np.ndarray, question_id: str, *, free_text: str | None = None,
                                    on_summary: Callable[[str], None]) -> dict:
        """Emit cumulative summary text as it arrives, publishing only the finished answer."""
        qid, body = self._structured_request(frame, question_id, free_text, stream=True)
        raw = previous = ""
        async with self._client().stream("POST", f"{TRT_BASE_URL}/chat/completions",
                                         json=body, timeout=self._gen_timeout_s) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise RuntimeError("Scene analysis stream failed")
                choice = (chunk.get("choices") or [{}])[0]
                content = (choice.get("delta") or {}).get("content")
                if not content:
                    continue
                raw += content
                summary = _partial_summary(strip_think_tags(raw))
                if summary and summary != previous:
                    on_summary(summary)
                    previous = summary
            else:
                raise RuntimeError("Scene analysis stream ended unexpectedly")
        self._loaded = True
        return finish_structured(qid, raw, self._redactor, self._bus, redact=False)


def finish_structured(qid: str, raw: str, redactor: Redactor, bus, *, redact: bool) -> dict:
    """Parse a structured reply, sanitize its text fields and publish ``vlm.answer`` with the summary."""
    summary, objects = parse_scene_answer(strip_think_tags(raw or ""))
    summary = sanitize_answer(summary, redactor, redact=redact, limit=STRUCTURED_SUMMARY_CHARS)
    for obj in objects:
        obj["label"] = sanitize_answer(obj["label"], redactor, redact=redact) or "object"
    if not summary and objects:
        summary = "Seen: " + ", ".join(dict.fromkeys(o["label"] for o in objects))
    if bus is not None:
        bus.publish("vlm.answer", {"question_id": qid, "label": summary})
    return {"summary": summary, "objects": objects}


def make_vlm(cfg, *, bus=None, speed_kmh: Callable[[], float] | None = None, idle_s: float = DEFAULT_IDLE_S):
    """Select ``TrtVlm`` for the TensorRT Edge-LLM daemon, ``OllamaVlm`` when configured/on Thor, else ``HailoVlm``."""
    backend = (os.environ.get("VLM_BACKEND") or cfg.get("VLM_BACKEND", "auto") or "auto").strip().lower()
    ollama_vlm = (os.environ.get("OLLAMA_VLM_MODEL") or cfg.get("OLLAMA_VLM_MODEL", "")).strip()
    provider = (os.environ.get("LLM_PROVIDER") or cfg.get("LLM_PROVIDER", "")).strip().lower()
    if backend == "trt_edgellm" or (backend == "auto" and provider == "trt_edgellm"):
        model = (os.environ.get("VLM_TRT_MODEL") or cfg.get("VLM_TRT_MODEL", "") or "main").strip()
        return TrtVlm(sock_path=cfg.trt_daemon_sock(), model=model, bus=bus, speed_kmh=speed_kmh)
    if backend == "ollama" or (backend == "auto" and (ollama_vlm or provider == "ollama")):
        base_url = cfg.ollama_base_url() if hasattr(cfg, "ollama_base_url") else (
            os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
        ).rstrip("/")
        keep_alive = cfg.ollama_keep_alive() if hasattr(cfg, "ollama_keep_alive") else -1
        return OllamaVlm(
            model=ollama_vlm or "gemma4:e4b",
            base_url=base_url,
            bus=bus,
            speed_kmh=speed_kmh,
            keep_alive=keep_alive,
        )
    hailo_model = (os.environ.get("HAILO_VLM") or cfg.get("HAILO_VLM", "qwen3-vl") or "qwen3-vl").strip()
    return HailoVlm(model=hailo_model, bus=bus, speed_kmh=speed_kmh, idle_s=idle_s)
