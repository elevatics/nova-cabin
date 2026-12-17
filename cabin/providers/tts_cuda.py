"""Remote CUDA streaming TTS client over ``WS /ws/tts`` and ``POST /v1/audio/speech``."""
from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..audio import TTS_SR
from ..tts import Speech, estimate_words

log = logging.getLogger("tts.cuda")


class CudaRemoteTTS:
    """Streams 24 kHz PCM16 chunks from Thor's CUDA TTS server (``cuda_phonon`` / ``cuda_kokoro``)."""

    label = "CUDA TTS (remote)"

    def __init__(
        self,
        base_url: str,
        http: httpx.AsyncClient,
        *,
        model: str = "cuda_phonon",
        voice: str | None = None,
        ws_connect: Any = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.http = http
        self.model = (model or "cuda_phonon").strip()
        self.voice = (voice or "").strip() or None
        self._ws_connect = ws_connect

    def _ws_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://"):] + "/ws/tts"
        return "ws://" + self.base_url[len("http://"):] + "/ws/tts"

    async def synth_stream(self, text: str) -> AsyncIterator[Speech]:
        clean = (text or "").strip()
        if not clean:
            return
        ws_fn = self._ws_connect
        if ws_fn is None:
            try:
                import websockets

                ws_fn = websockets.connect
            except ImportError:
                ws_fn = None

        started = False
        if ws_fn is not None:
            try:
                words = clean.split()
                word_idx = 0
                async with ws_fn(self._ws_url(), open_timeout=2.5, close_timeout=1.5) as ws:
                    await ws.send(json.dumps({"text": clean, "model": self.model, "voice": self.voice}))
                    while True:
                        frame = await ws.recv()
                        if isinstance(frame, (bytes, bytearray)):
                            pcm = bytes(frame)
                            if not pcm:
                                continue
                            dur = len(pcm) / 2 / TTS_SR
                            # Distribute estimated word timings across streamed chunks proportionally
                            n_take = max(1, min(len(words) - word_idx, round(dur / 0.25))) if word_idx < len(words) else 0
                            chunk_words = (
                                estimate_words(" ".join(words[word_idx:word_idx + n_take]), dur)
                                if n_take > 0
                                else []
                            )
                            word_idx += n_take
                            started = True
                            yield Speech(pcm, chunk_words)
                        elif isinstance(frame, str):
                            msg = json.loads(frame)
                            if msg.get("type") == "error":
                                raise RuntimeError(str(msg.get("detail") or "CUDA TTS WS error"))
                            if msg.get("type") == "done":
                                if word_idx < len(words):
                                    yield Speech(b"", estimate_words(" ".join(words[word_idx:]), 0.25))
                                return
                return
            except Exception as exc:
                if started:
                    raise
                log.debug("CUDA WS TTS unavailable, falling back to HTTP /v1/audio/speech: %s", exc)

        r = await self.http.post(
            f"{self.base_url}/v1/audio/speech",
            json={"model": self.model, "input": clean, "voice": self.voice, "response_format": "pcm"},
            timeout=15.0,
        )
        r.raise_for_status()
        pcm = bytes(r.content)
        yield Speech(pcm, estimate_words(clean, len(pcm) / 2 / TTS_SR))

    async def synth(self, text: str) -> Speech:
        pcm: list[bytes] = []
        words: list[tuple[str, float, float]] = []
        offset = 0.0
        async for chunk in self.synth_stream(text):
            if chunk.pcm16:
                pcm.append(chunk.pcm16)
            words.extend((w, offset + s, d) for w, s, d in chunk.words)
            offset += chunk.duration
        return Speech(b"".join(pcm), words)


__all__ = ["CudaRemoteTTS"]
