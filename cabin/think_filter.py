"""Streaming and single-shot filter to strip ``<think>...</think>`` blocks from model output."""
from __future__ import annotations

import re

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)


def _partial_tag_len(text: str, tag: str) -> int:
    """Length of the longest suffix of ``text`` that matches a non-empty strict prefix of ``tag``."""
    lower = text.lower()
    max_len = min(len(lower), len(tag) - 1)
    for n in range(max_len, 0, -1):
        if tag.startswith(lower[-n:]):
            return n
    return 0


class ThinkStripper:
    """Stateful streaming filter that drops ``<think>...</think>`` spans across chunk boundaries."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""
        self._trim_leading_ws = False
        self._emitted = False

    def __call__(self, chunk: str) -> str:
        if not chunk:
            return ""
        text = self._buf + chunk
        self._buf = ""
        out: list[str] = []
        pos = 0

        while pos < len(text):
            lower = text.lower()
            if self._in_think:
                end = lower.find(_CLOSE_TAG, pos)
                if end < 0:
                    hold = _partial_tag_len(text[pos:], _CLOSE_TAG)
                    self._buf = text[len(text) - hold:] if hold else ""
                    pos = len(text)
                    break
                pos = end + len(_CLOSE_TAG)
                self._in_think = False
                if not self._emitted:
                    self._trim_leading_ws = True
            else:
                start = lower.find(_OPEN_TAG, pos)
                if start < 0:
                    rem = text[pos:]
                    hold = _partial_tag_len(rem, _OPEN_TAG)
                    emit = rem[:-hold] if hold else rem
                    self._buf = rem[len(rem) - hold:] if hold else ""
                    if emit:
                        out.append(self._emit(emit))
                    pos = len(text)
                    break
                if start > pos:
                    out.append(self._emit(text[pos:start]))
                pos = start + len(_OPEN_TAG)
                self._in_think = True

        return "".join(out)

    def _emit(self, text: str) -> str:
        if self._trim_leading_ws:
            text = text.lstrip()
            if not text:
                return ""
            self._trim_leading_ws = False
        self._emitted = True
        return text

    def flush(self) -> str:
        """Emit any trailing non-tag buffer; unclosed ``<think>`` content is discarded."""
        buf, self._buf = self._buf, ""
        if self._in_think or not buf:
            return ""
        return self._emit(buf)


def strip_think_tags(text: str) -> str:
    """Strip ``<think>...</think>`` blocks from a complete string."""
    if not text or "<think" not in text.lower():
        return text
    return _THINK_RE.sub("", text).lstrip() if text.lstrip().lower().startswith(_OPEN_TAG) else _THINK_RE.sub("", text)


__all__ = ["ThinkStripper", "strip_think_tags"]
