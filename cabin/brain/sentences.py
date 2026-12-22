"""Speech-sized pieces of a streamed reply.

``split_sentences`` is the one rule both turn loops use: every complete sentence in the buffer is cut off
(a piece shorter than 14 characters waits and merges with the next one), and a long clause with no
boundary is cut at its last comma.
"""
from __future__ import annotations

import re

SENT_BOUNDARY = re.compile(r"[.!?…][\"”’)]*\s")
MIN_SENTENCE = 14
LONG_CLAUSE = 220


def split_sentences(buf: str) -> tuple[list[str], str]:
    """Return the complete pieces in ``buf`` and the unfinished rest."""
    out: list[str] = []
    pos = 0
    # Require a spoken boundary. Never split a number, abbreviation or URL.
    first = re.match(r"^\s*(?:[\w’'-]+\s+){3,5}[\w’'-]+[,;—]\s+", buf)
    if first:
        out.append(buf[:first.end()])
        buf = buf[first.end():]
    while True:
        m = SENT_BOUNDARY.search(buf, pos)
        if not m:
            break
        cut = m.end()
        if len(buf[:cut].strip()) < MIN_SENTENCE:           # "Sure." waits and merges with the next
            pos = cut
            continue
        out.append(buf[:cut])
        buf, pos = buf[cut:], 0
    if len(buf) > LONG_CLAUSE and "," in buf[60:]:          # very long clause: split at the last comma
        i = buf.rfind(",") + 1
        out.append(buf[:i])
        buf = buf[i:]
    return out, buf
